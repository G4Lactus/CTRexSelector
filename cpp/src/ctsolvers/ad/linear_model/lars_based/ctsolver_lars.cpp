// ============================================================================
// ctsolver_lars.cpp
// ============================================================================
/**
 * @file ctsolver_lars.cpp
 *
 * @brief Implementation (.cpp) file for the Complex Terminating Least Angle
 * Regression (CT-LARS) solver.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lars.hpp>
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/serialization/utils_cereal_eigen.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================

// Use namespace aliases
namespace ct = ctrex::cutils::types;
namespace fpc = ctrex::cutils::fp_classify;


// ============================================================================
// Constructors
// ============================================================================

CTSolverLARS::CTSolverLARS(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    const CTSolverOptions& options
    )
    : CTSolverLARS(X, D, y, options, std::string()) {
    log_sequence_header();
}


CTSolverLARS::CTSolverLARS(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    const CTSolverOptions& options,
    std::string tag,
    std::vector<std::size_t> preset_dropped
    )
    : CTSolverBase(X, D, y, options) {

    message_tag_ = std::move(tag);

    // 1. A writer centers (intercept_) and scales (normalize_) X and D in place and centers its own copy of y,
    //    a reader runs as given without the preset columns
    if (normalize_ || intercept_) {
        preprocess();
    } else {
        dropped_indices_ = std::move(preset_dropped);
    }
    initialize_inactives();

    // 2. The bound of the active set. A path has no step limit: every step takes a column out of the
    //    candidates, so it ends by itself
    std::size_t p_total = p_original_ + num_dummies_;
    max_actives_ = std::min(p_total - dropped_indices_.size(), effective_n_);

    // 3. Initialize shared path state variables
    r_ = y_;
    init_beta_path_storage();

    double rss = y_.squaredNorm();  // sum |y|^2 (real)
    rss_.emplace_back(rss);
    r2_.emplace_back(0.0);
    dof_.emplace_back(intercept_dof());

    // 4. Initialize CT-LARS specific states
    lambda_.reserve(max_actives_ + 1);
    correlation_compensation_ =
        Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(p_total));
    initialize_correlations();
}


CTSolverLARS::CTSolverLARS() : CTSolverBase() {}


bool CTSolverLARS::fits_system(std::size_t p, std::size_t L, Eigen::Index rows) const noexcept {
    const std::size_t p_total = p + L;
    const auto n = static_cast<std::size_t>(rows);
    const std::size_t columns = current_step_ + 1;
    const auto in_range = [p_total](const std::vector<std::size_t>& indices) {
        return std::ranges::all_of(indices, [p_total](std::size_t j) { return j < p_total; });
    };
    const auto step_fits = [&in_range](const SparseBetaStep& step) {
        return step.idx.size() == step.val.size() && in_range(step.idx);
    };

    // The sizes: a reader on this system
    const bool sizes = !normalize_ && !intercept_ && p_original_ == p && num_dummies_ == L &&
        dummy_start_index_ == p && effective_n_ + intercept_dof() == n &&
        static_cast<std::size_t>(y_.size()) == n && static_cast<std::size_t>(r_.size()) == n &&
        static_cast<std::size_t>(correlations_.size()) == p_total &&
        static_cast<std::size_t>(correlation_compensation_.size()) == p_total &&
        static_cast<std::size_t>(R_.rows()) == actives_.size() &&
        static_cast<std::size_t>(R_.cols()) == actives_.size();
    // One entry per step or per path column
    const bool path = beta_path_sparse_.size() == columns && rss_.size() == columns && r2_.size() == columns &&
        dof_.size() == columns && lambda_.size() == current_step_ && actions_.size() == current_step_ &&
        beta_idx_.size() == beta_val_.size() && kahan_refresh_interval_ > 0 &&
        fpc::isfinite(first_level_) && first_level_ >= 0.0;
    return sizes && path && in_range(actives_) && in_range(inactives_) && in_range(dropped_indices_) &&
        in_range(beta_idx_) && num_active_dummies_ <= actives_.size() &&
        std::ranges::all_of(beta_path_sparse_, step_fits);
}


// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void CTSolverLARS::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Eigen's own products run on one thread for the whole step, the regions of the solver take its budget
    const EigenThreadBudgetGuard one_eigen_thread(1);

    // Main CT-LARS loop with early stopping based on dummy variable count
    while (
        !inactives_.empty() &&
        !active_system_is_full() &&
        (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)
    ) {

        // ========================================================
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || path_at_its_end(Cmax)) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // Match the ctlars R reference: exactly ONE variable joins per step
        // (R deliberately disabled tie-adds "to avoid ambiguity"). A tied
        // candidate that stays behind gives the step the length 0 and joins
        // in the next one.
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // Increment step counter and record lambdas
        current_step_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 2: Active set update (Hermitian Cholesky rank-1)
        // ========================================================
        actions_.emplace_back(update_active_set(new_vars));

        // ========================================================
        // STEP 3: Equi-angular computations (phase-aligned)
        // ========================================================
        Eigen::VectorXcd phase_vec = phase_vector();
        Eigen::VectorXcd w_A = equiangular_direction(phase_vec);
        Eigen::VectorXcd u = equiangular_vector(w_A);
        bool fits_response = false;
        auto [gamma, a] = compute_step_size(Cmax, u, fits_response);

        // ========================================================
        // STEP 4: Updates paths and residuals
        // ========================================================
        update_beta_path(w_A, gamma);
        record_beta_step();
        r_ -= gamma * u;

        // ========================================================
        // STEP 5: Update diagnostics
        // ========================================================
        double rss = r_.squaredNorm();
        rss_.push_back(rss);
        r2_.push_back(1.0 - rss / rss_[0]);
        dof_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 6: Update correlations
        // ========================================================
        update_correlations(gamma, a);
        // A step that fits the response leaves no correlation, so the next question ends the path
        if (fits_response) { clear_inactive_correlations(); }
    }
}

// ============================================================================
// Helper Implementations
// ============================================================================

bool CTSolverLARS::active_system_is_full() const {
    // A group row that is zero in every active column adds nothing to the rank
    std::size_t zero_rows = 0;
    for (Eigen::Index i = X_->rows() - num_group_rows_; i < X_->rows(); ++i) {
        const auto is_zero_in = [this, i](std::size_t j) { return get_column(j)(i) == Scalar(0.0, 0.0); };
        if (std::ranges::all_of(actives_, is_zero_in)) { ++zero_rows; }
    }
    return actives_.size() + zero_rows >= effective_n_;
}


void CTSolverLARS::update_correlations(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXcd>& a
) {
    std::size_t num_inactives = inactives_.size();

    if ((current_step_ % kahan_refresh_interval_) == 0) {
        [[maybe_unused]] const int nt =
            threads_for(static_cast<double>(X_->rows()) * static_cast<double>(num_inactives));
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            ctrex::cutils::openmp::team_probe::record();
            Eigen::Index j = static_cast<Eigen::Index>(inactives_[i]);
            correlations_(j) = get_column(inactives_[i]).dot(r_);
            correlation_compensation_(j) = Scalar(0.0, 0.0);
        }
    } else {
        // An update of one number per variable: serial, starting a team costs more than the loop
        for (std::size_t i = 0; i < num_inactives; ++i) {
            Eigen::Index j = static_cast<Eigen::Index>(inactives_[i]);
            Scalar update = -gamma * a(static_cast<Eigen::Index>(i)) -
                             correlation_compensation_(j);
            Scalar temp = correlations_(j) + update;
            correlation_compensation_(j) = (temp - correlations_(j)) - update;
            correlations_(j) = temp;
        }
    }
}


std::vector<int> CTSolverLARS::update_active_set(const std::vector<std::size_t>& new_vars) {
    std::vector<int> actions_this_step;

    for (auto j_new : new_vars) {
        // update_R never mutates R_. The rank stays where it was when it refuses the column
        Eigen::MatrixXcd new_R = update_R(get_column(j_new), eps_);

        if (last_update_R_rank_ == static_cast<int>(actives_.size())) {
            dropped_indices_.push_back(j_new);
            actions_this_step.push_back(action_drop(j_new));
            std::erase(inactives_, j_new);  // no candidate of this step any more
            log_warning(concat_msg("variable ", j_new, " (0-based) is collinear with the active set and was refused."));
        } else {
            R_ = new_R;
            actives_.push_back(j_new);
            actions_this_step.push_back(action_add(j_new));
            std::erase(inactives_, j_new);

            if (j_new >= dummy_start_index_) num_active_dummies_++;
        }
    }
    return actions_this_step;
}


void CTSolverLARS::update_beta_path(const Eigen::Ref<const Eigen::VectorXcd>& w_A, double gamma) {
    // Advance the running sparse coefficients in place; the caller records
    // the step snapshot via record_beta_step().
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        running_beta_ref(actives_[k]) += gamma * w_A(static_cast<Eigen::Index>(k));
    }
}


Eigen::VectorXcd CTSolverLARS::phase_vector() const {
    Eigen::VectorXcd phase_vec(static_cast<Eigen::Index>(actives_.size()));
    for (std::size_t i = 0; i < actives_.size(); ++i) {
        phase_vec(static_cast<Eigen::Index>(i)) = ct::complex_signum(
            correlations_(static_cast<Eigen::Index>(actives_[i])));
    }
    return phase_vec;
}


Eigen::VectorXcd CTSolverLARS::equiangular_direction(
    const Eigen::Ref<const Eigen::VectorXcd>& phase) {

    std::size_t m = R_.rows();
    if (m == 1) {
        Eigen::VectorXcd GAi_s(1);
        double diag = R_(0, 0).real();
        GAi_s(0) = phase(0) / (diag * diag);
        // s^H G^-1 s = |s|^2 / diag^2 = 1 / diag^2 (unit-modulus phase)
        A_A_ = 1.0 / std::sqrt(std::real(phase(0) * std::conj(GAi_s(0))));
        return A_A_ * GAi_s;
    } else {
        // G^-1 s via R^H (R x) = s (two triangular solves on the unsigned
        // Hermitian Gram factor)
        Eigen::VectorXcd GAi_s = backsolve(R_, backsolve_adjoint(R_, phase));
        // s^H G^-1 s is real for Hermitian G; Re() guards rounding residue
        A_A_ = 1.0 / std::sqrt(std::real(phase.dot(GAi_s)));
        return A_A_ * GAi_s;
    }
}


Eigen::VectorXcd CTSolverLARS::equiangular_vector(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) const {
    Eigen::VectorXcd u = Eigen::VectorXcd::Zero(X_->rows());

    for (std::size_t k = 0; k < static_cast<std::size_t>(actives_.size()); ++k) {
        u += w_A(static_cast<Eigen::Index>(k)) *
             get_column(actives_[k]);
    }
    return u;
}


std::pair<double, Eigen::VectorXcd> CTSolverLARS::compute_step_size(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXcd>& u,
    bool& fits_response) const
{

    std::size_t num_inactives = inactives_.size();
    Eigen::VectorXcd a(num_inactives);

    // The step as a fraction of the full least-squares step Cmax / A_A, which caps it. In a full active system
    // no column can join, and the joining rates are still needed for the correlation update.
    double fraction = 1.0;
    // The squared level that the full step would leave, by the running correlations. A largest value is the
    // same in every order, so the thread count changes no bit of it.
    double left_sq = 0.0;
    const double full_step = Cmax / A_A_;
    const bool full = active_system_is_full();

    [[maybe_unused]] const int nt =
        threads_for(static_cast<double>(X_->rows()) * static_cast<double>(num_inactives));
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        ctrex::cutils::openmp::team_probe::record();
        double local_fraction = 1.0;
        double local_left_sq = 0.0;

        #pragma omp for schedule(static) nowait
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            // a_j = x_j^H u (Eigen dot conjugates the left factor)
            Scalar a_j = get_column(j).dot(u);
            a(static_cast<Eigen::Index>(i)) = a_j;
            if (full) { continue; }

            // Complex equi-correlation condition (LARS4DMD Alg. 2, step 2.6), see joining_fraction()
            const double t = joining_fraction(a_j / A_A_, correlations_(static_cast<Eigen::Index>(j)) / Cmax);
            if (t < local_fraction) { local_fraction = t; }
            const double left_j = std::norm(correlations_(static_cast<Eigen::Index>(j)) - full_step * a_j);
            if (left_j > local_left_sq) { local_left_sq = left_j; }
        }

        #pragma omp critical
        {
            if (local_fraction < fraction) { fraction = local_fraction; }
            if (local_left_sq > left_sq) { left_sq = local_left_sq; }
        }
    }

    // Nothing is left to fit when the full step leaves no correlation: no column joins on what rounding
    // leaves, and the path ends with this step, before the active system is full
    fits_response = !full && num_inactives > 0 && level_may_be_zero(std::sqrt(left_sq)) &&
        level_is_zero(level_after_full_step(Cmax, u));
    if (fits_response) { fraction = 1.0; }

    if (full) {
        log_info("The active system is full, so no column can join and the path ends with the full step.");
    } else if (fits_response) {
        log_info("The full step fits the response, so nothing is left to fit and the path ends with it.");
    } else if (num_inactives == 0) {
        // The last candidates were refused: Cmax / A_A is the terminal least-squares step
        log_info("Inactive set empty; taking terminal LS step.");
    }
    return {fraction * (Cmax / A_A_), a};
}


double CTSolverLARS::level_after_full_step(double Cmax, const Eigen::Ref<const Eigen::VectorXcd>& u) const {
    const auto num_actives = static_cast<Eigen::Index>(actives_.size());
    const auto active = [this](Eigen::Index k) { return get_column(actives_[static_cast<std::size_t>(k)]); };

    // The residual of the full step. Rounding leaves a part of it in the span of the active columns, the more
    // the worse their condition, and one more projection removes that part
    Eigen::VectorXcd residual = r_ - (Cmax / A_A_) * u;
    Eigen::VectorXcd in_actives(num_actives);
    for (Eigen::Index k = 0; k < num_actives; ++k) { in_actives(k) = active(k).dot(residual); }
    const Eigen::VectorXcd correction = backsolve(R_, backsolve_adjoint(R_, in_actives));
    for (Eigen::Index k = 0; k < num_actives; ++k) { residual -= correction(k) * active(k); }

    // Serial: the pass runs only where the running correlations say that the step may fit
    double level = 0.0;
    for (const std::size_t j : inactives_) { level = std::max(level, std::abs(get_column(j).dot(residual))); }
    return level;
}


void CTSolverLARS::clear_inactive_correlations() {
    for (const std::size_t j : inactives_) {
        correlations_(static_cast<Eigen::Index>(j)) = Scalar(0.0, 0.0);
        correlation_compensation_(static_cast<Eigen::Index>(j)) = Scalar(0.0, 0.0);
    }
}


// ============================================================================
// Setter
// ============================================================================

void CTSolverLARS::set_kahan_refresh_interval(std::size_t interval) {
    if (interval < 1) {
        throw std::invalid_argument(
            concat_msg(message_tag(), ": the Kahan refresh interval must be >= 1. Got: ", interval)
        );
    }

    if (interval > 100) {
        log_warning(concat_msg(
            "the Kahan refresh interval ", interval,
            " is large, and numerical drift may accumulate. The recommended range is 10 to 50."
        ));
    }

    kahan_refresh_interval_ = interval;
}


// ============================================================================
// Serialization Implementation
// ============================================================================

void CTSolverLARS::save(const std::string& filename) const { save_impl(*this, filename); }


CTSolverLARS CTSolverLARS::load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXcd>& X,
                                  Eigen::Map<Eigen::MatrixXcd>& D) {
    return load_impl<CTSolverLARS>(filename, X, D);
}

// ==========================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
