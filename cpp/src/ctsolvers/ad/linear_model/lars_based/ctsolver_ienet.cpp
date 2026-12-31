// ============================================================================
// ctsolver_ienet.cpp
// ============================================================================
/**
 * @file ctsolver_ienet.cpp
 *
 * @brief Implementation of the Complex Terminating Informed Elastic Net
 * (CT-IENET) solver via the native pathwise CT-LARS-IEN algorithm.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_ienet.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ============================================================================

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

namespace fpc = ctrex::cutils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

CTSolverIENET::CTSolverIENET(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    const Eigen::VectorXi& groups,
    const CTSolverOptions& options
)
    : CTSolverLARS(checked_design(X, D, options.lambda2, groups), D, y, options, "CTIENET"),
      lambda2_(options.lambda2),
      groups_(groups) {

    // The arguments were checked by checked_design() before the base
    // constructor preprocessed X and D in place; groups are contiguous ids.
    const std::size_t p = p_original_;
    const std::size_t L = num_dummies_;
    M_ = static_cast<std::size_t>(groups_.maxCoeff()) + 1;

    // ---- Unified group mapping (dummy layers share their variable's group)
    group_of_unified_.assign(p + L, -1);
    for (std::size_t j = 0; j < p; ++j) {
        group_of_unified_[j] = groups_(static_cast<Eigen::Index>(j));
    }
    for (std::size_t t = 0; t < L; ++t) {
        group_of_unified_[p + t] = groups_(static_cast<Eigen::Index>(t % p));
    }

    // ---- Group sizes p_m (REAL sizes) and derived constants ---------------
    Eigen::VectorXd group_size = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M_));
    for (std::size_t j = 0; j < p; ++j) {
        group_size(groups_(static_cast<Eigen::Index>(j))) += 1.0;
    }
    l2_over_pm_ = lambda2_on_the_columns(lambda2_) * group_size.cwiseInverse();

    // ---- State limits: rank(X^H X + lambda2 W) <= effective_n + M, the most active columns of any path.
    // A path ends with fewer when a group holds no active column, see active_system_is_full().
    std::size_t pcols_available = p + L - dropped_indices_.size();
    if (lambda2_ > 0.0) {
        max_actives_ = std::min(pcols_available, effective_n_ + M_);
    } else {
        max_actives_ = std::min(pcols_available, effective_n_);
    }
    log_sequence_header();

    // The CTLARS base constructor already computed correlations_ = X^H y
    // over all inactive columns; at initialization sigma = 0, so the
    // modified correlations coincide with the plain ones.
}


Eigen::Map<Eigen::MatrixXcd>& CTSolverIENET::checked_design(Eigen::Map<Eigen::MatrixXcd>& X,
                                                            const Eigen::Map<Eigen::MatrixXcd>& D,
                                                            double lambda2,
                                                            const Eigen::VectorXi& groups) {
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        std::ostringstream msg;
        msg << "CTIENET: lambda2 must be >= 0. Got: " << ctrex::cutils::text::number(lambda2);
        throw std::invalid_argument(msg.str());
    }
    if (!fpc::isfinite(lambda2)) {
        throw std::invalid_argument("CTIENET: lambda2 must be finite. Got: " + ctrex::cutils::text::number(lambda2));
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure (mirrors CTSolverIENETAug) ---------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "CTIENET: groups must have one entry per predictor. Got: " + std::to_string(groups.size()) +
            " entries and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "CTIENET: the group ids must run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(groups(j)));
        }
        if (groups(j) > max_id) { max_id = groups(j); }
    }
    const std::size_t M = static_cast<std::size_t>(max_id + 1);
    std::vector<bool> seen(M, false);
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        seen[static_cast<std::size_t>(groups(j))] = true;
    }
    for (std::size_t m = 0; m < M; ++m) {
        if (!seen[m]) {
            throw std::invalid_argument(
                "CTIENET: the group ids must run from 0 to M - 1 without gaps. The id " +
                std::to_string(m) + " is missing.");
        }
    }

    // An empty X (p = 0) is refused by the base constructor right after.
    if (lambda2 > 0.0 && L > 0 && p > 0 && L % p != 0) {
        throw std::invalid_argument(
            "CTIENET: the number of dummies must be a multiple of p, one group-aligned dummy layer "
            "per p columns. Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
    }
    return X;
}


// ============================================================================
// Core execute_step()
// ============================================================================

void CTSolverIENET::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Eigen's own products run on one thread for the whole step, the regions of the solver take its budget
    const EigenThreadBudgetGuard one_eigen_thread(1);

    while (!inactives_.empty() &&
           !active_system_is_full() &&
           (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 1: Max modified-correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || path_at_its_end(Cmax)) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // One column is admitted or refused per step, while the real-valued TIENET adds tied ones together.
        // A tied column joins in the next step at the same knot, and this step has the length 0.
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Increment step counter and record lambda
        // ========================================================
        current_step_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 3: Active set update (IEN Cholesky with group coupling)
        // ========================================================
        actions_.emplace_back(update_active_set_ienet(new_vars));

        // ========================================================
        // STEP 4: Equi-angular computation (phase-aligned) and the
        //         complex group direction sums tau
        // ========================================================
        Eigen::VectorXcd phase_vec = phase_vector();
        Eigen::VectorXcd w_A = equiangular_direction(phase_vec);
        Eigen::VectorXcd u = equiangular_vector(w_A);
        compute_group_dir_sums(w_A);

        // ========================================================
        // STEP 5: Compute IEN step size and projection
        // ========================================================
        bool fits_response = false;
        auto [gamma, a] = compute_step_size_ienet(Cmax, u, fits_response);

        // ========================================================
        // STEP 6: Update beta coefficients and residuals
        // ========================================================
        update_beta_path(w_A, gamma);
        r_ -= gamma * u;

        // ========================================================
        // STEP 7: Update modified correlations, then snapshot
        // ========================================================
        update_correlations_ienet(gamma, a);
        // A step that fits the response leaves no correlation, so the next question ends the path
        if (fits_response) { clear_inactive_correlations(); }
        record_beta_step();

        // ========================================================
        // STEP 8: Update diagnostics and tracking
        // ========================================================
        double rss = r_.squaredNorm();
        rss_.push_back(rss);
        r2_.push_back(1.0 - rss / rss_[0]);

        dof_.push_back(actives_.size() + intercept_dof());
    }
}


// ============================================================================
// IEN-specific path machinery
// ============================================================================

bool CTSolverIENET::active_system_is_full() const {
    if (lambda2_ == 0.0) { return actives_.size() >= effective_n_; }
    // A group has a row in the active system from its first active column on
    std::size_t group_rows = 0;
    std::vector<bool> has_a_row(M_, false);
    for (const std::size_t j : actives_) {
        const auto g = static_cast<std::size_t>(group_of_unified_[j]);
        if (!has_a_row[g]) { ++group_rows; }
        has_a_row[g] = true;
    }
    return actives_.size() >= effective_n_ + group_rows;
}


std::vector<int> CTSolverIENET::update_active_set_ienet(
    const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;

    for (auto j_new : new_vars) {
        // update_R_ienet never mutates R_. The rank stays where it was when it refuses the column
        // (mirror of CTSolverLARS::update_active_set).
        Eigen::MatrixXcd new_R = update_R_ienet(j_new, eps_);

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


Eigen::MatrixXcd CTSolverIENET::update_R_ienet(std::size_t j_new, double eps) {
    std::size_t m = actives_.size();
    const int g_new = group_of_unified_[j_new];
    const double coupling = l2_over_pm_(g_new);

    Eigen::Ref<const Eigen::VectorXcd> xnew = get_column(j_new);
    // IEN diagonal entry: |x_j|^2 + lambda2 / p_m (real).
    double xtx = xnew.squaredNorm() + coupling;

    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXcd new_R(1, 1);
        new_R(0, 0) = Scalar(std::sqrt(xtx), 0.0);
        last_update_R_rank_ = 1;
        return new_R;
    }

    // Hermitian cross products g_k = x_k^H x_new with the REAL within-group
    // coupling added for same-group actives.
    Eigen::VectorXcd cross_prod(static_cast<Eigen::Index>(m));
    for (std::size_t k = 0; k < m; ++k) {
        Scalar v = get_column(actives_[k]).dot(xnew);
        if (group_of_unified_[actives_[k]] == g_new) { v += coupling; }
        cross_prod(static_cast<Eigen::Index>(k)) = v;
    }

    Eigen::VectorXcd r = backsolve_adjoint(R_, cross_prod);
    double rpp_sq = xtx - r.squaredNorm();

    if (depends_on_the_actives(rpp_sq, xtx, eps)) {
        // The column is refused: the factor and its rank stay
        last_update_R_rank_ = static_cast<int>(R_.rows());
        return R_;
    }

    Eigen::MatrixXcd new_R = Eigen::MatrixXcd::Zero(R_.rows() + 1, R_.cols() + 1);
    new_R.topLeftCorner(R_.rows(), R_.cols()) = R_;
    new_R.block(0, R_.cols(), R_.rows(), 1) = r;
    new_R(R_.rows(), R_.cols()) = Scalar(std::sqrt(rpp_sq), 0.0);

    last_update_R_rank_ = static_cast<int>(new_R.rows());
    return new_R;
}


void CTSolverIENET::compute_group_dir_sums(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) {

    // Sized here, because a loaded solver comes without it
    group_dir_sums_.setZero(static_cast<Eigen::Index>(M_));
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        group_dir_sums_(group_of_unified_[actives_[k]]) +=
            w_A(static_cast<Eigen::Index>(k));
    }
}


std::pair<double, Eigen::VectorXcd> CTSolverIENET::compute_step_size_ienet(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXcd>& u,
    bool& fits_response) const {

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
            const int g_j = group_of_unified_[j];

            // IEN joining rate: a_j = x_j^H u + (lambda2/p_m) tau_m
            // (the group-coupling term is the drift of sigma_m along the
            // step — the penalty-row component of the augmented-system
            // inner product; it vanishes when G_m has no active members).
            Scalar a_j = get_column(j).dot(u) +
                         l2_over_pm_(g_j) * group_dir_sums_(g_j);
            a(static_cast<Eigen::Index>(i)) = a_j;
            if (full) { continue; }

            // Complex equi-correlation condition, see joining_fraction()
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

    // Nothing is left to fit when the full step leaves no correlation in the system: the path ends with this
    // step, before the active system is full
    fits_response = !full && num_inactives > 0 && level_may_be_zero(std::sqrt(left_sq)) &&
        level_is_zero(level_after_full_step_ienet(Cmax, u));
    if (fits_response) { fraction = 1.0; }

    if (full) {
        log_info("The active system is full, so no column can join and the path ends with the full step.");
    } else if (fits_response) {
        log_info("The full step fits the response, so nothing is left to fit and the path ends with it.");
    } else if (num_inactives == 0) {
        log_info("Inactive set empty; taking terminal LS step.");
    }
    return {fraction * (Cmax / A_A_), a};
}


double CTSolverIENET::level_after_full_step_ienet(double Cmax, const Eigen::Ref<const Eigen::VectorXcd>& u) const {
    const auto num_actives = static_cast<Eigen::Index>(actives_.size());

    // The residual of the full step in the system: its data rows, and the group sums of the coefficients, which
    // stand in the group rows
    Eigen::VectorXcd residual = r_ - (Cmax / A_A_) * u;
    Eigen::VectorXcd group_sums = (Cmax / A_A_) * group_dir_sums_;
    for (std::size_t s = 0; s < beta_idx_.size(); ++s) { group_sums(group_of_unified_[beta_idx_[s]]) += beta_val_[s]; }
    // The modified correlation of a column with it
    const auto correlation = [&](std::size_t j) {
        const int g = group_of_unified_[j];
        return get_column(j).dot(residual) - l2_over_pm_(g) * group_sums(g);
    };

    // One more projection off the active columns removes what rounding left of the residual in their span
    Eigen::VectorXcd in_actives(num_actives);
    for (Eigen::Index k = 0; k < num_actives; ++k) {
        in_actives(k) = correlation(actives_[static_cast<std::size_t>(k)]);
    }
    const Eigen::VectorXcd correction = backsolve(R_, backsolve_adjoint(R_, in_actives));
    for (Eigen::Index k = 0; k < num_actives; ++k) {
        const std::size_t j = actives_[static_cast<std::size_t>(k)];
        residual -= correction(k) * get_column(j);
        group_sums(group_of_unified_[j]) += correction(k);
    }

    double level = 0.0;
    for (const std::size_t j : inactives_) { level = std::max(level, std::abs(correlation(j))); }
    return level;
}


void CTSolverIENET::update_correlations_ienet(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXcd>& a) {

    std::size_t num_inactives = inactives_.size();

    if ((current_step_ % kahan_refresh_interval_) == 0) {
        // Full refresh: the complex group sums sigma_m of the running
        // sparse coefficients first, then the modified correlations
        // c_j = x_j^H r - (lambda2/p_m) sigma_m.
        Eigen::VectorXcd group_sums = Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(M_));
        for (std::size_t s = 0; s < beta_idx_.size(); ++s) {
            group_sums(group_of_unified_[beta_idx_[s]]) += beta_val_[s];
        }

        [[maybe_unused]] const int nt =
            threads_for(static_cast<double>(X_->rows()) * static_cast<double>(num_inactives));
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            ctrex::cutils::openmp::team_probe::record();
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];
            Eigen::Index ji = static_cast<Eigen::Index>(j);
            correlations_(ji) = get_column(j).dot(r_) -
                                l2_over_pm_(g_j) * group_sums(g_j);
            correlation_compensation_(ji) = Scalar(0.0, 0.0);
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


// ============================================================================
// Serialization
// ============================================================================

void CTSolverIENET::save(const std::string& filename) const { save_impl(*this, filename); }


CTSolverIENET CTSolverIENET::load(const std::string& filename,
                                    Eigen::Map<Eigen::MatrixXcd>& X,
                                    Eigen::Map<Eigen::MatrixXcd>& D) {
    return load_impl<CTSolverIENET>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
