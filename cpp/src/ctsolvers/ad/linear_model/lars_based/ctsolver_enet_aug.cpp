// ============================================================================
// ctsolver_enet_aug.cpp
// ============================================================================
/**
 * @file ctsolver_enet_aug.cpp
 *
 * @brief Implementation of CTSolverENETAug: thin wrapper around an inner
 * CT-LARS solver on a data-augmented system encoding the EN ridge
 * penalty.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_enet_aug.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ============================================================================

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================
// Alias
// ============================================================================
namespace {
using MapMatXcd = Eigen::Map<Eigen::MatrixXcd>;
using MapVecXcd = Eigen::Map<Eigen::VectorXcd>;
} // anonymous namespace

namespace fpc = ctrex::cutils::fp_classify;

// ============================================================================
// Constructor
// ============================================================================

CTSolverENETAug::CTSolverENETAug(
    MapMatXcd& X,
    MapMatXcd& D,
    MapVecXcd& y,
    const CTSolverOptions& options
) {
    // 1. The checks of CT-ENET in its order, before anything is copied
    const double lambda2 = options.lambda2;
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        throw std::invalid_argument(
            concat_msg("CTENETAug: lambda2 must be >= 0. Got: ", ctrex::cutils::text::number(lambda2)));
    }
    if (!fpc::isfinite(lambda2)) {
        throw std::invalid_argument(
            concat_msg("CTENETAug: lambda2 must be finite. Got: ", ctrex::cutils::text::number(lambda2)));
    }
    validate_design(X, D, y, options.intercept, shared_check_owner);
    eps_ = valid_tolerance(options.tol, shared_check_owner);
    n_threads_ = resolve_thread_budget(options.n_threads, shared_check_owner);
    take_tie_seed(options.tie_seed, shared_check_owner);
    take_tie_band(options.exch_tie_alpha, options.exch_tie_floor, shared_check_owner);
    if (options.writes_design()) {
        refuse_non_finite("X", X, /*on_a_copy=*/true);
        refuse_non_finite("D", D, /*on_a_copy=*/true);
        refuse_non_finite(y);
    }

    // 2. The metadata of the base getters, in the original (p + L) index space
    lambda2_ = lambda2;
    p_original_ = static_cast<std::size_t>(X.cols());
    num_dummies_ = static_cast<std::size_t>(D.cols());
    dummy_start_index_ = p_original_;
    normalize_ = options.normalize;
    intercept_ = options.intercept;
    precentered_ = options.precentered;
    scaling_mode_ = options.scaling_mode;
    verbose_ = options.verbose;
    effective_n_ = static_cast<std::size_t>(X.rows()) - intercept_dof();
    // Behind the flags and the rows, which the conversion reads
    d2_ = 1.0 / std::sqrt(1.0 + lambda2_on_the_columns(lambda2_));

    // 3. Own copies with room for the ridge rows. Their data rows are standardized as CT-ENET does in place.
    const Eigen::Index n = X.rows();
    const Eigen::Index rows = n + num_penalty_rows();
    X_aug_owned_.setZero(rows, X.cols());
    D_aug_owned_.setZero(rows, D.cols());
    y_aug_owned_.setZero(rows);
    X_aug_owned_.topRows(n) = X;
    D_aug_owned_.topRows(n) = D;
    y_aug_owned_.head(n) = y;
    if (options.writes_design()) {
        standardize_blocks(X_aug_owned_.topRows(n), D_aug_owned_.topRows(n), y_aug_owned_.head(n));
        log_dropped_columns();
    }

    // 4. The ridge rows and the inner solver on the system
    if (lambda2_ > 0.0) { add_ridge_rows(n); }
    build_inner_solver(options);
    sync_diagnostics_from_inner();
    log_sequence_header();
}


void CTSolverENETAug::add_ridge_rows(Eigen::Index n) {
    const Eigen::Index p = X_aug_owned_.cols();
    const Eigen::Index L = D_aug_owned_.cols();

    // X_aug = d2 * [X ; d1*I_p ; 0_L] and D_aug = d2 * [D ; 0_p ; d1*I_L], the ridge entries real
    X_aug_owned_.topRows(n) = d2_ * X_aug_owned_.topRows(n);
    D_aug_owned_.topRows(n) = d2_ * D_aug_owned_.topRows(n);
    const Scalar ridge(d2_ * std::sqrt(lambda2_on_the_columns(lambda2_)), 0.0);
    X_aug_owned_.middleRows(n, p).diagonal().setConstant(ridge);
    D_aug_owned_.bottomRows(L).diagonal().setConstant(ridge);
}


void CTSolverENETAug::build_inner_solver(const CTSolverOptions& options) {
    CTSolverOptions inner_options = options;
    // The copies are standardized already, and the ridge rows must stay as they are
    inner_options.normalize = false;
    inner_options.intercept = false;
    // Centered data have a left null vector, 1 on the data rows and 0 on the ridge rows, so the inner solver
    // counts the intercept as CT-ENET does
    inner_options.precentered = intercept_dof() == 1;

    MapMatXcd X_map(X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    MapMatXcd D_map(D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    MapVecXcd y_map(y_aug_owned_.data(), y_aug_owned_.size());
    // The constructor with a tag and a drop set is protected, so std::make_unique cannot call it
    inner_.reset(new CTSolverLARS(X_map, D_map, y_map, inner_options, solver_type_to_string(), dropped_indices_));
    inner_->penalty_admits_copies_ = lambda2_ > 0.0;
}

// ============================================================================
// Core interface delegation
// ============================================================================

void CTSolverENETAug::execute_step(std::size_t T_stop, bool early_stop) {
    // Without an inner solver there are no data, also after a reconnect() of a wrapper that was moved from
    if (!inner_) { refuse_without_data(); }
    inner_->execute_step(T_stop, early_stop);
    sync_diagnostics_from_inner();
}


void CTSolverENETAug::sync_diagnostics_from_inner() {
    mirror_diagnostics(*inner_, inner_warnings_taken_);
    // The steps converted before stay
    const std::vector<double>& levels = inner_->get_lambda();
    for (std::size_t k = knots_.size(); k < levels.size(); ++k) { knots_.push_back(levels[k] / d2_); }
    for (std::size_t k = rss_.size(); k < inner_->rss_.size(); ++k) {
        rss_.push_back(data_row_rss(k));
        r2_.push_back(k == 0 ? 0.0 : 1.0 - rss_[k] / rss_[0]);
    }
}


double CTSolverENETAug::data_row_rss(std::size_t k) const {
    const double inner_rss = inner_->rss_[k];
    if (lambda2_ == 0.0) { return inner_rss; }
    double theta_sq = 0.0;
    for (const Scalar& theta : inner_->beta_path_sparse_[k].val) { theta_sq += std::norm(theta); }
    const double lambda2 = lambda2_on_the_columns(lambda2_);
    return std::max(inner_rss - lambda2 / (1.0 + lambda2) * theta_sq, 0.0);
}


std::vector<double> CTSolverENETAug::correction_factors() const {
    const Eigen::Index n = X_aug_owned_.rows() - num_penalty_rows();
    const double lambda2 = lambda2_on_the_columns(lambda2_);
    std::vector<double> factors;
    factors.reserve(inner_->actives_.size());
    for (const std::size_t j : inner_->actives_) {
        const double squared_norm = inner_->get_column(j).head(n).squaredNorm() / (d2_ * d2_);
        factors.push_back(d2_ * (1.0 + lambda2 / squared_norm));
    }
    return factors;
}

// ============================================================================
// Setters forwarded to the inner solver
// ============================================================================

void CTSolverENETAug::set_tolerance(double tol) {
    CTSolverBase::set_tolerance(tol);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_tolerance(tol); }
}


void CTSolverENETAug::set_tie_seed(long long seed) {
    CTSolverBase::set_tie_seed(seed);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_tie_seed(seed); }
}


void CTSolverENETAug::set_num_threads(int n_threads) {
    CTSolverBase::set_num_threads(n_threads);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_num_threads(n_threads); }
}


void CTSolverENETAug::set_exchangeable_tie(double alpha, double floor) {
    CTSolverBase::set_exchangeable_tie(alpha, floor);
    if (inner_) { inner_->set_exchangeable_tie(alpha, floor); }
}


// ============================================================================
// Output & Accessors
// ============================================================================

std::size_t CTSolverENETAug::checked_path_step(int step, const char* method) const {
    return inner_ ? inner_->checked_path_step(step, method) : CTSolverBase::checked_path_step(step, method);
}


SparseBetaPath CTSolverENETAug::get_beta_path() const {
    if (!inner_) { return CTSolverBase::get_beta_path(); }
    // The correction first, then the column scales, as CT-ENET
    SparseBetaPath path = inner_->get_beta_path();
    const std::vector<double> factors = correction_factors();
    for (SparseBetaStep& step : path.steps) {
        for (std::size_t k = 0; k < step.val.size(); ++k) { step.val[k] *= factors[k]; }
    }
    scale_sparse_path(path);
    return path;
}


Eigen::VectorXcd CTSolverENETAug::get_beta(int step) const {
    if (!inner_) { return CTSolverBase::get_beta(step); }  // refuses: no path
    Eigen::VectorXcd coef = inner_->get_beta(step);
    const std::vector<double> factors = correction_factors();
    for (std::size_t k = 0; k < factors.size(); ++k) {
        coef(static_cast<Eigen::Index>(inner_->actives_[k])) *= factors[k];
    }
    scale_coefficients(coef);
    return coef;
}


double CTSolverENETAug::get_alpha() const {
    // No current level before the first step
    if (!inner_ || current_step_ == 0) { return 1.0; }

    // r_ mirrors the residual of the inner solver with its ridge rows. The columns of the inner solver hold
    // d2 * x_j, so its level is divided by d2, and by the norm of x_j to stand on columns of norm 1.
    const std::vector<std::size_t>& columns = actives_.empty() ? inactives_ : actives_;
    double lambda1 = 0.0;
    for (const std::size_t j : columns) { lambda1 = std::max(lambda1, std::abs(inner_->get_column(j).dot(r_))); }
    lambda1 /= d2_ * norm_of_the_columns();

    const double total = lambda1 + lambda2_;
    // Guard against division by zero (both penalties zero)
    if (total < eps_) { return 1.0; }
    return lambda1 / total;
}


const std::mt19937& CTSolverENETAug::get_rng() const noexcept {
    return inner_ ? inner_->get_rng() : CTSolverBase::get_rng();
}

// ============================================================================
// De-/Serialization
// ============================================================================

void CTSolverENETAug::connect_loaded_state(const CTSolverENETAug& target) {
    // A solver without data has no buffers and no inner solver
    if (!inner_) {
        if (X_aug_owned_.size() > 0 || D_aug_owned_.size() > 0 || y_aug_owned_.size() > 0) {
            throw misfit("inner_");
        }
        return;
    }
    // The tag is no part of the file. It comes first, so that every text of the inner solver carries it.
    hand_over_message_tag(*inner_, solver_type_to_string());
    inner_->penalty_admits_copies_ = lambda2_ > 0.0;

    check_loaded_standardization();
    if (!fpc::isfinite(lambda2_) || lambda2_ < 0.0) { throw misfit("lambda2_"); }
    if (!fpc::isfinite(d2_) || d2_ <= 0.0 || d2_ > 1.0) { throw misfit("d2_"); }
    const Eigen::Index rows = X_aug_owned_.rows();
    if (static_cast<std::size_t>(X_aug_owned_.cols()) != p_original_ || rows < num_penalty_rows() ||
        static_cast<std::size_t>(rows - num_penalty_rows()) != effective_n_ + intercept_dof()) {
        throw misfit("X_aug_owned_");
    }
    if (static_cast<std::size_t>(D_aug_owned_.cols()) != num_dummies_ || D_aug_owned_.rows() != rows) {
        throw misfit("D_aug_owned_");
    }
    if (y_aug_owned_.size() != rows) { throw misfit("y_aug_owned_"); }
    if (!inner_->fits_system(p_original_, num_dummies_, rows)) { throw misfit("inner_"); }
    if (dropped_indices_ != inner_->dropped_indices_) { throw misfit("dropped_indices_"); }

    // What the archive does not hold comes from the target
    inner_->set_num_threads(target.n_threads_);
    MapMatXcd X_map(X_aug_owned_.data(), rows, X_aug_owned_.cols());
    MapMatXcd D_map(D_aug_owned_.data(), rows, D_aug_owned_.cols());
    inner_->reconnect(X_map, D_map);

    // The saved warnings hold those of the inner solver already
    inner_warnings_taken_ = inner_->get_warnings().size();
    sync_diagnostics_from_inner();
}


void CTSolverENETAug::take_over(CTSolverENETAug& loaded) noexcept {
    // The views of the inner solver point to the heap memory of the buffers, which a move keeps
    inner_ = std::move(loaded.inner_);
    inner_warnings_taken_ = loaded.inner_warnings_taken_;
    knots_ = std::move(loaded.knots_);
    X_aug_owned_ = std::move(loaded.X_aug_owned_);
    D_aug_owned_ = std::move(loaded.D_aug_owned_);
    y_aug_owned_ = std::move(loaded.y_aug_owned_);
    lambda2_ = loaded.lambda2_;
    d2_ = loaded.d2_;
    take_loaded_state(loaded);
}


void CTSolverENETAug::save(const std::string& filename) const {
    save_impl(*this, filename);
}


CTSolverENETAug CTSolverENETAug::load(
    const std::string& filename,
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D
) {
    CTSolverENETAug solver;
    std::ifstream is(filename, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error(
            solver.concat_msg(solver.message_tag(), ": load(): cannot open '", filename, "' for reading.")
        );
    }
    solver.run_load(solver.concat_msg("load() of '", filename, "'"), [&] {
        ctrex::cutils::serialization::CheckedInputArchive iarchive(is);
        solver.load_state(iarchive);
    });

    // The wrapper owns its augmented buffers; the passed maps are only
    // validated against the serialized dimensions (API parity with the
    // sibling solvers).
    if (static_cast<std::size_t>(X.cols()) != solver.p_original_ ||
        static_cast<std::size_t>(D.cols()) != solver.num_dummies_) {
        throw std::invalid_argument(
            solver.concat_msg(solver.message_tag(), ": load(): X and D must have the ", solver.p_original_,
                             " and ", solver.num_dummies_, " columns of the saved state. Got: ", X.cols(),
                             " and ", D.cols())
        );
    }
    return solver;
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
// ============================================================================
