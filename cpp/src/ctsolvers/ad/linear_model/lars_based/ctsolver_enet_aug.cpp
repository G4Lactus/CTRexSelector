// ============================================================================
// ctsolver_enet_aug.cpp
// ============================================================================
/**
 * @file ctsolver_enet_aug.cpp
 *
 * @brief Implementation of CTSolverENETAug: thin wrapper around an inner
 * CT-LASSO solver on a data-augmented system encoding the EN ridge
 * penalty.
 */
// ============================================================================

// std includes
#include <cmath>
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
// Static helpers
// ============================================================================

Eigen::MatrixXcd CTSolverENETAug::build_X_aug(
    const MapMatXcd& X,
    std::size_t p,
    std::size_t L,
    double d1,
    double d2)
{
    const auto n     = static_cast<Eigen::Index>(X.rows());
    const auto p_idx = static_cast<Eigen::Index>(p);
    const auto L_idx = static_cast<Eigen::Index>(L);

    // d2 * [ X      ]   (n rows: data)
    //      [ d1*Ip  ]   (p rows: X ridge block, REAL constants)
    //      [ 0      ]   (L rows: D-ridge placeholder)
    Eigen::MatrixXcd X_aug =
        Eigen::MatrixXcd::Zero(n + p_idx + L_idx, p_idx);
    X_aug.topRows(n) = d2 * X;
    for (Eigen::Index j = 0; j < p_idx; ++j) {
        X_aug(n + j, j) = Scalar(d2 * d1, 0.0);
    }
    return X_aug;
}

// ----------------------------------------------------------------------------

Eigen::MatrixXcd CTSolverENETAug::build_D_aug(
    const MapMatXcd& D,
    std::size_t p,
    std::size_t L,
    double d1,
    double d2)
{
    const auto n     = static_cast<Eigen::Index>(D.rows());
    const auto p_idx = static_cast<Eigen::Index>(p);
    const auto L_idx = static_cast<Eigen::Index>(L);

    // d2 * [ D      ]   (n rows: data)
    //      [ 0      ]   (p rows: X-ridge placeholder)
    //      [ d1*IL  ]   (L rows: D ridge block, REAL constants)
    Eigen::MatrixXcd D_aug =
        Eigen::MatrixXcd::Zero(n + p_idx + L_idx, L_idx);
    D_aug.topRows(n) = d2 * D;
    for (Eigen::Index j = 0; j < L_idx; ++j) {
        D_aug(n + p_idx + j, j) = Scalar(d2 * d1, 0.0);
    }
    return D_aug;
}

// ----------------------------------------------------------------------------

Eigen::VectorXcd CTSolverENETAug::build_y_aug(
    const MapVecXcd& y,
    std::size_t p_L)
{
    const auto n      = static_cast<Eigen::Index>(y.size());
    const auto p_L_idx = static_cast<Eigen::Index>(p_L);
    Eigen::VectorXcd y_aug(n + p_L_idx);
    y_aug.head(n) = y;
    y_aug.tail(p_L_idx).setZero();
    return y_aug;
}

// ----------------------------------------------------------------------------

void CTSolverENETAug::build_maps() {
    X_aug_map_ = std::make_unique<MapMatXcd>(
        X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    D_aug_map_ = std::make_unique<MapMatXcd>(
        D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    y_aug_map_ = std::make_unique<MapVecXcd>(
        y_aug_owned_.data(), y_aug_owned_.size());
}


void CTSolverENETAug::build_inner_solver(bool normalize, bool intercept, bool precentered,
                                        bool verbose,
                                        CTSolverScalingMode scaling_mode, long long tie_seed) {
    CTSolverOptions inner_options;
    inner_options.normalize = normalize;
    inner_options.intercept = intercept;
    inner_options.precentered = precentered;
    inner_options.verbose = verbose;
    inner_options.scaling_mode = scaling_mode;
    // The inner engine breaks the ties: a seed below 0 must reach it, the default of its options is fixed
    inner_options.tie_seed = tie_seed;
    // The regions of a wrapper are the ones of its inner solver
    inner_options.n_threads = n_threads_;
    if (use_lars_inner_) {
        // Pure CT-LARS inner solver: never drops variables.
        inner_ = std::make_unique<CTSolverLARS>(*X_aug_map_, *D_aug_map_, *y_aug_map_, inner_options);
    } else {
        // Default CT-LASSO inner solver: can drop variables at the
        // modulus-minimum crossing.
        inner_ = std::make_unique<CTSolverLASSO>(*X_aug_map_, *D_aug_map_, *y_aug_map_, inner_options);
    }
    // The inner solver speaks under the tag of this solver
    hand_over_message_tag(*inner_, solver_type_to_string());
}

// ============================================================================
// Constructor
// ============================================================================

CTSolverENETAug::CTSolverENETAug(
    MapMatXcd& X,
    MapMatXcd& D,
    MapVecXcd& y,
    const CTSolverOptions& options
) {
    const double lambda2 = options.lambda2;
    const bool normalize = options.normalize;
    const bool intercept = options.intercept;
    const bool verbose = options.verbose;
    const CTSolverScalingMode scaling_mode = options.scaling_mode;
    const bool use_lars_inner = options.aug_use_lars;

    validate_design(X, D, y, intercept, shared_check_owner);
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        throw std::invalid_argument(
            concat_msg("CTENETAug: lambda2 must be >= 0. Got: ", ctrex::cutils::text::number(lambda2)));
    }
    lambda2_ = lambda2;
    use_lars_inner_ = use_lars_inner;
    const double d1 = std::sqrt(lambda2_);
    d2_ = 1.0 / std::sqrt(1.0 + lambda2_);

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // Populate the inherited static metadata so the base getters and the
    // synced diagnostics operate in the original (p + L) index space.
    p_original_ = p;
    num_dummies_ = L;
    dummy_start_index_ = p;
    normalize_ = normalize;
    intercept_ = intercept;
    precentered_ = options.precentered;
    verbose_ = verbose;
    n_threads_ = resolve_thread_budget(options.n_threads, shared_check_owner);
    effective_n_ = static_cast<std::size_t>(X.rows()) - intercept_dof();

    // Inner-solver preprocessing configuration. Defaults to the caller's
    // request (used only for the non-augmented lambda2 == 0 path, where
    // the external scaling of X/D must be respected).
    bool inner_normalize      = normalize;
    bool inner_intercept      = intercept;
    CTSolverScalingMode inner_scaling = scaling_mode;

    if (lambda2_ == 0.0) {
        // lambda2 = 0: no ridge penalty. CTENETAug collapses to CT-LASSO
        // on the original data — no augmentation rows, d2_ = 1.0 (already
        // set). Using the augmented (n+p+L)-row system here would inflate
        // effective_n_ from n to n+p+L, corrupting the active-set caps.
        X_aug_owned_ = Eigen::MatrixXcd(X);
        D_aug_owned_ = Eigen::MatrixXcd(D);
        y_aug_owned_ = Eigen::VectorXcd(y);
    } else {
        // lambda2 > 0: build the augmented system.
        X_aug_owned_ = build_X_aug(X, p, L, d1, d2_);
        D_aug_owned_ = build_D_aug(D, p, L, d1, d2_);
        y_aug_owned_ = build_y_aug(y, p + L);

        // The inner CT-LASSO is a reader on the augmented system: the equivalence with the Gram-based
        // CTSolverENET needs the augmented columns as built, a second scaling makes the paths diverge.
        // The caller scales X and D, centers X, D and y, and states the centering with precentered.
        inner_normalize = false;
        inner_intercept = false;
        inner_scaling   = scaling_mode;
    }

    build_maps();
    // The inner solver counts the intercept of data that the caller centered: the vector that is 1 on the
    // data rows and 0 on the ridge rows then lies in the left null space of the augmented system
    build_inner_solver(inner_normalize, inner_intercept, options.precentered, verbose, inner_scaling,
                       options.tie_seed);
    sync_diagnostics_from_inner();

    // The tolerance, the tie seed and the tie band of the options, for this solver and its inner one
    set_tolerance(options.tol);
    if (options.tie_seed >= 0) { set_tie_seed(tie_engine_seed(options.tie_seed)); }
    set_exchangeable_tie(options.exch_tie_alpha, options.exch_tie_floor);
}

// ============================================================================
// Core interface delegation
// ============================================================================

void CTSolverENETAug::execute_step(std::size_t T_stop, bool early_stop) {
    inner_->execute_step(T_stop, early_stop);
    sync_diagnostics_from_inner();
}


void CTSolverENETAug::sync_diagnostics_from_inner() {
    if (!inner_) { return; }

    rss_             = inner_->get_rss();
    r2_              = inner_->get_r2();
    dof_             = inner_->get_dof();
    actions_         = inner_->get_actions();
    actives_         = inner_->get_actives();
    inactives_       = inner_->get_inactives();
    dropped_indices_ = inner_->get_dropped_indices();
    r_               = inner_->get_residuals();
    current_step_     = inner_->get_num_steps();
    num_active_dummies_ = inner_->get_active_dummy_indices().size();
    is_connected_    = inner_->is_connected();
    warnings_        = inner_->get_warnings();
}


Scalar CTSolverENETAug::get_intercept(int step) const {
    return inner_->get_intercept(step);
}

// ============================================================================
// Setters forwarded to the inner solver
// ============================================================================

void CTSolverENETAug::set_tolerance(double tol) {
    CTSolverBase::set_tolerance(tol);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_tolerance(tol); }
}


void CTSolverENETAug::set_tie_seed(uint32_t seed) {
    CTSolverBase::set_tie_seed(seed);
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


SparseBetaPath CTSolverENETAug::get_beta_path() const {
    // Inner LASSO betas are in the augmented space (scaled by d2).
    // Divide by d2 (= multiply by sqrt(1+lambda2)) to recover
    // original-scale (naive-EN) coefficients.
    SparseBetaPath sp = inner_->get_beta_path();
    for (SparseBetaStep& step : sp.steps) {
        for (Scalar& v : step.val) { v /= d2_; }
    }
    return sp;
}


Eigen::VectorXcd CTSolverENETAug::get_beta(int step) const {
    return inner_->get_beta(step) / d2_;
}

// ============================================================================
// De-/Serialization
// ============================================================================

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
    cereal::PortableBinaryInputArchive iarchive(is);
    iarchive(solver);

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
