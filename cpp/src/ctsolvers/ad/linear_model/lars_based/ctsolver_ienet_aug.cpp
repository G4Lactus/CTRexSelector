// ============================================================================
// ctsolver_ienet_aug.cpp
// ============================================================================
/**
 * @file ctsolver_ienet_aug.cpp
 *
 * @brief Implementation of CTSolverIENETAug: thin wrapper around an inner
 * CT-LASSO / CT-LARS on the group-informed row-augmented system encoding
 * the Informed Elastic Net (IEN) penalty.
 */
// ============================================================================

// std includes
#include <cmath>
#include <fstream>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_ienet_aug.hpp>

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

Eigen::MatrixXcd CTSolverIENETAug::build_group_block(
    const Eigen::VectorXi& groups,
    std::size_t M,
    double lambda2)
{
    const auto p     = groups.size();
    const auto M_idx = static_cast<Eigen::Index>(M);
    const double sqrt_l2 = std::sqrt(lambda2);

    // Group sizes p_m.
    Eigen::VectorXd sizes = Eigen::VectorXd::Zero(M_idx);
    for (Eigen::Index j = 0; j < p; ++j) {
        sizes(groups(j)) += 1.0;
    }

    // B(m, j) = sqrt(lambda2) / sqrt(p_m) on group-m columns (Theorem 1,
    // Machkour et al., CAMSAP 2023) — REAL constants in the complex block.
    Eigen::MatrixXcd B = Eigen::MatrixXcd::Zero(M_idx, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const Eigen::Index m = groups(j);
        B(m, j) = Scalar(sqrt_l2 / std::sqrt(sizes(m)), 0.0);
    }
    return B;
}

// ----------------------------------------------------------------------------

void CTSolverIENETAug::center_and_scale_columns(Eigen::MatrixXcd& A,
                                              double eps,
                                              CTSolverScalingMode scaling_mode,
                                              bool center,
                                              bool scale)
{
    const Eigen::Index n_rows = A.rows();
    if (n_rows == 0 || (!center && !scale)) { return; }

    // z-score divides by the magnitude sample SD = ||x_c|| / sqrt(rows-1);
    // fall back to plain L2 if rows < 2. Mirrors the shared
    // data-normalizer convention.
    const double sd_factor =
        (scaling_mode == CTSolverScalingMode::ZSCORE && n_rows > 1)
            ? std::sqrt(static_cast<double>(n_rows - 1))
            : 1.0;

    for (Eigen::Index j = 0; j < A.cols(); ++j) {
        if (center) { A.col(j).array() -= A.col(j).mean(); }
        if (!scale) { continue; }
        double scale_j = A.col(j).norm() / sd_factor;
        // Degenerate (near-constant) column: keep scale 1.0 instead of
        // throwing, consistent with the shared normalizer helpers.
        if (scale_j < eps) { scale_j = 1.0; }
        A.col(j) /= scale_j;
    }
}

// ----------------------------------------------------------------------------

void CTSolverIENETAug::build_maps() {
    X_aug_map_ = std::make_unique<MapMatXcd>(
        X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    D_aug_map_ = std::make_unique<MapMatXcd>(
        D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    y_aug_map_ = std::make_unique<MapVecXcd>(
        y_aug_owned_.data(), y_aug_owned_.size());
}


void CTSolverIENETAug::build_inner_solver(bool normalize, bool intercept, bool precentered,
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
        inner_ = std::make_unique<CTSolverLARS>(*X_aug_map_, *D_aug_map_, *y_aug_map_, inner_options);
    } else {
        inner_ = std::make_unique<CTSolverLASSO>(*X_aug_map_, *D_aug_map_, *y_aug_map_, inner_options);
    }
    // The inner solver speaks under the tag of this solver
    hand_over_message_tag(*inner_, solver_type_to_string());
}

// ============================================================================
// Constructor
// ============================================================================

CTSolverIENETAug::CTSolverIENETAug(
    MapMatXcd& X,
    MapMatXcd& D,
    MapVecXcd& y,
    const Eigen::VectorXi& groups,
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
            concat_msg("CTIENETAug: lambda2 must be >= 0. Got: ", ctrex::cutils::text::number(lambda2)));
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure --------------------------------------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "CTIENETAug: groups must have one entry per predictor. Got: " + std::to_string(groups.size()) +
            " entries and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "CTIENETAug: the group ids must run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(groups(j)));
        }
        if (groups(j) > max_id) { max_id = groups(j); }
    }
    const std::size_t M = static_cast<std::size_t>(max_id + 1);
    {
        std::vector<bool> seen(M, false);
        for (Eigen::Index j = 0; j < groups.size(); ++j) {
            seen[static_cast<std::size_t>(groups(j))] = true;
        }
        for (std::size_t m = 0; m < M; ++m) {
            if (!seen[m]) {
                throw std::invalid_argument(
                    "CTIENETAug: the group ids must run from 0 to M - 1 without gaps. The id " +
                    std::to_string(m) + " is missing.");
            }
        }
    }

    lambda2_        = lambda2;
    groups_         = groups;
    M_              = M;
    use_lars_inner_ = use_lars_inner;

    // Populate the inherited static metadata so the base getters and the
    // synced diagnostics operate in the original (p + L) index space.
    p_original_      = p;
    num_dummies_     = L;
    dummy_start_index_ = p;
    normalize_       = normalize;
    intercept_       = intercept;
    precentered_     = options.precentered;
    verbose_         = verbose;
    n_threads_ = resolve_thread_budget(options.n_threads, shared_check_owner);
    effective_n_     = static_cast<std::size_t>(X.rows()) - intercept_dof();

    bool inner_normalize = normalize;
    bool inner_intercept = intercept;
    bool inner_precentered = options.precentered;

    if (lambda2_ == 0.0) {
        // lambda2 = 0: the group penalty vanishes. CTIENETAug collapses to
        // a plain CT-LASSO / CT-LARS on the original data — no
        // augmentation rows (mirror of CTSolverENETAug's degenerate path;
        // the (n+M)-row system would inflate effective_n_).
        X_aug_owned_ = Eigen::MatrixXcd(X);
        D_aug_owned_ = Eigen::MatrixXcd(D);
        y_aug_owned_ = Eigen::VectorXcd(y);
    } else {
        // The CT-Rex GVS dummy convention: D consists of L/p layers of p
        // columns, dummy column j of each layer sharing variable j's
        // group, so the group-ridge block B tiles once per layer.
        if (L % p != 0) {
            throw std::invalid_argument(
                "CTIENETAug: the number of dummies must be a multiple of p, one group-aligned dummy layer "
                "per p columns. Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
        }
        const std::size_t w = L / p;  // number of dummy layers

        const auto n     = static_cast<Eigen::Index>(X.rows());
        const auto p_idx = static_cast<Eigen::Index>(p);
        const auto L_idx = static_cast<Eigen::Index>(L);
        const auto M_idx = static_cast<Eigen::Index>(M);

        const Eigen::MatrixXcd B = build_group_block(groups_, M_, lambda2_);

        // Standardize the DATA blocks FIRST (honoring the caller's
        // normalize/intercept flags and ScalingMode), THEN append the
        // group-ridge rows. The augmented columns are NOT re-normalized
        // and the B rows are never centered (centering would turn their
        // structural zeros into -mean entries, weakly coupling all
        // groups); the appended zero responses stay exactly zero. The
        // pre-augmentation convention makes this wrapper exactly
        // equivalent to the native CT-IENET path (deliberate deviation
        // from R lm_dummy.R, which rescales the augmented system).
        Eigen::MatrixXcd X_data = X;
        Eigen::MatrixXcd D_data = D;
        Eigen::VectorXcd y_data = y;
        center_and_scale_columns(X_data, eps_, scaling_mode, intercept, normalize);
        center_and_scale_columns(D_data, eps_, scaling_mode, intercept, normalize);
        if (intercept) { y_data.array() -= y_data.mean(); }

        // X_aug = [ X ; B ]  ((n + M) x p). No global 1/sqrt(1+lambda2)
        // factor for the IEN (Theorem 1).
        X_aug_owned_.resize(n + M_idx, p_idx);
        X_aug_owned_.topRows(n)        = X_data;
        X_aug_owned_.bottomRows(M_idx) = B;

        // D_aug = [ D ; B tiled per layer ]  ((n + M) x L).
        D_aug_owned_.resize(n + M_idx, L_idx);
        D_aug_owned_.topRows(n) = D_data;
        for (std::size_t li = 0; li < w; ++li) {
            D_aug_owned_.block(n, static_cast<Eigen::Index>(li) * p_idx,
                               M_idx, p_idx) = B;
        }

        // y_aug = [ y ; 0_M ].
        y_aug_owned_.resize(n + M_idx);
        y_aug_owned_.head(n) = y_data;
        y_aug_owned_.tail(M_idx).setZero();

        // The inner solver is a reader. Centered data blocks (intercept or precentered) have the left null
        // vector [1_n; 0_M], so the inner solver counts the intercept: row bound n - 1 + M, as CTSolverIENET
        inner_normalize = false;
        inner_intercept = false;
        inner_precentered = intercept_dof() == 1;
    }

    build_maps();
    build_inner_solver(inner_normalize, inner_intercept, inner_precentered, verbose, scaling_mode,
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

void CTSolverIENETAug::execute_step(std::size_t T_stop, bool early_stop) {
    inner_->execute_step(T_stop, early_stop);
    sync_diagnostics_from_inner();
}


void CTSolverIENETAug::sync_diagnostics_from_inner() {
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


Scalar CTSolverIENETAug::get_intercept(int step) const {
    return inner_->get_intercept(step);
}

// ============================================================================
// Setters forwarded to the inner solver
// ============================================================================

void CTSolverIENETAug::set_tolerance(double tol) {
    CTSolverBase::set_tolerance(tol);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_tolerance(tol); }
}


void CTSolverIENETAug::set_tie_seed(uint32_t seed) {
    CTSolverBase::set_tie_seed(seed);
    if (inner_) { inner_->set_tie_seed(seed); }
}


void CTSolverIENETAug::set_num_threads(int n_threads) {
    CTSolverBase::set_num_threads(n_threads);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_num_threads(n_threads); }
}


void CTSolverIENETAug::set_exchangeable_tie(double alpha, double floor) {
    CTSolverBase::set_exchangeable_tie(alpha, floor);
    if (inner_) { inner_->set_exchangeable_tie(alpha, floor); }
}


SparseBetaPath CTSolverIENETAug::get_beta_path() const {
    // Coefficients on the normalized augmented-column scale (no global
    // rescaling factor exists for the IEN; see the class documentation).
    return inner_->get_beta_path();
}


Eigen::VectorXcd CTSolverIENETAug::get_beta(int step) const {
    return inner_->get_beta(step);
}

// ============================================================================
// De-/Serialization
// ============================================================================

void CTSolverIENETAug::save(const std::string& filename) const {
    save_impl(*this, filename);
}


CTSolverIENETAug CTSolverIENETAug::load(
    const std::string& filename,
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D
) {
    CTSolverIENETAug solver;
    std::ifstream is(filename, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error(
            solver.concat_msg(solver.message_tag(), ": load(): cannot open '", filename, "' for reading.")
        );
    }
    cereal::PortableBinaryInputArchive iarchive(is);
    iarchive(solver);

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
