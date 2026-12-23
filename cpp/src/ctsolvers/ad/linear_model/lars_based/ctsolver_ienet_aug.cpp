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

Eigen::MatrixXcd CTSolverIENETAug::buildGroupBlock(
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

void CTSolverIENETAug::centerAndScaleColumns(Eigen::MatrixXcd& A,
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

void CTSolverIENETAug::buildMaps() {
    X_aug_map_ = std::make_unique<MapMatXcd>(
        X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    D_aug_map_ = std::make_unique<MapMatXcd>(
        D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    y_aug_map_ = std::make_unique<MapVecXcd>(
        y_aug_owned_.data(), y_aug_owned_.size());
}


void CTSolverIENETAug::buildInnerSolver(bool normalize, bool intercept,
                                         bool verbose,
                                         CTSolverScalingMode scaling_mode) {
    if (use_lars_inner_) {
        inner_ = std::make_unique<CTSolverLARS>(
            *X_aug_map_, *D_aug_map_, *y_aug_map_,
            normalize, intercept, verbose, scaling_mode);
    } else {
        inner_ = std::make_unique<CTSolverLASSO>(
            *X_aug_map_, *D_aug_map_, *y_aug_map_,
            normalize, intercept, verbose, scaling_mode);
    }
}

// ============================================================================
// Constructor
// ============================================================================

CTSolverIENETAug::CTSolverIENETAug(
    MapMatXcd& X,
    MapMatXcd& D,
    MapVecXcd& y,
    double lambda2,
    const Eigen::VectorXi& groups,
    bool normalize,
    bool intercept,
    bool verbose,
    CTSolverScalingMode scaling_mode,
    bool use_lars_inner
) {
    validateDesign(X, D, y, intercept, "CTSolverIENETAug");
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        throw std::invalid_argument(
            concatMsg("CTSolverIENETAug: lambda2 must be non-negative. Got: ", lambda2));
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure --------------------------------------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "CTSolverIENETAug: groups length must equal the number of "
            "predictors p.");
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "CTSolverIENETAug: groups must be 0-based non-negative ids.");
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
                    "CTSolverIENETAug: group ids are non-contiguous (id " +
                    std::to_string(m) + " is missing).");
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
    dummy_start_idx_ = p;
    normalize_       = normalize;
    intercept_       = intercept;
    verbose_         = verbose;
    effective_n_     = static_cast<std::size_t>(X.rows()) - (intercept ? 1 : 0);

    bool inner_normalize = normalize;
    bool inner_intercept = intercept;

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
                "CTSolverIENETAug: D.cols() must be a multiple of X.cols() "
                "(one group-aligned dummy layer per p columns).");
        }
        const std::size_t w = L / p;  // number of dummy layers

        const auto n     = static_cast<Eigen::Index>(X.rows());
        const auto p_idx = static_cast<Eigen::Index>(p);
        const auto L_idx = static_cast<Eigen::Index>(L);
        const auto M_idx = static_cast<Eigen::Index>(M);

        const Eigen::MatrixXcd B = buildGroupBlock(groups_, M_, lambda2_);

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
        centerAndScaleColumns(X_data, eps_, scaling_mode, intercept, normalize);
        centerAndScaleColumns(D_data, eps_, scaling_mode, intercept, normalize);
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

        inner_normalize = false;
        inner_intercept = false;
    }

    buildMaps();
    buildInnerSolver(inner_normalize, inner_intercept, verbose, scaling_mode);
    syncDiagnosticsFromInner();
}

// ============================================================================
// Core interface delegation
// ============================================================================

void CTSolverIENETAug::executeStep(std::size_t T_stop, bool early_stop) {
    inner_->executeStep(T_stop, early_stop);
    syncDiagnosticsFromInner();
}


void CTSolverIENETAug::syncDiagnosticsFromInner() {
    if (!inner_) { return; }

    RSS_             = inner_->getRSS();
    R2_              = inner_->getR2();
    DoF_             = inner_->getDoF();
    actions_         = inner_->getActions();
    actives_         = inner_->getActives();
    inactives_       = inner_->getInactives();
    dropped_indices_ = inner_->getDroppedIndices();
    r_               = inner_->getResiduals();
    currentStep_     = inner_->getNumSteps();
    count_active_dummies_ = inner_->getActiveDummyIndices().size();
    is_connected_    = inner_->isConnected();
    warnings_        = inner_->getWarnings();
}


Scalar CTSolverIENETAug::getIntercept(int step) const {
    return inner_->getIntercept(step);
}

// ============================================================================
// Setters forwarded to the inner solver
// ============================================================================

void CTSolverIENETAug::setTolerance(double tol) {
    CTSolverBase::setTolerance(tol);  // checks first: a refusal changes nothing
    if (inner_) { inner_->setTolerance(tol); }
}


void CTSolverIENETAug::setTieSeed(uint32_t seed) {
    CTSolverBase::setTieSeed(seed);
    if (inner_) { inner_->setTieSeed(seed); }
}


void CTSolverIENETAug::setExchangeableTie(double alpha, double floor) {
    CTSolverBase::setExchangeableTie(alpha, floor);
    if (inner_) { inner_->setExchangeableTie(alpha, floor); }
}


SparseBetaPath CTSolverIENETAug::getBetaPathSparse() const {
    // Coefficients on the normalized augmented-column scale (no global
    // rescaling factor exists for the IEN; see the class documentation).
    return inner_->getBetaPathSparse();
}


Eigen::VectorXcd CTSolverIENETAug::getBeta(int step) const {
    return inner_->getBeta(step);
}

// ============================================================================
// De-/Serialization
// ============================================================================

void CTSolverIENETAug::save(const std::string& filename) const {
    saveImpl(*this, filename);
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
            solver.concatMsg(solver.solverTypeToString(),
                             "::load: Cannot open '", filename, "'")
        );
    }
    cereal::PortableBinaryInputArchive iarchive(is);
    iarchive(solver);

    if (static_cast<std::size_t>(X.cols()) != solver.p_original_ ||
        static_cast<std::size_t>(D.cols()) != solver.num_dummies_) {
        throw std::runtime_error(
            solver.concatMsg(solver.solverTypeToString(),
                             "::load: X/D dimensions do not match serialized state.")
        );
    }
    return solver;
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
// ============================================================================
