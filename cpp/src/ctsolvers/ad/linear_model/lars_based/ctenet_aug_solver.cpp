// ============================================================================
// ctenet_aug_solver.cpp
// ============================================================================
/**
 * @file ctenet_aug_solver.cpp
 *
 * @brief Implementation of CTENETAug_Solver: thin wrapper around an inner
 * CT-LASSO solver on a data-augmented system encoding the EN ridge
 * penalty.
 */
// ============================================================================

// std includes
#include <cmath>
#include <fstream>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctenet_aug_solver.hpp>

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

Eigen::MatrixXcd CTENETAug_Solver::buildXAug(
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

Eigen::MatrixXcd CTENETAug_Solver::buildDAug(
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

Eigen::VectorXcd CTENETAug_Solver::buildYAug(
    const MapVecXcd& y,
    std::size_t pL)
{
    const auto n      = static_cast<Eigen::Index>(y.size());
    const auto pL_idx = static_cast<Eigen::Index>(pL);
    Eigen::VectorXcd y_aug(n + pL_idx);
    y_aug.head(n) = y;
    y_aug.tail(pL_idx).setZero();
    return y_aug;
}

// ----------------------------------------------------------------------------

void CTENETAug_Solver::buildMaps() {
    X_aug_map_ = std::make_unique<MapMatXcd>(
        X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    D_aug_map_ = std::make_unique<MapMatXcd>(
        D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    y_aug_map_ = std::make_unique<MapVecXcd>(
        y_aug_owned_.data(), y_aug_owned_.size());
}


void CTENETAug_Solver::buildInnerSolver(bool normalize, bool intercept,
                                        bool verbose,
                                        ScalingMode scaling_mode) {
    if (use_lars_inner_) {
        // Pure CT-LARS inner solver: never drops variables.
        inner_ = std::make_unique<CTLARS_Solver>(
            *X_aug_map_, *D_aug_map_, *y_aug_map_,
            normalize, intercept, verbose, scaling_mode);
    } else {
        // Default CT-LASSO inner solver: can drop variables at the
        // modulus-minimum crossing.
        inner_ = std::make_unique<CTLASSO_Solver>(
            *X_aug_map_, *D_aug_map_, *y_aug_map_,
            normalize, intercept, verbose, scaling_mode);
    }
}

// ============================================================================
// Constructor
// ============================================================================

CTENETAug_Solver::CTENETAug_Solver(
    MapMatXcd& X,
    MapMatXcd& D,
    MapVecXcd& y,
    double lambda2,
    bool normalize,
    bool intercept,
    bool verbose,
    ScalingMode scaling_mode,
    bool use_lars_inner
) {
    validateDesign(X, D, y, intercept, "CTENETAug_Solver");
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        throw std::invalid_argument(
            concatMsg("CTENETAug_Solver: lambda2 must be non-negative. Got: ", lambda2));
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
    dummy_start_idx_ = p;
    normalize_ = normalize;
    intercept_ = intercept;
    verbose_ = verbose;
    effective_n_ = static_cast<std::size_t>(X.rows()) - (intercept ? 1 : 0);

    // Inner-solver preprocessing configuration. Defaults to the caller's
    // request (used only for the non-augmented lambda2 == 0 path, where
    // the external scaling of X/D must be respected).
    bool inner_normalize      = normalize;
    bool inner_intercept      = intercept;
    ScalingMode inner_scaling = scaling_mode;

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
        X_aug_owned_ = buildXAug(X, p, L, d1, d2_);
        D_aug_owned_ = buildDAug(D, p, L, d1, d2_);
        y_aug_owned_ = buildYAug(y, p + L);

        // Run the inner CT-LASSO on the augmented system AS CONSTRUCTED
        // (normalize=false, intercept=false): the machine-precision
        // equivalence with the Gram-based CTENET_Solver requires the
        // augmented columns to be fed verbatim — inner re-normalization
        // makes the path diverge. The caller is responsible for any
        // external scaling of X/D and centering of y (same contract as
        // the real-valued reference).
        inner_normalize = false;
        inner_intercept = false;
        inner_scaling   = scaling_mode;
    }

    buildMaps();
    buildInnerSolver(inner_normalize, inner_intercept, verbose, inner_scaling);
    syncDiagnosticsFromInner();
}

// ============================================================================
// Core interface delegation
// ============================================================================

void CTENETAug_Solver::executeStep(std::size_t T_stop, bool early_stop) {
    inner_->executeStep(T_stop, early_stop);
    syncDiagnosticsFromInner();
}


void CTENETAug_Solver::syncDiagnosticsFromInner() {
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


Scalar CTENETAug_Solver::getIntercept(int step) const {
    return inner_->getIntercept(step);
}

// ============================================================================
// Setters forwarded to the inner solver
// ============================================================================

void CTENETAug_Solver::setTolerance(double tol) {
    CTSolver_Base::setTolerance(tol);  // checks first: a refusal changes nothing
    if (inner_) { inner_->setTolerance(tol); }
}


void CTENETAug_Solver::setTieSeed(uint32_t seed) {
    CTSolver_Base::setTieSeed(seed);
    if (inner_) { inner_->setTieSeed(seed); }
}


void CTENETAug_Solver::setExchangeableTie(double alpha, double floor) {
    CTSolver_Base::setExchangeableTie(alpha, floor);
    if (inner_) { inner_->setExchangeableTie(alpha, floor); }
}


SparseBetaPath CTENETAug_Solver::getBetaPathSparse() const {
    // Inner LASSO betas are in the augmented space (scaled by d2).
    // Divide by d2 (= multiply by sqrt(1+lambda2)) to recover
    // original-scale (naive-EN) coefficients.
    SparseBetaPath sp = inner_->getBetaPathSparse();
    for (SparseBetaStep& step : sp.steps) {
        for (Scalar& v : step.val) { v /= d2_; }
    }
    return sp;
}


Eigen::VectorXcd CTENETAug_Solver::getBeta(int step) const {
    return inner_->getBeta(step) / d2_;
}

// ============================================================================
// De-/Serialization
// ============================================================================

void CTENETAug_Solver::save(const std::string& filename) const {
    saveImpl(*this, filename);
}


CTENETAug_Solver CTENETAug_Solver::load(
    const std::string& filename,
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D
) {
    CTENETAug_Solver solver;
    std::ifstream is(filename, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error(
            solver.concatMsg(solver.solverTypeToString(),
                             "::load: Cannot open '", filename, "'")
        );
    }
    cereal::PortableBinaryInputArchive iarchive(is);
    iarchive(solver);

    // The wrapper owns its augmented buffers; the passed maps are only
    // validated against the serialized dimensions (API parity with the
    // sibling solvers).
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
