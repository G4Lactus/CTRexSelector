// ===================================================================================
// ctrex_gvs.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_GVS_CTREX_GVS_HPP
#define CTREX_SELECTOR_METHODS_CTREX_GVS_CTREX_GVS_HPP
// ===================================================================================
/**
 * @file ctrex_gvs.hpp
 *
 * @brief Complex T-Rex selector with Grouped Variable Selection (GVS).
 *
 * @details Complex T-Rex GVS on the SOLVER-ENCAPSULATED architecture of
 * the real-valued TRexSelector reference (post-eee2584 mechanics):
 *
 * 1. Grouping: EITHER hierarchical clustering of the RAW column directions
 *    (whatever ctrl.center) on the coherence distance 1 - |rho| with a
 *    fixed-height cut at 1 - corr_max (Route 2, default; the R reference's dynamic
 *    tree cut is intentionally not supported), OR a user-supplied flat
 *    prior cluster assignment (Route 1, prior_groups — oracle groupings
 *    for benchmarks).
 * 2. Cluster-aware dummies: per replicate block, per cluster, complex MVN
 *    draws whose covariance equals the within-cluster Hermitian moment
 *    matrix (complex Cholesky factor times CN(0, I)); dummy column j of a
 *    block is drawn for the cluster of variable j, the group the IEN
 *    solvers give it (R update_cmplx_gvs_dummies writes the clusters one
 *    after the other; the two layouts agree only for index-contiguous
 *    clusters in index order).
 * 3. Solver-encapsulated penalties: GVS hands the runner the PLAIN
 *    working X, CENTER-ONLY dummy blocks (the realized column norms
 *    are KEPT — the chi fluctuation is part of the dummy null, reference
 *    convention), and the working response (X and y centered only under
 *    ctrl.center); the penalty lives in the solver:
 *    - cEN:  en_solver knob — native CTENET (Gram modification) or
 *            CTENET_AUG (row-augmented wrapper); machine-precision
 *            equivalent paths.
 *    - cIEN: ien_solver knob — CTIENET_AUG (Theorem-1 group-augmented
 *            wrapper, default, reference-demo-faithful) or the native
 *            pathwise CTIENET; equivalent paths.
 * 4. lambda_2, unless given explicitly, from the rule lambda_method: by
 *    default (AUTO) EnetCCD_1SE on the cEN track and IenetCCD_1SE on the
 *    cIEN track; the complex ridge CV of the R code (RidgeCV_1SE) stays
 *    selectable.
 *
 * @note Deviations from R (documented): lambda_2 is computed ONCE at
 * select() start with seed-deterministic folds (R re-runs the CV with
 * fresh random folds at every L iteration — a fold-noise artifact); the
 * dynamic tree cut is not ported; the R reference's re-standardization of
 * the AUGMENTED system is gone with the augmentation itself (the
 * solver-encapsulated architecture solves the exact EN/IEN Lagrangian
 * instead of R's per-column-reweighted variant).
 *
 * @note Deviation from the real-valued C++ reference (documented): the
 * reference hands the IEN-AUG wrapper RAW dummy blocks and lets the
 * wrapper center its owned copies; our runner constructs all solvers with
 * normalize=false/intercept=false, so GVS centers ALL dummy blocks itself
 * — mathematically identical, one centering site.
 */
// ===================================================================================

// std includes
#include <cstdint>
#include <random>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>

// ml_methods includes
#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>
#include <ctrex_ml_methods/model_selection/lambda2_cv_diagnostics.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_gvs
namespace ctrex::ctrex_selector_methods::ctrex_gvs {

// ===================================================================================

/**
 * @brief GVS penalty flavor.
 */
enum class GVSType {
    cEN,   // Complex Elastic Net (ridge penalty in the solver)
    cIEN   // Complex Informed Elastic Net (group penalty in the solver)
};


/**
 * @brief Solver realizing the cEN penalty (machine-precision equivalent
 * paths; the native Gram modification avoids the augmented-row blow-up).
 */
enum class ENSolverType {
    CTENET,      // Native Gram-modification CT-LARS-EN (default)
    CTENET_AUG   // Row-augmented wrapper (inner CT-LASSO)
};


/**
 * @brief Solver realizing the cIEN penalty (equivalent paths; the
 * group-augmented wrapper is the reference-demo-faithful default).
 */
enum class IENSolverType {
    CTIENET,      // Native pathwise CT-LARS-IEN
    CTIENET_AUG   // Theorem-1 group-augmented wrapper (default)
};


/**
 * @brief Oracle for the auto-selected L2 penalty lambda_2.
 *
 * @details EN-shaped oracles (RidgeCV_1SE, EnetCCD_*) calibrate lambda_2 in
 * the identity-ridge geometry; for the cIEN track that geometry is WRONG
 * (the CTIENET penalty is the group-mean K, and with EN-shaped calibration
 * better groups make IEN worse — the reference's demo-08 finding). The
 * IenetCCD_* oracles run the 2D (lambda_2 x lambda_1) CV in the exact IEN
 * solver objective with lambda_1 profiled out and return SOLVER-SCALE
 * lambda_2 (no p/2 conversion; only the ZSCORE working-scale factor).
 * Prediction-CV is biased toward small lambda_2 for terminating selectors
 * (it validates shrinkage, not support recovery) — the *_min rules can pin
 * to the lower grid edge; prefer the 1SE rules.
 *
 * RidgeCV_1SE is the legacy R CTrex oracle, kept selectable for parity: its
 * "1SE" band is the SD of the CV curve across the lambda grid (an R quirk,
 * not a fold standard error) — the reference has since dropped it.
 */
enum class LambdaSelectionMethod {
    RidgeCV_1SE,   // Legacy complex ridge CV lambda_1se (R CTrex quirk 1SE).
    EnetCCD_1SE,   // Complex glmnet-CCD ridge CV lambda.1se, LARS-scaled by p/2.
    EnetCCD_min,   // Complex glmnet-CCD ridge CV lambda.min, LARS-scaled by p/2.
    IenetCCD_1SE,  // IEN-geometry 2D CCD CV lambda.1se, solver scale (cIEN only).
    IenetCCD_min,  // IEN-geometry 2D CCD CV lambda.min, solver scale (cIEN only).
    AUTO           // Track default: cEN -> EnetCCD_1SE, cIEN -> IenetCCD_1SE.
};


/**
 * @brief Control parameters of the GVS Complex T-Rex selector.
 */
struct CTRexGVSControlParameter {
    /** @brief Base CTRex control (K, strategies, dummy distribution, ...). */
    ctrex_core::CTRexControlParameter ctrex_ctrl{};

    /** @brief Penalty flavor (default cEN, matching the R default). */
    GVSType gvs_type = GVSType::cEN;

    /** @brief cEN solver realization (default: native CTENET). */
    ENSolverType en_solver = ENSolverType::CTENET;

    /** @brief cIEN solver realization (default: CTIENET_AUG,
     *  reference-demo-faithful). */
    IENSolverType ien_solver = IENSolverType::CTIENET_AUG;

    /** @brief AUG wrappers only: use a pure CT-LARS inner solver instead
     *  of the default CT-LASSO (diagnostic / parity option). */
    bool aug_use_lars_inner = false;

    /** @brief Optional prior cluster assignment (length p, ids from 0 to
     *  M - 1 without gaps, M <= p). Empty (default) triggers Route 2
     *  (auto-clustering via HAC); non-empty skips the clustering and uses
     *  the labels directly (Route 1 — oracle groupings for benchmarks).
     *  The per-cluster dummy covariances are still estimated from X. */
    std::vector<Eigen::Index> prior_groups{};

    /** @brief Clustering linkage (R default "single"). */
    ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod hc_linkage =
        ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod::Single;

    /** @brief Correlation threshold in (0, 1): the tree is cut at height
     *  1 - corr_max (R hc_tree_cut_height, default 0.5). */
    double corr_max = 0.5;

    /** @brief L2 penalty, finite; negative = auto via the configured lambda oracle.
     *  A fixed value (>= 0) is interpreted in the WORKING column scale
     *  (ctrex_ctrl.scaling_mode): under ZSCORE the columns have squared norm
     *  (n - 1) instead of 1, so a value calibrated for unit-L2 columns must
     *  be multiplied by (n - 1) by the caller if the same effective
     *  shrinkage is desired. Under NONE the working scale is the unit-L2
     *  standard (see the ScalingMode::NONE contract; both fixed and
     *  auto-computed values are treated exactly as under L2). Auto-computed
     *  values are converted to the working scale internally (GVS selection
     *  is scaling-mode invariant). */
    double lambda_2 = -1.0;

    /** @brief Oracle used when lambda_2 < 0. Default AUTO resolves by track:
     *  cEN -> EnetCCD_1SE, cIEN -> IenetCCD_1SE (the IEN-geometry tuner;
     *  see the LambdaSelectionMethod doc). IenetCCD_* with gvs_type == cEN
     *  throws (they consume the group structure). */
    LambdaSelectionMethod lambda_method = LambdaSelectionMethod::AUTO;

    /** @brief Grid ratio of RidgeCV_1SE and EnetCCD_* (the lambda_min_ratio
     *  of EnetCCD_*; R call site: 1e-3). */
    double cv_epsilon = 1e-3;

    /** @brief Grid size of RidgeCV_1SE and EnetCCD_* (R call site: 100). */
    int cv_L = 100;

    /** @brief Folds of every lambda_2 rule, in [2, n] (R call site: 10). */
    int cv_nfolds = 10;

    /** @brief IenetCCD_* only: lambda_2 grid size of the 2D scan (NOT cv_L —
     *  the scan is a 2D surface; warm-started across lambda_2, so cost grows
     *  sublinearly; reference default 100). */
    Eigen::Index cv_n_lambda2 = 100;

    /** @brief IenetCCD_* only: nuisance lambda_1 path length (profiled out;
     *  the reference measured 40 as the smallest value reproducing the
     *  100-point picks — cost is U-shaped in this parameter). */
    Eigen::Index cv_n_lambda1 = 40;

    /** @brief Seed for the CV fold permutation; negative = derive from the
     *  selector seed (deterministic when the selector seed is >= 0, hardware
     *  entropy otherwise). Lives in its own derivation domain, separate from
     *  the 64-bit dummy block seeds. */
    std::int64_t cv_seed = -1;
};


/**
 * @brief GVS-specific diagnostics attached to the selection.
 */
struct GVSInfo {
    /** @brief L2 penalty actually used (given or CV-selected). */
    double lambda2_used{};

    /** @brief Number of clusters at the cut. */
    int max_clusters{};

    /** @brief Cluster sizes (cluster order). */
    std::vector<Eigen::Index> cluster_sizes;

    /** @brief Per-variable cluster labels in [1, max_clusters]. */
    std::vector<int> cluster_labels;
};


/**
 * @brief Complex T-Rex selector with grouped variable selection.
 */
class CTRexGVSSelector : public ctrex_core::CTRexSelector {
public:
    /**
     * @brief Construct a GVS Complex T-Rex selector.
     *
     * @param X Complex design matrix (n x p); normalized IN PLACE through
     * the Map and restored at the end of select() or on destruction (see
     * CTRexSelector).
     * @param y Complex response vector (n); copied, and the copy is centered
     * only under ctrl.center (see CTRexSelector).
     * @param tFDR Target FDR level in [0, 1] (NaN is refused).
     * @param gvs_ctrl GVS control parameters.
     * @param seed Seed for dummy generation and CV folds (< 0: random).
     * @param verbose Verbose progress output.
     *
     * @throws std::invalid_argument, with X given back, for a corr_max
     * outside (0, 1), a lambda_2 that is not finite, a size of the lambda_2
     * cross-validation out of range, p < 2 without prior_groups, and
     * malformed prior_groups.
     */
    CTRexGVSSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                     const Eigen::Map<Eigen::VectorXcd>& y,
                     double tFDR = 0.1,
                     CTRexGVSControlParameter gvs_ctrl = CTRexGVSControlParameter(),
                     std::int64_t seed = -1,
                     bool verbose = true);

    /** @brief GVS diagnostics (valid after select()). */
    const GVSInfo& getGVSInfo() const noexcept { return gvs_info_; }

    /** @brief Health record of the lambda_2 CV tuner run (valid after
     *  select(); `ran == false` when lambda_2 was user-supplied). The
     *  structural fields are filled by the IenetCCD_* oracles only. */
    const ctrex::ctrex_ml_methods::model_selection::Lambda2CVDiagnostics&
    getLambda2CVDiagnostics() const noexcept { return lambda2_cv_diag_; }

protected:
    /** @brief Grouping (Route 1 prior labels or Route 2 HAC), per-cluster
     *  Cholesky factors, and lambda_2 CV. */
    void onSelectBegin() override;

    /** @brief Cluster-MVN dummies (center-only, realized norms kept) +
     *  per-L-iteration solver spec (penalty lives in the solver). */
    void buildDesign(Eigen::Index num_dummies, int lloop_iteration) override;

    /** @brief Per-cluster variable indices (cluster order). Index c of the
     *  Cholesky factor of cluster z and column c of its colored dummy draw
     *  belong to the variable clusters_[z][c]. */
    std::vector<std::vector<Eigen::Index>> clusters_;

    /** @brief Per-cluster complex Cholesky factors L (sigma = L L^H). */
    std::vector<ctrex::ctrex_utils::types::MatrixXcd> cluster_chol_;

private:
    /**
     * @brief Checks the GVS control against the design at construction.
     *
     * @throws std::invalid_argument, with the selector's name, the bound and
     * the value, for a corr_max outside (0, 1) or NaN, a lambda_2 that is not
     * finite, a cross-validation size of the rule that will run out of range,
     * a clustering of fewer than two columns, and malformed prior_groups.
     */
    void validateControl() const;

    /** @brief Returns the lambda_2 rule of the control, AUTO resolved by
     *  track (cEN -> EnetCCD_1SE, cIEN -> IenetCCD_1SE). */
    LambdaSelectionMethod resolvedLambdaMethod() const;

    /** @brief Draw one n x p cluster-MVN dummy replicate block from an
     *  already-seeded engine (blocks of one experiment share one stream);
     *  column j is drawn for the cluster of variable j. */
    ctrex::ctrex_utils::types::MatrixXcd drawClusterDummyBlock(
        std::mt19937& rng) const;

    CTRexGVSControlParameter gvs_ctrl_;
    GVSInfo gvs_info_{};

    /** @brief lambda_2 tuner health record (see getLambda2CVDiagnostics). */
    ctrex::ctrex_ml_methods::model_selection::Lambda2CVDiagnostics
        lambda2_cv_diag_{};

    /** @brief Resolved CV fold-permutation seed (explicit cv_seed, else
     *  derived from the selector seed, else hardware entropy). */
    unsigned int resolved_cv_seed_{};

    /** @brief Retained RAW (n-row) dummy draws for HCONCAT expansion. */
    std::vector<ctrex::ctrex_utils::types::MatrixXcd> retained_raw_dummies_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_gvs */

#endif /* CTREX_SELECTOR_METHODS_CTREX_GVS_CTREX_GVS_HPP */
