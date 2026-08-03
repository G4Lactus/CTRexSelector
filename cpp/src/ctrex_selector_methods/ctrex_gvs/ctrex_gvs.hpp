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
 * @details Port of the CTrex R reference "ctrex+GVS" method:
 *
 * 1. Hierarchical clustering of the (standardized) predictors on the
 *    coherence distance 1 - |rho| (uncentered Hermitian moment, R-faithful),
 *    fixed-height cut at 1 - corr_max (the R reference's optional dynamic
 *    tree cut is intentionally not supported).
 * 2. Cluster-aware dummies: per replicate block, per cluster, complex MVN
 *    draws whose covariance equals the within-cluster Hermitian moment
 *    matrix (complex Cholesky factor times CN(0, I)); dummy columns are laid
 *    out cluster-contiguously (R update_cmplx_gvs_dummies layout).
 * 3. Elastic-net style row augmentation feeding the SAME CT-LARS solver
 *    (no dedicated elastic-net solver, exactly like the R reference):
 *    - cEN:  X_aug = (1/sqrt(1+lambda_2)) * [X_dummy; sqrt(lambda_2) I],
 *            y_aug = [y; 0_(p_dummy)]      (Zou-Hastie augmented lasso).
 *    - cIEN: informed rows sqrt(lambda_2) * diag(1/sqrt(cluster_sizes)) *
 *            [cluster indicators, replicated over the dummy blocks],
 *            y_aug = [y; 0_(max_clusters)].
 *    The augmented system is re-standardized (scale_x) and y re-centered.
 * 4. lambda_2 from complex ridge CV (lambda_1se) unless given explicitly.
 *
 * @note Deviations from R (documented): lambda_2 is computed ONCE at
 * select() start with seed-deterministic folds (R re-runs the CV with fresh
 * random folds at every L iteration — a fold-noise artifact); the dynamic
 * tree cut is not ported (fixed-height cut only).
 *
 * @note R quirk replicated on purpose: the cIEN indicator columns for the
 * dummy blocks are the verbatim per-variable indicators (dummy column j gets
 * the cluster membership of ORIGINAL variable j), although the drawn dummy
 * columns are laid out cluster-contiguously.
 */
// ===================================================================================

// std includes
#include <random>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>

// ml_methods includes
#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_gvs
namespace ctrex::ctrex_selector_methods::ctrex_gvs {

// ===================================================================================

/**
 * @brief GVS penalty flavor.
 */
enum class GVSType {
    cEN,   // Complex Elastic Net (identity row augmentation)
    cIEN   // Complex Informed Elastic Net (cluster-indicator row augmentation)
};


/**
 * @brief Oracle for the auto-selected L2 penalty lambda_2.
 */
enum class LambdaSelectionMethod {
    RidgeCV_1SE,  // Complex ridge CV lambda_1se (R CTrex default; used directly).
    EnetCCD_1SE,  // Complex glmnet-CCD ridge CV lambda.1se, LARS-scaled by p/2.
    EnetCCD_min   // Complex glmnet-CCD ridge CV lambda.min, LARS-scaled by p/2.
};


/**
 * @brief Control parameters of the GVS Complex T-Rex selector.
 */
struct CTRexGVSControlParameter {
    /** @brief Base CTRex control (K, strategies, dummy distribution, ...). */
    ctrex_core::CTRexControlParameter ctrex_ctrl{};

    /** @brief Penalty flavor (default cEN, matching the R default). */
    GVSType gvs_type = GVSType::cEN;

    /** @brief Clustering linkage (R default "single"). */
    ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod hc_linkage =
        ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod::Single;

    /** @brief Correlation threshold: the tree is cut at height 1 - corr_max
     *  (R hc_tree_cut_height, default 0.5). */
    double corr_max = 0.5;

    /** @brief L2 penalty; negative = auto via the configured lambda oracle.
     *  A fixed value (>= 0) is interpreted in the WORKING column scale
     *  (ctrex_ctrl.scaling_mode): under ZSCORE the columns have squared norm
     *  (n - 1) instead of 1, so a value calibrated for unit-L2 columns must
     *  be multiplied by (n - 1) by the caller if the same effective
     *  shrinkage is desired. Auto-computed values are converted to the
     *  working scale internally (GVS selection is scaling-mode invariant). */
    double lambda_2 = -1.0;

    /** @brief Oracle used when lambda_2 < 0 (default: complex ridge CV). */
    LambdaSelectionMethod lambda_method = LambdaSelectionMethod::RidgeCV_1SE;

    /** @brief Ridge CV grid ratio (R call site: 1e-3). */
    double cv_epsilon = 1e-3;

    /** @brief Ridge CV grid density (R call site: 100). */
    int cv_L = 100;

    /** @brief Ridge CV folds (R call site: 10). */
    int cv_nfolds = 10;

    /** @brief Seed for the CV fold permutation; negative = derive from the
     *  selector seed (deterministic when the selector seed is >= 0, hardware
     *  entropy otherwise). Lives in its own derivation domain, separate from
     *  the 64-bit dummy block seeds. */
    long cv_seed = -1;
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
     * @param y Complex response vector (n); copied and centered internally.
     * @param tFDR Target FDR level in (0, 1].
     * @param gvs_ctrl GVS control parameters.
     * @param seed Seed for dummy generation and CV folds (< 0: random).
     * @param verbose Verbose progress output.
     */
    CTRexGVSSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                     const Eigen::Map<Eigen::VectorXcd>& y,
                     double tFDR = 0.1,
                     CTRexGVSControlParameter gvs_ctrl = CTRexGVSControlParameter(),
                     long seed = -1,
                     bool verbose = true);

    /** @brief GVS diagnostics (valid after select()). */
    const GVSInfo& getGVSInfo() const noexcept { return gvs_info_; }

protected:
    /** @brief Clustering, per-cluster Cholesky factors, and lambda_2 CV. */
    void onSelectBegin() override;

    /** @brief Cluster-MVN dummies + cEN/cIEN row augmentation. */
    void buildDesign(Eigen::Index num_dummies, int lloop_iteration) override;

private:
    /** @brief Draw one n x p cluster-MVN dummy replicate block from an
     *  already-seeded engine (blocks of one experiment share one stream). */
    ctrex::ctrex_utils::types::MatrixXcd drawClusterDummyBlock(
        std::mt19937& rng) const;

    /** @brief Assemble + standardize the augmented shared X block and response. */
    void buildAugmentedBase(Eigen::Index num_dummies);

    CTRexGVSControlParameter gvs_ctrl_;
    GVSInfo gvs_info_{};

    /** @brief Resolved CV fold-permutation seed (explicit cv_seed, else
     *  derived from the selector seed, else hardware entropy). */
    unsigned int resolved_cv_seed_{};

    /** @brief Per-cluster variable indices (cluster order). */
    std::vector<std::vector<Eigen::Index>> clusters_;

    /** @brief Per-cluster complex Cholesky factors L (sigma = L L^H). */
    std::vector<ctrex::ctrex_utils::types::MatrixXcd> cluster_chol_;

    /** @brief Augmented + standardized shared X block of the current L iteration. */
    ctrex::ctrex_utils::types::MatrixXcd X_aug_;

    /** @brief Augmented + centered response of the current L iteration. */
    ctrex::ctrex_utils::types::VectorXcd y_aug_;

    /** @brief Retained RAW (n-row) dummy draws for HCONCAT expansion. */
    std::vector<ctrex::ctrex_utils::types::MatrixXcd> retained_raw_dummies_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_gvs */

#endif /* CTREX_SELECTOR_METHODS_CTREX_GVS_CTREX_GVS_HPP */
