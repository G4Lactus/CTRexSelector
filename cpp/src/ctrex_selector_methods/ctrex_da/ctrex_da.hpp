// ===================================================================================
// ctrex_da.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_DA_CTREX_DA_HPP
#define CTREX_SELECTOR_METHODS_CTREX_DA_CTREX_DA_HPP
// ===================================================================================
/**
 * @file ctrex_da.hpp
 *
 * @brief Dependency-Aware Complex T-Rex selector (CT-Rex+DA).
 *
 * @details Complex-valued port of the real-valued TRexSelector TRexDASelector
 * (Machkour et al., "The Terminating-Random Experiments Selector: Fast
 * High-Dimensional Variable Selection with False Discovery Rate Control",
 * dependency-aware extension). There is NO complex R reference — the algorithm
 * is ported from the real-valued C++/R reference and complexified.
 *
 * DA deflates each variable's relative selection frequency Phi by a penalty
 * derived from how indistinguishable its occurrence profile is from that of its
 * correlated neighbors:
 *   delta_j = 2 - min_{k in group(j)} |Phi_j - Phi_k|   (empty group -> 2),
 *   Phi_j  <- Phi_j / delta_j.
 * Every method takes delta_j from the occurrences of the last step and divides
 * every step of the history by it, which keeps the deflated history monotone.
 *
 * The deflation, Phi_prime, FDP and selection math are ENTIRELY REAL (Phi are
 * occurrence frequencies). Complex arithmetic enters ONLY in the neighbor /
 * correlation estimation (Hermitian inner products + magnitude).
 *
 * Neighbor-definition methods:
 * - AR1, EQUI: deflate on the base 2-D (T_stop, V) calibration grid.
 * - BT, NN, PRIOR_GROUPS ("BT-style"): add a 3rd calibration axis rho; Phi,
 *   Phi_prime and FDP become per-rho arrays. The selection takes the largest
 *   count among the feasible cells (T, v, rho) (estimated FDP <= tFDR); a tie
 *   goes to the highest v, then the highest rho, then the latest T.
 *
 * FDR limitation (BT, NN, PRIOR_GROUPS): at a very high correlation within the
 * groups (about 0.9 and above) and without independent ("white") predictors the
 * selector can exceed the target FDR; signal and shadows become exchangeable. A
 * greedy solver (CTOMP) lowers the excess slightly and does not remove it. The
 * evidence is real-valued (reference library); complex designs are untested.
 *
 * Integration: extends CTRexSelector purely through hooks (no select()
 * override). onSelectBegin builds the dependency structure; evaluateExperiment
 * deflates and (BT-style) stashes per-rho arrays; initAccumulators /
 * appendAccumulators mirror the base T-loop accumulators per rho;
 * finalizeSelectionResult runs the 3-D selection for BT-style methods.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <cstdint>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>

// ml_methods includes
#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>

// utils includes
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_da
namespace ctrex::ctrex_selector_methods::ctrex_da {

// ===================================================================================

/** @brief Sentinel: estimate the correlation coefficient from the data. */
inline constexpr double kAutoEstimateCorrelation = -2.0;


/**
 * @brief Returns whether a supplied value can serve as a correlation
 * coefficient: true for a value in [-1, 1], false for NaN and every other value.
 */
bool isCorrelationCoefficient(double cor_coef) noexcept;


/**
 * @brief Half-width of the AR1 window of the dependency-aware deflation.
 *
 * @details Under AR(1), lag k has the correlation |cor_coef|^k; the window keeps
 * the lags that reach rho_thr: ceil(log(rho_thr) / log(|cor_coef|)). A zero
 * coefficient gives 1, a zero threshold or a magnitude of 1 or more gives p.
 *
 * @return The half-width, in [1, p] for p >= 1.
 * @throws std::invalid_argument if rho_thr is NaN or outside [0, 1), or cor_coef is NaN.
 */
std::size_t ar1HalfWidth(double cor_coef, double rho_thr, std::size_t p);


/**
 * @brief Neighbor-definition method for the dependency-aware deflation.
 */
enum class DAMethod {
    AR1,           // Windowed deflation over ordered predictors (AR(1) model).
    EQUI,          // Global equicorrelation (all-vs-all).
    BT,            // Binary-tree dendrogram cut over a rho grid.
    NN,            // Nearest-neighbor correlation threshold sweep.
    PRIOR_GROUPS   // Constrained sub-clustering within user-supplied groups.
};


/**
 * @brief Control parameters of the dependency-aware Complex T-Rex selector.
 */
struct CTRexDAControlParameter {
    /** @brief Base CTRex control (K, strategies, dummy distribution, ...). */
    ctrex_core::CTRexControlParameter ctrex_ctrl{};

    /** @brief Neighbor-definition method (ignored if prior_groups is set); BT
     *  needs at least 2 columns. */
    DAMethod method = DAMethod::BT;

    /** @brief AR1/EQUI correlation coefficient in [-1, 1] (AR1 uses its
     *  magnitude). kAutoEstimateCorrelation requests the estimate; any other
     *  value outside [-1, 1] or NaN is replaced by the estimate with a warning. */
    double cor_coef = kAutoEstimateCorrelation;

    /** @brief Correlation threshold in [0, 1]: EQUI deflates only when
     *  |cor_coef| exceeds it; AR1 sets its window with it and needs [0, 1). */
    double rho_thr_DA = 0.02;

    /** @brief BT/PRIOR_GROUPS clustering linkage (default single).
     *  Supported: Single, Complete, Average — WardD2 is rejected because its
     *  merge heights are not correlation distances in [0, 1], which the
     *  rho = 1 - height grid mapping requires. */
    ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod hc_linkage =
        ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod::Single;

    /** @brief Number of rho-grid points for BT/NN/PRIOR_GROUPS, in [1, p];
     *  0 -> min(20, p). AR1 and EQUI ignore it. */
    std::size_t hc_grid_length = 0;

    /** @brief Prior group labels: L levels x p non-negative labels; non-empty
     *  forces PRIOR_GROUPS and 3-D calibration.
     *
     *  The groups are hard merge CONSTRAINTS on the dependency structure, not
     *  deflation neighborhoods: the finest common refinement of all levels
     *  partitions the variables, HAC (hc_linkage, correlation distance) runs
     *  within each constraint group, and the rho grid is subsampled from the
     *  pooled within-group dendrogram heights (terminated by the conservative
     *  rho = 1 singleton anchor). */
    std::vector<std::vector<Eigen::Index>> prior_groups;
};


/**
 * @brief Dependency-aware selection result (widens the base SelectionResult).
 */
struct DASelectionResult : ctrex_core::SelectionResult {
    /** @brief Winning rho threshold (for the 2-D methods AR1/EQUI: the
     *  estimated/given correlation coefficient). */
    double rho_thresh{};

    /** @brief The rho calibration grid (empty for AR1/EQUI). */
    std::vector<double> rho_grid;

    /** @brief The neighbor-definition method used. */
    DAMethod method{};

    /** @brief The correlation coefficient used (AR1/EQUI): as supplied, or the
     *  estimate (AR1: a magnitude). */
    double cor_coef{};

    /** @brief Per-rho estimated FDP arrays (each T_rows x V_len); BT-style only. */
    std::vector<ctrex::ctrex_utils::types::MatrixXd> FDP_hat_array_BT;

    /** @brief Per-rho relative-occurrence arrays (each T_rows x p); BT-style only. */
    std::vector<ctrex::ctrex_utils::types::MatrixXd> Phi_array_BT;

    /** @brief Per-rho selection-count arrays (each T_rows x V_len); BT-style only. */
    std::vector<ctrex::ctrex_utils::types::MatrixXd> R_array_BT;
};


/**
 * @brief Dependency-aware Complex T-Rex selector.
 */
class CTRexDASelector : public ctrex_core::CTRexSelector {
public:
    /**
     * @brief Construct a dependency-aware Complex T-Rex selector.
     *
     * @param X Complex design matrix (n x p); normalized IN PLACE through
     * the Map and restored at the end of select() or on destruction (see
     * CTRexSelector).
     * @param y Complex response vector (n); copied, and the copy is centered
     * only under ctrl.center (see CTRexSelector).
     * @param tFDR Target FDR level in [0, 1] (NaN is refused).
     * @param da_ctrl Dependency-aware control parameters.
     * @param seed Seed for dummy generation (< 0: random).
     * @param verbose Verbose progress output.
     */
    CTRexDASelector(Eigen::Map<Eigen::MatrixXcd>& X,
                    const Eigen::Map<Eigen::VectorXcd>& y,
                    double tFDR = 0.1,
                    CTRexDAControlParameter da_ctrl = CTRexDAControlParameter(),
                    std::int64_t seed = -1,
                    bool verbose = true);

    /** @brief Dependency-aware diagnostics (valid after select()). */
    const DASelectionResult& getDAResult() const noexcept { return da_result_; }

protected:
    // ==========================================================================
    // Base-class hooks
    // ==========================================================================

    /** @brief Build the dependency structure once (clustering / correlation). */
    void onSelectBegin() override;

    /** @brief Deflate the occurrences; BT-style: build & stash per-rho arrays. */
    ctrex_core::StepEvaluation evaluateExperiment(
        const ctrex::ctrex_selector_methods::ctrex_utils::ExperimentResults& rand_exp,
        Eigen::Index T_stop,
        Eigen::Index num_dummies,
        const ctrex::ctrex_utils::types::VectorXd& V) override;

    /** @brief Seed the per-rho BT accumulators with the final L-loop evaluation. */
    void initAccumulators(const ctrex_core::StepEvaluation& eval) override;

    /** @brief Append the current T-iteration to the per-rho BT accumulators. */
    void appendAccumulators(const ctrex_core::StepEvaluation& eval) override;

    /** @brief 3-D BT selection (overwrites the base 2-D) + result widening. */
    void finalizeSelectionResult(ctrex_core::SelectionResult& result) override;

    // ==========================================================================
    // Correlation estimators (protected for probe-based testing)
    // ==========================================================================

    /** @brief Row-wise complex Yule-Walker AR(1) coefficient (magnitude). */
    double estimateAR1Correlation() const;

    /** @brief Mean off-diagonal (real-part) equicorrelation. */
    double estimateEquiCorrelation() const;

    // ==========================================================================
    // Setup (protected for probe-based testing)
    // ==========================================================================

    /** @brief Dispatch to the per-method dependency-structure builder. */
    void setupDA();
    void setupDA_AR1();
    void setupDA_EQUI();
    void setupDA_BT();
    void setupDA_NN();
    void setupDA_PriorGroups();

    /** @brief HAC (correlation distance, configured linkage) on a column
     *  subset of X; merge steps refer to LOCAL indices 0..cols.size()-1. */
    std::vector<ctrex::ctrex_ml_methods::clustering::hierarchical::MergeStep>
    clusterColumns(const std::vector<Eigen::Index>& cols) const;

    // ==========================================================================
    // Deflation (protected for probe-based testing)
    // ==========================================================================

    /**
     * @brief Deflate phi_T_mat and Phi in place for AR1/EQUI.
     *
     * @details One penalty per variable from the last step, delta_j =
     * 2 - min |Phi_j - Phi_k| over the window (AR1) or all other variables
     * (EQUI), divides row j of every step and Phi_j. EQUI with |cor_coef| at
     * or below rho_thr_DA leaves both unchanged.
     */
    void daCorrect2D(ctrex::ctrex_utils::types::MatrixXd& phi_T_mat,
                     ctrex::ctrex_utils::types::VectorXd& Phi) const;

    // ==========================================================================
    // BT-style 3-D selection (protected for probe-based testing)
    // ==========================================================================

    /** @brief Outcome of the BT-style 3-D selection. */
    struct BTSelection {
        ctrex::ctrex_utils::types::VectorXi selected_var;
        double v_thresh{};
        double rho_thresh{};
        std::vector<ctrex::ctrex_utils::types::MatrixXd> R_array;
        Eigen::Index R_mat_index{-1};
    };

    /** @brief Returns the BT-style selection over the per-rho accumulators:
     *  the largest count among the feasible cells (T, v, rho). Without a
     *  feasible cell it is empty, v_thresh is 1 and rho_thresh the 75% point. */
    BTSelection selectVariablesBT(const ctrex::ctrex_utils::types::VectorXd& V,
                                  Eigen::Index T_stop) const;

private:
    void validateDAParameters() const;

    /**
     * @brief Returns whether AR1/EQUI estimate the coefficient: true for the
     * sentinel, and, with one warning, for a value that is not a correlation
     * coefficient; false for a supplied value in [-1, 1].
     */
    bool estimatesCorrelation() const;

    // ==========================================================================
    // State (structure fields protected for probe-based testing)
    // ==========================================================================

protected:
    CTRexDAControlParameter da_ctrl_;

    /** @brief True for BT / NN / PRIOR_GROUPS (3-D calibration). */
    bool use_BT_style_ = false;

    /** @brief Neighbor indices per variable per rho level (BT-style). */
    std::vector<std::vector<std::vector<Eigen::Index>>> gr_j_list_;

    /** @brief The rho calibration grid (ascending). */
    std::vector<double> rho_grid_;

    /** @brief Number of rho grid points. */
    std::size_t rho_grid_len_ = 0;

    /** @brief 0-based 75%-operating-point index into the rho grid. */
    std::size_t opt_point_BT_ = 0;

    /** @brief Estimated/given correlation coefficient (AR1/EQUI). */
    double cor_coef_ = 0.0;

    /** @brief AR1 window half-width. */
    std::size_t kap_ = 0;

    // --- Per-rho T-loop accumulators (BT-style) -----------------------------
    /** @brief Per rho: occurrences per T iteration (T_rows x p). */
    std::vector<ctrex::ctrex_utils::types::MatrixXd> phi_acc_bt_;

    /** @brief Per rho: estimated FDP per T iteration (T_rows x V_len). */
    std::vector<ctrex::ctrex_utils::types::MatrixXd> fdp_acc_bt_;

private:
    DASelectionResult da_result_{};

    // --- BT stash from the most recent evaluateExperiment() -----------------
    /** @brief Deflated occurrences per rho (p x rho_len). */
    ctrex::ctrex_utils::types::MatrixXd Phi_BT_last_;

    /** @brief Estimated FDP per rho (V_len x rho_len). */
    ctrex::ctrex_utils::types::MatrixXd FDP_hat_BT_last_;

    /** @brief Deflated Phi_prime per rho (p x rho_len). */
    ctrex::ctrex_utils::types::MatrixXd Phi_prime_BT_last_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_da */

#endif /* CTREX_SELECTOR_METHODS_CTREX_DA_CTREX_DA_HPP */
