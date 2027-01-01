// ===================================================================================
// ctrex_da.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_DA_CTREX_DA_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_DA_CTREX_DA_HPP
// ===================================================================================
/**
 * @file ctrex_da.hpp
 *
 * @brief Dependency-Aware Complex T-Rex selector (CT-Rex+DA).
 *
 * @details Complex-valued port of the real-valued TRexSelector TRexDASelector
 * (Machkour et al., "The Terminating-Random Experiments Selector: Fast
 * High-Dimensional Variable Selection with False Discovery Rate Control",
 * dependency-aware extension).
 *
 * DA deflates each variable's relative selection frequency Phi by a penalty
 * derived from how indistinguishable its occurrence profile is from that of its
 * correlated neighbors:
 *   delta_j = 2 - min_{k in group(j)} |Phi_j - Phi_k|   (empty group -> 2),
 *   Phi_j  <- Phi_j / delta_j.
 * Every method takes delta_j from the occurrences of the last step and divides
 * every step of the history by it, which keeps the deflated history monotone.
 * The quotient is formed from the votes m_j = K Phi_j as the one division
 * m_j / (2 K - min |m_j - m_k|), so a share that equals a voting level is the
 * identical double and the strict Phi > v excludes it.
 *
 * The deflation, Phi_prime, FDP and selection math are ENTIRELY REAL (Phi are
 * occurrence frequencies). Complex arithmetic enters ONLY in the neighbor /
 * correlation estimation (Hermitian inner products + magnitude).
 *
 * Neighbor-definition methods:
 * - AR1: deflates on the base 2-D (T_stop, V) calibration grid. Its group is a
 *   window of the column order. A supplied corr_coef sizes it, and by default
 *   the mean coherence of neighboring columns, which does not depend on the
 *   phases of the columns. Two active variables inside one window can remove
 *   each other, because equal votes halve the shares of both.
 * - BT, NN, PRIOR_GROUPS ("BT-style"): add a 3rd calibration axis rho; Phi,
 *   Phi_prime and FDP become per-rho arrays. The selection takes the largest
 *   count among the feasible cells (T, v, rho) (estimated FDP <= tFDR); a tie
 *   goes to the highest v, then the highest rho, then the latest T.
 *
 * FDR limitation (BT, NN, PRIOR_GROUPS): at a very high correlation within the
 * groups (about 0.9 and above) and without independent ("white") predictors the
 * selector can exceed the target FDR; signal and shadows become exchangeable. A
 * greedy solver (CTOMP) lowers the excess slightly and does not remove it. This
 * evidence is real-valued (reference library). On a chain of columns with the
 * correlation rho^|i - j|, for which AR1 is made, BT and NN can exceed a small
 * target as well, in complex data at rho = 0.8 and a target of 0.1. NN can also
 * exceed a small target on groups of columns at a correlation of about 0.8 with
 * one active variable per group and weak signals, with CT-LARS as well as with
 * CT-OMP: mean FDP 0.18 and 0.21 at a target of 0.1 in complex data, n = 60,
 * p = 150, 100 data sets each.
 *
 * Near copies: for two columns with a coherence near 1, X and y hardly tell which
 * one is active, and so a selector hardly can. BT, NN and PRIOR_GROUPS warn when
 * two columns have a coherence of at least 0.99, PRIOR_GROUPS inside its groups
 * alone, and AR1 does not look. Exact copies share the votes, because CT-LARS and
 * CT-OMP draw one of them in every experiment, and usually none is selected. Mean
 * FDP of BT with CT-LARS at the coherences 0.95 / 0.99 / 0.999, 5 pairs with one
 * active variable each, coefficient 1, noise variance 2, target 0.2, 200 data sets:
 * 0.02 / 0.17 / 0.39 with n = 150, p = 500 and 0.02 / 0.06 / 0.33 with n = 300,
 * p = 100.
 *
 * Tie band of CTOMP: a greedy solver picks the same member of a correlated group
 * in most experiments, which takes away the spread of the votes that the penalty
 * reads. A CTRexDAControl therefore sets solver_params.exch_tie_alpha = 0.25, and
 * 0 switches the band off. Proper complex data, BT, groups of 5 columns at the
 * coherence 0.9, one active variable in each of 5 groups, target 0.1, 200 data
 * sets, mean FDP / TPP: with n = 100, p = 300 it is 0.190 / 0.722 without the band
 * and 0.063 / 0.525 with it, with n = 300, p = 100 the target holds either way.
 *
 * That is the evidence on the band for BT. For NN the band is not enough: the mean
 * FDP of 0.21 with CT-OMP that stands above was measured with the band of 0.25.
 * PRIOR_GROUPS and AR1, other widths, and real-valued or improper X with BT were not
 * measured.
 *
 * Integration: extends CTRexSelector purely through hooks (no select()
 * override). on_select_begin builds the dependency structure; evaluate_experiment
 * deflates and (BT-style) stashes per-rho arrays; init_T_accumulators /
 * append_T_row mirror the base T-loop accumulators per rho;
 * finalize_selection_result runs the 3-D selection for BT-style methods.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>

// ml_methods includes
#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>

// utils includes
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_da
namespace ctrex::ctrex_selector_methods::ad::ctrex_da {

// ===================================================================================

/** @brief Sentinel: estimate the correlation coefficient from the data. */
inline constexpr double AUTO_ESTIMATE_CORRELATION = -2.0;

/** @brief Value of rho_thresh when no cell of the correlation grid was selected. */
inline constexpr double NO_RHO_THRESH = -2.0;


/**
 * @brief Returns whether a supplied value can serve as a correlation
 * coefficient: true for a value in [-1, 1], false for NaN and every other value.
 */
bool is_corr_coef(double corr_coef) noexcept;


/**
 * @brief Half-width of the AR1 window of the dependency-aware deflation.
 *
 * @details Under AR(1), lag k has the correlation |corr_coef|^k; the window keeps
 * the lags that reach rho_thresh: ceil(log(rho_thresh) / log(|corr_coef|)). A zero
 * coefficient gives 1, a zero threshold or a magnitude of 1 or more gives p.
 *
 * @return The half-width, in [1, p] for p >= 1.
 * @throws std::invalid_argument if rho_thresh is NaN or outside [0, 1), or corr_coef is NaN.
 */
std::size_t ar1_half_width(double corr_coef, double rho_thresh, std::size_t p);


/**
 * @brief Neighbor-definition method for the dependency-aware deflation.
 */
enum class DAMethod {
    AR1,           ///< Window of the column order. Made for a correlation that decays along the columns.
    BT,            ///< Cuts of a binary merge tree over a rho grid. Made for disjoint groups.
    NN,            ///< Sweep of a correlation threshold per variable. Made for overlapping groups.
    PRIOR_GROUPS   ///< Constrained sub-clustering within supplied groups. Made for groups that are known.
};


/**
 * @brief Control parameters of the dependency-aware Complex T-Rex selector:
 * the fields of CTRexControl (K, strategies, seed, verbose, ...) and the
 * dependency-aware ones.
 */
struct CTRexDAControl : ctrex_core::CTRexControl {
    /** @brief A fresh control sets the exchangeable tie band of CTOMP to 0.25, where the base control has it off
     *  (DA_EXCH_TIE_ALPHA in the reference). solver_params.exch_tie_alpha = 0 switches it off, and the other
     *  solvers do not read it. */
    CTRexDAControl() { solver_params.exch_tie_alpha = 0.25; }

    /** @brief Neighbor-definition method. PRIOR_GROUPS replaces it if prior_groups is set, and a number that is
     *  no method is refused then as well. BT needs at least 2 columns. BT and PRIOR_GROUPS warn when all merges
     *  of their clustering have one height, as single linkage has on a uniform grid: the selection can then be
     *  empty. */
    DAMethod da_method = DAMethod::BT;

    /** @brief AR1: correlation coefficient of neighboring columns in [-1, 1], of which the magnitude counts.
     *  AUTO_ESTIMATE_CORRELATION requests the estimate, the mean modulus of the coherence of neighboring columns.
     *  Any other value outside [-1, 1] or NaN is replaced by the estimate with a warning. The estimate reads the
     *  working columns, so without CTRexControl::center the means of the columns count as correlation. */
    double corr_coef = AUTO_ESTIMATE_CORRELATION;

    /** @brief Correlation threshold that sets the window of AR1 (see
     *  ar1_half_width()), in [0, 1). The other methods do not read it and
     *  refuse a value outside [0, 1]. */
    double rho_thresh_da = 0.02;

    /** @brief BT/PRIOR_GROUPS clustering linkage (default single).
     *  Supported: SINGLE, COMPLETE, AVERAGE, WPGMA — WARD_D2 is rejected because its
     *  merge heights are not correlation distances in [0, 1], which the
     *  rho = 1 - height grid mapping requires. Distances within 2^-32 of each
     *  other are tied, in the tree, at its cuts and at the thresholds of NN. */
    ctrex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod hc_linkage =
        ctrex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::SINGLE;

    /** @brief Number of rho-grid points, in [2, p] for BT and PRIOR_GROUPS and in [1, p] for NN;
     *  0 -> min(20, p). AR1 ignores it. One point is refused for BT and PRIOR_GROUPS: it is rho = 1, where a
     *  variable without a proportional column has no neighbor, its votes are halved, and it is never selected.
     *  For NN the one point is rho = 0, where all variables are neighbors. */
    std::size_t hc_grid_length = 0;

    /** @brief Prior group labels: L levels x p non-negative labels; non-empty
     *  forces PRIOR_GROUPS and 3-D calibration.
     *
     *  The groups are hard merge CONSTRAINTS on the dependency structure, not
     *  deflation neighborhoods: the finest common refinement of all levels
     *  partitions the variables, HAC (hc_linkage, correlation distance) runs
     *  within each constraint group, and the rho grid is subsampled from the
     *  pooled within-group dendrogram heights (terminated by the conservative
     *  rho = 1 anchor, where only proportional columns stay together).
     *  Without a group of two columns the anchor is the whole grid: select()
     *  warns and selects nothing. */
    std::vector<std::vector<Eigen::Index>> prior_groups;
};


/** @brief Result of the dependency-aware Complex T-Rex selection: the fields of CTRexResult and the
 *  dependency-aware ones. For BT, NN and PRIOR_GROUPS, FDP_hat_mat, Phi_mat and Phi_prime belong to the 75% point
 *  of the grid, and R_mat to rho_thresh (to the 75% point when no cell meets the target). mean_FDP_hat and
 *  sd_FDP_hat belong to the deflated estimate of the selected cell. Every set of K - 1 experiments gets a
 *  deflation of its own. */
struct CTRexDAResult : ctrex_core::CTRexResult {
    /** @brief Correlation threshold of the selected cell of the grid (BT, NN
     *  and PRIOR_GROUPS). NO_RHO_THRESH (-2) for AR1, when no cell
     *  meets the target, and before a run. */
    double rho_thresh = NO_RHO_THRESH;

    /** @brief Grid of correlation thresholds of BT, NN and PRIOR_GROUPS,
     *  ascending. Empty for AR1 and before a run. */
    ctrex::utils::types::VectorXd rho_grid;

    /** @brief Dependency-aware method of the run. PRIOR_GROUPS when prior
     *  groups were supplied. */
    DAMethod da_method_used = DAMethod::BT;

    /** @brief Correlation coefficient of AR1: as supplied, or the estimate, a
     *  magnitude. 0 for the other methods and before a run. */
    double corr_coef_used{};

    /** @brief Per-rho estimated FDP arrays (each T_rows x V_len); BT-style only. */
    std::vector<ctrex::utils::types::MatrixXd> FDP_hat_array_bt;

    /** @brief Per-rho relative-occurrence arrays (each T_rows x p); BT-style only. */
    std::vector<ctrex::utils::types::MatrixXd> Phi_array_bt;

    /** @brief Per-rho selection-count arrays (each T_rows x V_len); BT-style only. */
    std::vector<ctrex::utils::types::MatrixXd> R_array_bt;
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
     * only under CTRexControl::center (see CTRexSelector).
     * @param tFDR Target FDR level in [0, 1], without a default; NaN is refused.
     * @param da_control The control: the fields of CTRexControl (the `seed`,
     * the output `verbose`, ...) and the dependency-aware settings. The
     * selector keeps a copy.
     */
    CTRexDASelector(Eigen::Map<Eigen::MatrixXcd>& X,
                    const Eigen::Map<Eigen::VectorXcd>& y,
                    double tFDR,
                    CTRexDAControl da_control = CTRexDAControl());

    /** @brief Refuses braces in the place of the target FDR level when the program compiles (see
     *  CTRexSelector). */
    CTRexDASelector(Eigen::Map<Eigen::MatrixXcd>& X,
                    const Eigen::Map<Eigen::VectorXcd>& y,
                    std::initializer_list<double> tFDR,
                    CTRexDAControl da_control = CTRexDAControl()) = delete;

    /** @brief Returns the result of the run, as select() returned it and
     *  widened by the dependency-aware fields. Before select() it holds the defaults. */
    const CTRexDAResult& get_result() const noexcept { return da_result_; }

    // The getters below read one field of get_result() each

    /** @brief Returns the dependency-aware method of the run. */
    DAMethod get_da_method_used() const noexcept { return da_result_.da_method_used; }

    /** @brief Returns the correlation coefficient of AR1 (0 for the other methods). */
    double get_corr_coef_used() const noexcept { return da_result_.corr_coef_used; }

    /** @brief Returns the grid of correlation thresholds (empty for AR1). */
    const ctrex::utils::types::VectorXd& get_rho_grid() const noexcept { return da_result_.rho_grid; }

    /** @brief Returns the correlation threshold of the selected cell, or NO_RHO_THRESH without one. */
    double get_rho_thresh() const noexcept { return da_result_.rho_thresh; }

    /** @brief Returns the FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per threshold. */
    const std::vector<ctrex::utils::types::MatrixXd>& get_FDP_hat_array_bt() const noexcept {
        return da_result_.FDP_hat_array_bt;
    }

    /** @brief Returns the deflated relative occurrences of BT, NN and PRIOR_GROUPS, one matrix per threshold. */
    const std::vector<ctrex::utils::types::MatrixXd>& get_Phi_array_bt() const noexcept {
        return da_result_.Phi_array_bt;
    }

    /** @brief Returns the numbers of selected variables of BT, NN and PRIOR_GROUPS, one matrix per threshold. */
    const std::vector<ctrex::utils::types::MatrixXd>& get_R_array_bt() const noexcept {
        return da_result_.R_array_bt;
    }

protected:
    // ==========================================================================
    // Base-class hooks
    // ==========================================================================

    /** @brief Build the dependency structure once (clustering / correlation). */
    void on_select_begin() override;

    /** @brief Deflate the occurrences; BT-style: build & stash per-rho arrays. */
    ctrex_core::StepEvaluation evaluate_experiment(
        const ctrex::ctrex_selector_methods::ad::utils::experiment_runner::ExperimentResults& rand_exp,
        Eigen::Index T_stop,
        Eigen::Index num_dummies,
        const ctrex::utils::types::VectorXd& V) override;

    /** @brief Seed the per-rho BT accumulators with the final L-loop evaluation. */
    void init_T_accumulators(const ctrex_core::StepEvaluation& eval) override;

    /** @brief Append the current T-iteration to the per-rho BT accumulators. */
    void append_T_row(const ctrex_core::StepEvaluation& eval) override;

    /** @brief Runs the jackknife of the deflated estimate for AR1. The other methods select their cell in
     *  finalize_selection_result(), which runs it there. */
    void run_FDP_hat_jackknife(ctrex_core::CTRexResult& result, Eigen::Index v_index) override;

    /** @brief 3-D BT selection (overwrites the base 2-D) + result widening. */
    void finalize_selection_result(ctrex_core::CTRexResult& result) override;

    // ==========================================================================
    // Correlation estimator (protected for probe-based testing)
    // ==========================================================================

    /**
     * @brief Returns the mean of |r_{j,j+1}| over the neighboring columns of the
     * working design, r their coherence, and 0 for one column.
     *
     * @details A phase or a scale of a column, and with it the scaling mode,
     * changes it by rounding only. Without CTRexControl::center the means of the
     * columns count as correlation. For uncorrelated columns it is of the order
     * 1 / sqrt(n) and not 0.
     */
    double estimate_ar1_corr() const;

    // ==========================================================================
    // Setup (protected for probe-based testing)
    // ==========================================================================

    /** @brief Dispatch to the per-method dependency-structure builder. */
    void setup_da();

    /** @brief AR1: the coefficient, supplied or estimated, and the half-width of the window. */
    void setup_da_ar1();

    /** @brief BT: the clustering of all columns, the rho grid of its merges and the neighbors per rho. */
    void setup_da_bt();

    /** @brief NN: an even rho grid and, per rho, the columns whose coherence with a column reaches it. */
    void setup_da_nn();

    /** @brief PRIOR_GROUPS: the clustering inside each supplied group, the rho grid of all merges and the
     *  neighbors per rho. */
    void setup_da_prior_groups();

    // ==========================================================================
    // Deflation (protected for probe-based testing)
    // ==========================================================================

    /** @brief Deflate phi_T_mat and Phi in place for AR1. One penalty per variable from the last step, delta_j =
     *  2 - min |Phi_j - Phi_k| over the window of j, divides row j of every step and Phi_j. Both hold shares
     *  m / experiments, and the quotients are formed from the vote counts m. The number of experiments is K in a
     *  run and K - 1 in its jackknife. Read with another number, the counts are wrong. */
    void da_correct_2d(ctrex::utils::types::MatrixXd& phi_T_mat,
                     ctrex::utils::types::VectorXd& Phi,
                     double experiments) const;

    /** @brief Returns the deflated history (p x T) of one level of the correlation grid, from the vote counts of
     *  a number of experiments (see da_correct_2d()). The group of j is its neighbors at that level. */
    ctrex::utils::types::MatrixXd deflate_rho_level(const ctrex::utils::types::MatrixXd& vote_history,
                                                     double experiments, std::size_t level) const;

    // ==========================================================================
    // BT-style 3-D selection (protected for probe-based testing)
    // ==========================================================================

    /** @brief Outcome of the BT-style 3-D selection. */
    struct BTSelection {
        ctrex::utils::types::VectorXi selected_var;
        double v_thresh{};
        Eigen::Index v_index{-1};
        double rho_thresh = NO_RHO_THRESH;
        std::vector<ctrex::utils::types::MatrixXd> R_array;
        Eigen::Index R_mat_index{-1};
        std::size_t T_star{};
    };

    /** @brief Returns the BT-style selection over the per-rho accumulators:
     *  the largest count among the feasible cells (T, v, rho), with T_star as
     *  the 1-based T of the winning cell and v_index and R_mat_index as the
     *  indices of its levels. Without a feasible cell it is empty, v_thresh is
     *  1, T_star is 0, rho_thresh is NO_RHO_THRESH and both indices are -1. */
    BTSelection select_variables_bt(const ctrex::utils::types::VectorXd& V,
                                  Eigen::Index T_stop) const;

private:
    /** @brief Resolves the control (prior groups set the method, a grid length of 0 becomes min(20, p)) and
     *  checks it against p. It is the hook of the base constructor and runs before X is touched. */
    static void resolve_and_validate_da_control(CTRexDAControl& control, Eigen::Index p_index);

    /**
     * @brief Returns whether AR1 estimates the coefficient: true for the
     * sentinel, and, with one warning, for a value that is not a correlation
     * coefficient; false for a supplied value in [-1, 1].
     */
    bool estimates_corr() const;

    // ==========================================================================
    // State (structure fields protected for probe-based testing)
    // ==========================================================================

protected:
    CTRexDAControl da_control_;

    /** @brief True for BT / NN / PRIOR_GROUPS (3-D calibration). */
    bool use_bt_style_ = false;

    /** @brief Neighbor indices per variable per rho level (BT-style). */
    std::vector<std::vector<std::vector<Eigen::Index>>> gr_j_list_;

    /** @brief The rho calibration grid (ascending). */
    std::vector<double> rho_grid_;

    /** @brief Number of rho grid points. */
    std::size_t rho_grid_len_ = 0;

    /** @brief 0-based 75%-operating-point index into the rho grid. */
    std::size_t opt_point_bt_ = 0;

    /** @brief Estimated/given correlation coefficient (AR1). */
    double corr_coef_used_ = 0.0;

    /** @brief AR1 window half-width. */
    std::size_t kap_ = 0;

    // --- Per-rho T-loop accumulators (BT-style) -----------------------------
    /** @brief Per rho: occurrences per T iteration (T_rows x p). */
    std::vector<ctrex::utils::types::MatrixXd> phi_acc_bt_;

    /** @brief Per rho: estimated FDP per T iteration (T_rows x V_len). */
    std::vector<ctrex::utils::types::MatrixXd> fdp_acc_bt_;

private:
    CTRexDAResult da_result_{};

    // --- BT stash from the most recent evaluate_experiment() -----------------
    /** @brief Deflated occurrences per rho (p x rho_len). */
    ctrex::utils::types::MatrixXd Phi_bt_last_;

    /** @brief Estimated FDP per rho (V_len x rho_len). */
    ctrex::utils::types::MatrixXd FDP_hat_bt_last_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_da */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_DA_CTREX_DA_HPP */
