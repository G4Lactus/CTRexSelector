// ===================================================================================
// ctrex.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_CORE_CTREX_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_CORE_CTREX_HPP
// ===================================================================================
/**
 * @file ctrex.hpp
 *
 * @brief The Complex T-Rex selector (CTRex): FDR-controlled variable
 * selection for high-dimensional complex-valued linear regression.
 *
 * @details The selector has the architecture of the real-valued TRexSelector:
 *
 * 1. L-loop: calibrate the number of dummies (num_dummies = L * p) at
 *    T_stop = 1 until the estimated FDP at the optimization voting level
 *    (default 75%) drops to the target.
 * 2. T-loop: increase T_stop, warm-starting the K solvers (CTRexControl::solver_type,
 *    default CT-LARS), until the estimated FDP at the highest voting level
 *    exceeds the target.
 * 3. Selection: maximize the number of selected variables over all feasible
 *    (T, V) cells (estimated FDP <= tFDR).
 *
 * L-loop strategies (subset of the reference):
 * - STANDARD: fresh dummies at each L iteration (default).
 * - HCONCAT:  horizontally expand the dummy matrices, reusing earlier draws.
 * - SKIPL:    skip the calibration; fixed num_dummies = max_dummy_multiplier * p.
 *
 * @note As in the real-valued reference, the selector operates on the
 * caller's X buffer THROUGH AN Eigen::Map: X is scaled (and, under
 * CTRexControl::center, centered) in place at construction and restored to its
 * original values when select() finishes (also by an exception), when a
 * constructor step after the normalization throws, or when the selector is
 * destroyed. A process-wide buffer registry rejects a second live selector on
 * the same buffer, so concurrent workflows fail loudly instead of corrupting
 * data. y is copied, and the copy is centered only under CTRexControl::center
 * (the caller's y is never modified).
 */
// ===================================================================================

// std includes
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>

// utils includes
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_core
namespace ctrex::ctrex_selector_methods::ad::ctrex_core {

// ===================================================================================

// Namespace alias for the data normalizer (scaling modes, parameters)
namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;

// Namespace alias for the solver dispatch layer (solver types, hyperparams)
namespace disp = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch;

// ===================================================================================

/** @brief Sentinel: estimate the correlation coefficient from the data. No correlation coefficient takes the value. */
inline constexpr double AUTO_ESTIMATE_CORRELATION = -2.0;

/**
 * @brief Classify a solver type as greedy (winner-take-all per step).
 *
 * @details With CT-OMP the T-loop can run on to its bound, because the solver
 * goes on to admit noise variables while the estimated FDP stays below the
 * target. The stagnation stop ends it and is on for CT-OMP by default
 * (CTRexControl::tloop_stagnation_stop).
 */
inline constexpr bool is_greedy_solver(disp::CTSolverType st) noexcept {
    switch (st) {
        case disp::CTSolverType::CTLARS:
        case disp::CTSolverType::CTENET:
        case disp::CTSolverType::CTENET_AUG:
        case disp::CTSolverType::CTIENET:
        case disp::CTSolverType::CTIENET_AUG:
            return false;
        default:
            return true;  // CTOMP and any future greedy family member
    }
}

/** @brief Refuses a solver that needs the groups of T-Rex+GVS (CTIENET, CTIENET_AUG), under the name of the
 *  selector that cannot run it. Throws std::invalid_argument, and returns for every other solver. */
void refuse_foreign_solver(disp::CTSolverType solver_type, const char* selector);

// ===================================================================================

/** @brief Strategy for the L-loop (num_dummies calibration).
 *  @details SKIPL with a multiplier of 10 or more, a path solver and no stagnation stop can exceed the target FDR,
 *  and the constructor warns there. CT-LARS, target 0.1, n = 300, p = 100, 10 active variables, 200 data sets: the
 *  mean FDP is 0.115 at a multiplier of 10, 0.044 with tloop_stagnation_stop = true and 0.033 under STANDARD. With
 *  n = 150, p = 300 it is 0.055, 0.048 and 0.036. */
enum class LLoopStrategy {
    SKIPL,     ///< Skip L-loop: fixed dummies = max_dummy_multiplier * p.
    STANDARD,  ///< Fresh dummies at each L-loop iteration.
    HCONCAT    ///< Horizontally expand dummy matrices (reuses earlier draws).
};


/**
 * @brief Control parameters of the Complex T-Rex selector.
 */
struct CTRexControl {
    /** @brief Number of random experiments (default 20, at least 2). */
    std::size_t K = 20;

    /** @brief Maximum dummy multiplier (default 10, at least 1): num_dummies <= max_dummy_multiplier * p. */
    std::size_t max_dummy_multiplier = 10;

    /** @brief Cap T_stop at min(num_dummies, ceil(n / 2)). */
    bool use_max_T_stop = true;

    /** @brief Voting level of the L-loop FDP check, in [0, 1] (default 75%). The
     *  L-loop reads the last grid point <= opt_thresh: 0.75 itself when K is
     *  divisible by 4, 0.7 for K = 10; the first grid point for a threshold
     *  below the grid, the last one for the threshold 1. */
    double opt_thresh = 0.75;

    /** @brief Kind of the dummies. MATCHED (default) gives each dummy the circularity quotient of a column of X
     *  (dn::circularity_quotients()), and in T-Rex+GVS the covariance and the pseudo-covariance of its cluster.
     *  COMPLEX_GAUSSIAN is the proper complex Gaussian dummy of the published selector, in T-Rex+GVS with the
     *  covariance of its cluster alone. It holds the target FDR for proper columns and can exceed it for others,
     *  the far end being a real-valued X with real-valued noise. */
    ctrex::utils::datageneration::dummygen::DummyDistribution dummy_distribution{};

    /** @brief L-loop strategy (default STANDARD). */
    LLoopStrategy lloop_strategy = LLoopStrategy::STANDARD;

    /** @brief Run the K random experiments in parallel (default false: in sequence). It takes effect with
     *  max_outer_threads above 1: at the default of 1 thread the experiments run in sequence as well. Inside
     *  a parallel K-loop every solver runs serially, so no nested team forms. */
    bool parallel_rnd_experiments = false;

    /** @brief Threads of the parallel K-loop (default 1, at least 1), capped at K. Not read while
     *  parallel_rnd_experiments is false. */
    int max_outer_threads = 1;

    /** @brief Thread budget of the solvers (CTSolverOptions::n_threads) and of the column passes of the
     *  selector: normalization, dummy draws, the neighbor scan of T-Rex+DA (default 1, at least 1).
     *  A region stays serial below the parallel work threshold and inside a parallel K-loop. */
    int max_inner_threads = 1;

    /** @brief Center X and y before scaling (complex intercept absorption).
     *  Centering is a MODEL statement: it implicitly fits an unpenalized
     *  complex intercept. Default OFF — the complex sensing models this
     *  library targets (steering / Vandermonde / Fourier dictionaries) have
     *  no intercept, and centering annihilates any constant atom (e.g. the
     *  broadside steering vector): the constructor refuses a column whose
     *  centered norm is at most sqrt(machine epsilon) times its raw norm,
     *  whatever its value or units. Enable only when the model contains a
     *  complex intercept to be absorbed.
     *  A dummy keeps the share min(1, largest relative column mean of X) of its mean
     *  (dn::relative_column_means()): a centered dummy cannot follow a constant offset in y, which a column
     *  with a mean can. Without center the constructor warns about column means that speak for an intercept, and
     *  about a norm of at most 2^-26 times the median norm, as a constant column has that was centered before.
     *  Under center the solvers count the intercept (CTSolverOptions::precentered). CT-LARS and CT-OMP then hold
     *  at most n - 1 active variables, the rank of the centered design. An X and y that the caller centered need
     *  center = true for that count too. */
    bool center = false;

    /** @brief Scaling of the columns of X (in place) and of the dummies, default L2. L2 divides a column by its norm
     *  and ZSCORE by its norm over sqrt(n - 1), the sample SD of a centered column. Every solver selects the same
     *  under both, up to ties that rounding decides. A lambda2 is stated for columns of norm 1, and the selector
     *  converts it to the columns that it scaled. NONE leaves the scale of the columns to the caller and
     *  converts nothing (dn::ScalingMode says what the dummies follow). */
    dn::ScalingMode scaling_mode = dn::ScalingMode::L2;

    /** @brief Solver of the K random experiments (default CTLARS, in a CTRexGVSControl CTENET). The plain
     *  selector and T-Rex+DA refuse CTIENET and CTIENET_AUG, which need groups. T-Rex+GVS takes CTENET or
     *  CTENET_AUG with gvs_type = EN and CTIENET or CTIENET_AUG with gvs_type = IEN, where the default
     *  CTENET stands for CTIENET. It refuses any other solver. */
    disp::CTSolverType solver_type = disp::CTSolverType::CTLARS;

    /** @brief Solver hyperparameters. Each field of CTSolverParams says which selector reads it: the plain
     *  selector and T-Rex+DA read all of them. T-Rex+GVS reads `tol` alone and refuses another value than
     *  the default in the others. */
    disp::CTSolverParams solver_params{};

    /** @brief Stagnation stop: ends the T-loop after tloop_max_stagnant_steps steps whose count of selected variables
     *  does not grow. AUTO (nullopt, default) is on for CT-OMP, with which the T-loop can run on to its bound,
     *  because the solver goes on to admit noise variables while the estimated FDP stays below the target. For a
     *  path solver it is off, and SKIPL with a multiplier of 10 or more needs it there. */
    std::optional<bool> tloop_stagnation_stop = std::nullopt;

    /** @brief Consecutive non-increasing T-loop iterations before the
     *  stagnation stop fires (>= 1). */
    std::size_t tloop_max_stagnant_steps = 5;

    /** @brief Seed of the dummy generation, 64 bits wide on every platform
     *  (default -1). A seed >= 0 makes the run reproducible; a negative seed
     *  draws from the hardware entropy source. */
    std::int64_t seed = -1;

    /** @brief Verbose progress output (default true). */
    bool verbose = true;
};


/**
 * @brief A derived control: a control that derives from CTRexControl without
 * being CTRexControl, such as CTRexGVSControl. It belongs to its own selector;
 * the plain selector would drop its fields.
 */
template <class Control>
concept DerivedCTRexControl =
    std::derived_from<Control, CTRexControl> && !std::same_as<Control, CTRexControl>;


/**
 * @brief Returns the 0-based indices of the selected variables, ascending:
 * the positions of the entries 1 of a selection indicator.
 */
inline std::vector<std::size_t> selected_indices_of(const ctrex::utils::types::VectorXi& selected_var) {
    std::vector<std::size_t> indices;
    for (Eigen::Index j = 0; j < selected_var.size(); ++j) {
        if (selected_var(j) == 1) { indices.push_back(static_cast<std::size_t>(j)); }
    }
    return indices;
}


/**
 * @brief Result of the Complex T-Rex selection.
 */
struct CTRexResult {
    /** @brief 0/1 selection indicator over the p original variables. */
    ctrex::utils::types::VectorXi selected_var;

    /** @brief 0-based indices of the selected variables, ascending. */
    std::vector<std::size_t> selected_indices;

    /** @brief Winning voting threshold: a grid point, or exactly 1.0 when no
     *  (T, V) cell is feasible (empty selection). */
    double v_thresh{};

    /** @brief Number of selected variables per (T, V) cell. It has T_stop - 1 rows when T_stop > 1,
     *  because the selection leaves the final T out, else one row, and v_len columns. */
    ctrex::utils::types::MatrixXd R_mat;

    /** @brief Final T_stop reached by the T-loop. The selection is taken at
     *  T_star, which lies below T_stop when the T-loop ran. */
    std::size_t T_stop{};

    /** @brief Stopping time of the selection: the selected variables are
     *  those whose relative occurrence at T_star dummies exceeds v_thresh.
     *  0 when no (T, V) cell is feasible. */
    std::size_t T_star{};

    /** @brief Calibrated number of dummies. */
    std::size_t num_dummies{};

    /** @brief Calibrated dummy multiplier L (num_dummies / p). */
    std::size_t dummy_multiplier_L{};

    /** @brief Estimated FDP per (T, V) cell (T_stop x v_len). */
    ctrex::utils::types::MatrixXd FDP_hat_mat;

    /** @brief Relative occurrences per T (T_stop x p). */
    ctrex::utils::types::MatrixXd Phi_mat;

    /** @brief Deflated occurrences at the final T (p): capped at 1 from
     *  above, negative values kept. For T_stop > 1 this is not the step
     *  of the selection, which is taken at T_star < T_stop. */
    ctrex::utils::types::VectorXd Phi_prime;

    /** @brief Voting grid of the T-Rex paper: (K + 2i) / (2K) for
     *  i = 0, 1, ... while below 1 (ends at 1 - 1/K or 1 - 1/(2K)). */
    ctrex::utils::types::VectorXd voting_grid;

    /** @brief Mean of the FDP estimate of the selection over the K random experiments: the mean of the K
     *  jackknife pseudo-values at the cell (T_star, v_thresh), cut to [0, 1]. Each of them leaves one experiment
     *  out and holds the selection of the run. It is no part of the selection rule and can exceed the target.
     *  0 before a run and for an empty selection, whose estimate is 0. */
    double mean_FDP_hat{};

    /** @brief Standard error of the FDP estimate of the selection with respect to the K random experiments: the
     *  standard deviation of the pseudo-values over sqrt(K). It describes the influence of the dummies and
     *  carries no confidence level. 0 before a run, for an empty selection, and where no left-out experiment
     *  moves the estimate. */
    double sd_FDP_hat{};

    /** @brief Default construction, copy and move, declared because the destructor is. */
    CTRexResult() = default;
    CTRexResult(const CTRexResult&) = default;
    CTRexResult(CTRexResult&&) = default;
    CTRexResult& operator=(const CTRexResult&) = default;
    CTRexResult& operator=(CTRexResult&&) = default;

    /** @brief Virtual destructor: a derived result can be deleted through a pointer to CTRexResult. */
    virtual ~CTRexResult() = default;
};


/**
 * @brief Per-experiment evaluation: the (possibly deflated) relative
 * occurrences and the FDP quantities derived from one random-experiment run.
 *
 * @details All three vectors are real. The base selector fills them by the
 * plain Phi_prime / FDP_hat math; the dependency-aware variant (ctrex_da)
 * overrides evaluate_step() to deflate Phi/phi_T_mat first and, for
 * BT-style methods, to stash its per-rho calibration arrays as a side effect.
 */
struct StepView {
    /** @brief Relative occurrences fed to the accumulators (p). */
    ctrex::utils::types::VectorXd Phi;

    /** @brief Deflated occurrences Phi_prime (p). */
    ctrex::utils::types::VectorXd Phi_prime;

    /** @brief Estimated FDP over the voting grid (v_len). */
    ctrex::utils::types::VectorXd FDP_hat;
};


/**
 * @brief The Complex T-Rex selector.
 */
class CTRexSelector {
public:
    /**
     * @brief Construct a Complex T-Rex selector.
     *
     * @param X Complex design matrix (n x p), accessed zero-copy through the
     * Map: scaled (and, under CTRexControl::center, centered) IN PLACE at
     * construction and restored to the original values at the end of select()
     * or on destruction. The Map (and the buffer it views) must outlive the
     * selector. Throws if another live
     * selector already holds the same buffer normalized. Throws
     * std::invalid_argument, with X untouched, for an empty X, a non-finite
     * entry (real or imaginary part) and a dead column: a zero column, a
     * column whose squared norm underflows or overflows, and under
     * CTRexControl::center a constant column (centered norm at most
     * sqrt(machine epsilon) times the raw norm; a relative, unit-free test).
     * @param y Complex response vector (n, finite); copied, and the copy is
     * centered only under CTRexControl::center (the caller's y is never
     * modified).
     * @param tFDR Target FDR level in [0, 1], without a default; NaN is refused.
     * @param ctrex_control The control: the algorithmic settings, the `seed`
     * and the output `verbose`. The selector keeps a copy.
     */
    CTRexSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                  const Eigen::Map<Eigen::VectorXcd>& y,
                  double tFDR,
                  CTRexControl ctrex_control = CTRexControl());

    /** @brief Refuses braces in the place of the target FDR level when the program compiles: `(X, y, {})`
     *  would mean tFDR = 0. The level is written as a number. */
    CTRexSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                  const Eigen::Map<Eigen::VectorXcd>& y,
                  std::initializer_list<double> tFDR,
                  CTRexControl ctrex_control = CTRexControl()) = delete;

    /**
     * @brief Refuses a derived control when the program compiles: this selector would drop its own
     * fields. A derived selector passes the base part of its control cast to `const CTRexControl&`.
     * @tparam Control A control that derives from CTRexControl.
     */
    template <DerivedCTRexControl Control>
    CTRexSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                  const Eigen::Map<Eigen::VectorXcd>& y,
                  double tFDR,
                  const Control& control)
        : CTRexSelector(X, y, tFDR, static_cast<const CTRexControl&>(control)) {
        static_assert(!DerivedCTRexControl<Control>,
                      "CTRexSelector takes a CTRexControl. A derived control, such as CTRexGVSControl, belongs to "
                      "its own selector, such as CTRexGVSSelector. A selector that derives from CTRexSelector "
                      "passes the base part with static_cast<const CTRexControl&>(control).");
    }

    /** @brief Virtual destructor; restores X if still normalized. */
    virtual ~CTRexSelector();

    /** @brief Deleted copy constructor. */
    CTRexSelector(const CTRexSelector&) = delete;

    /** @brief Deleted copy assignment. */
    CTRexSelector& operator=(const CTRexSelector&) = delete;

    /**
     * @brief Run the full Complex T-Rex selection (L-loop, T-loop, voting).
     *
     * @details Runs once: a second call throws std::logic_error, and so does
     * a call after restore(). An exception that leaves select() gives X back
     * at once (original values, buffer claim released) and retires the
     * selector, so a later call throws std::logic_error as well.
     *
     * Behind the selection a jackknife over the K random experiments gives
     * mean_FDP_hat and sd_FDP_hat. It reads the votes of the experiments and
     * changes no other result.
     *
     * @return CTRexResult with the selected variables and diagnostics.
     */
    virtual CTRexResult select();

    /**
     * @brief Returns whether select() can still run. A selector runs once: true before a run, false
     * after select(), also one that ended with an exception, and after restore() gave X back.
     */
    bool can_select() const noexcept { return !released_ && !has_run_; }

    /**
     * @brief Returns the result of the run, as select() returned it. Before
     * select() the matrices are empty and T_stop, T_star and v_thresh are 0.
     * Not virtual: a derived selector hides it with its own result type.
     */
    const CTRexResult& get_result() const noexcept { return result_; }

    /**
     * @brief Gives X back before select(): undoes the in-place normalization
     * of the constructor and releases the buffer claim. Idempotent, and a
     * no-op after select(). A restored selector cannot run: select() throws.
     */
    void restore();

    // ==========================================================================
    // Getters: the settings
    // ==========================================================================

    /** @brief Returns the target FDR level, the third argument of the constructor. */
    double get_tFDR() const noexcept { return tFDR_; }

    /** @brief Returns the number of random experiments. */
    std::size_t get_K() const noexcept { return ctrex_control_.K; }

    /** @brief Returns the maximum dummy multiplier. */
    std::size_t get_max_dummy_multiplier() const noexcept { return ctrex_control_.max_dummy_multiplier; }

    /** @brief Returns whether T_stop is capped at min(num_dummies, ceil(n / 2)). */
    bool get_use_max_T_stop() const noexcept { return ctrex_control_.use_max_T_stop; }

    /** @brief The RESOLVED stagnation-stop setting (AUTO already replaced
     *  by the solver-family default in the constructor). */
    bool get_tloop_stagnation_stop() const {
        return ctrex_control_.tloop_stagnation_stop.value_or(false);
    }

    // ==========================================================================
    // Getters: the normalization of the constructor
    // ==========================================================================

    /** @brief Returns the column means removed from X (p; zero without centering). */
    const ctrex::utils::types::VectorXcd& get_X_means() const noexcept { return norm_params_.X_means; }

    /** @brief Returns the column scales divided out of X (p; one under ScalingMode::NONE). */
    const ctrex::utils::types::VectorXd& get_X_scales() const noexcept { return norm_params_.X_scales; }

    /** @brief Returns the mean removed from y (zero without centering). */
    ctrex::utils::types::Scalar get_y_mean() const noexcept { return norm_params_.y_mean; }

    // ==========================================================================
    // Getters: the result (CTRexResult, field by field; empty or 0 before select())
    // ==========================================================================

    /** @brief Returns the 0/1 selection indicator (CTRexResult::selected_var). */
    const ctrex::utils::types::VectorXi& get_selected_var() const noexcept { return result_.selected_var; }

    /** @brief Returns the 0-based indices of the selected variables, ascending. */
    const std::vector<std::size_t>& get_selected_indices() const noexcept { return result_.selected_indices; }

    /** @brief Returns the number of selected variables. */
    std::size_t get_num_selected() const noexcept { return result_.selected_indices.size(); }

    /** @brief Returns the calibrated number of dummies. */
    std::size_t get_num_dummies() const noexcept { return result_.num_dummies; }

    /** @brief Returns the calibrated dummy multiplier L (num_dummies / p). */
    std::size_t get_dummy_multiplier_L() const noexcept { return result_.dummy_multiplier_L; }

    /** @brief Returns the final T_stop of the T-loop; the selection is taken at get_T_star(). */
    std::size_t get_T_stop() const noexcept { return result_.T_stop; }

    /** @brief Returns the stopping time of the selection (CTRexResult::T_star). */
    std::size_t get_T_star() const noexcept { return result_.T_star; }

    /** @brief Returns the voting grid. */
    const ctrex::utils::types::VectorXd& get_voting_grid() const noexcept { return result_.voting_grid; }

    /** @brief Returns the winning voting threshold. */
    double get_v_thresh() const noexcept { return result_.v_thresh; }

    /** @brief Returns the estimated FDP per (T, V) cell. */
    const ctrex::utils::types::MatrixXd& get_FDP_hat_mat() const noexcept { return result_.FDP_hat_mat; }

    /** @brief Returns the relative occurrences per T. */
    const ctrex::utils::types::MatrixXd& get_Phi_mat() const noexcept { return result_.Phi_mat; }

    /** @brief Returns the number of selected variables per (T, V) cell. */
    const ctrex::utils::types::MatrixXd& get_R_mat() const noexcept { return result_.R_mat; }

    /** @brief Returns the deflated occurrences at the final T. */
    const ctrex::utils::types::VectorXd& get_Phi_prime() const noexcept { return result_.Phi_prime; }

    /** @brief Returns the mean of the FDP estimate of the selection over the random experiments
     *  (CTRexResult::mean_FDP_hat). */
    double get_mean_FDP_hat() const noexcept { return result_.mean_FDP_hat; }

    /** @brief Returns the standard error of the FDP estimate of the selection over the random experiments
     *  (CTRexResult::sd_FDP_hat). */
    double get_sd_FDP_hat() const noexcept { return result_.sd_FDP_hat; }

protected:
    /** @brief The checks of a derived selector. They get the base control, n and p. */
    using DerivedCheck = std::function<void(const CTRexControl&, Eigen::Index, Eigen::Index)>;

    /** @brief Constructs the base of a derived selector under its name, which starts the texts of the checks.
     *  @p derived_check (empty for none) runs behind the checks of the base, before the stagnation stop is
     *  resolved from the solver and before X is claimed and normalized, so a refusal leaves X untouched. It
     *  runs while the derived object is under construction and must not call its member functions. */
    CTRexSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                  const Eigen::Map<Eigen::VectorXcd>& y,
                  double tFDR,
                  CTRexControl ctrex_control,
                  const DerivedCheck& derived_check,
                  const char* selector);

    // ==========================================================================
    // Extension hooks (used by the GVS variant)
    // ==========================================================================

    /** @brief Called once at the start of select() (GVS: clustering, lambda2 CV). */
    virtual void on_select_begin() {}

    /** @brief Hands the runner the working X and y and K dummy blocks for one L iteration. The dummies are drawn
     *  by CTRexControl::dummy_distribution, keep the share dummy_mean_share_ of their mean and follow the scaling
     *  mode. Under MATCHED, dummy l of a block (0-based) takes the circularity quotient of column l mod p of X.
     *  T-Rex+GVS overrides this with cluster dummies (realized norms kept) and the solver of its track.
     *  @p num_dummies counts the dummies of a block, @p L_iter (from 1) tags their seeds. */
    virtual void prepare_dummies_for_L_step(Eigen::Index num_dummies, std::size_t L_iter);

    /**
     * @brief Turn one random-experiment result into the (Phi, Phi_prime,
     * FDP_hat) triple used by the L-loop / T-loop.
     *
     * @details Default (plain CTRex): no deflation — Phi = exp_results.Phi,
     * Phi_prime via compute_Phi_prime(), FDP_hat via compute_FDP_hat(). The ctrex_da variant
     * overrides this to apply dependency-aware deflation (and, for BT-style
     * methods, to build and stash its per-rho arrays for the 3-D selection).
     *
     * @param exp_results Aggregated occurrence statistics of the K experiments.
     * @param T_stop Current number of allowed dummies.
     * @param num_dummies Number of dummy variables.
     * @param voting_grid Voting grid.
     */
    virtual StepView evaluate_step(
        const ctrex::ctrex_selector_methods::ad::utils::experiment_runner::ExperimentResults& exp_results,
        Eigen::Index T_stop,
        Eigen::Index num_dummies,
        const ctrex::utils::types::VectorXd& voting_grid);

    /** @brief Seed per-T accumulators with the final L-loop evaluation (row 0).
     *  Default: no-op. ctrex_da seeds its per-rho BT accumulators. */
    virtual void init_T_accumulators(const StepView& /*view*/) {}

    /** @brief Append the current T-iteration evaluation to the accumulators.
     *  Default: no-op. ctrex_da appends a row to its per-rho BT accumulators. */
    virtual void append_T_row(const StepView& /*view*/) {}

    /** @brief Sets mean_FDP_hat and sd_FDP_hat of @p result by the jackknife over the K random experiments, and
     *  changes nothing else. Runs behind the selection and before finalize_selection_result(). Default:
     *  jackknife_selected_cell() on the occurrences votes / experiments. A selector whose estimate reads other
     *  occurrences overrides it. Port of run_FDP_hat_jackknife() of the real-valued TRexSelector.
     *  @param v_index Index of v_thresh in the voting grid, -1 without a feasible cell. */
    virtual void run_FDP_hat_jackknife(CTRexResult& result, Eigen::Index v_index);

    /** @brief Final hook before select() stores and returns the result. An
     *  override that replaces the selection replaces selected_var,
     *  selected_indices, v_thresh, R_mat, T_star, mean_FDP_hat and
     *  sd_FDP_hat together. */
    virtual void finalize_selection_result(CTRexResult& /*result*/) {}

    // ==========================================================================
    // Shared helpers
    // ==========================================================================

    /** @brief The occurrences (p x T_star) that an FDP estimate reads, from the vote counts (p x T_star) of a
     *  number of experiments. */
    using OccurrencesOfVotes =
        std::function<ctrex::utils::types::MatrixXd(const ctrex::utils::types::MatrixXd& votes, double experiments)>;

    /** @brief Jackknife of the FDP estimate at the selected cell (index @p v_index of the voting grid). Sets
     *  mean_FDP_hat, cut to [0, 1], and sd_FDP_hat of @p result, and leaves both at 0 for an empty selection. Every
     *  set of K - 1 experiments gets its own @p occurrences from its votes, its Phi_prime and its FDP estimate. Row
     *  T_star of @p Phi_mat, the occurrences of the full run with one row per T, holds the selected variables and
     *  those above 0.5 fixed. */
    void jackknife_selected_cell(CTRexResult& result, Eigen::Index v_index,
                                 const ctrex::utils::types::MatrixXd& Phi_mat,
                                 const OccurrencesOfVotes& occurrences) const;

    /** @brief Returns the voting grid of the T-Rex paper: point i is the one
     *  division (K + 2i) / (2K), for i = 0, 1, ... while the point is < 1.
     *  It ends at 1 - 1/K (even K) or 1 - 1/(2K) (odd K) and has
     *  floor((K - 1) / 2) + 1 points; a vote share m / K on a point is the
     *  identical double. */
    ctrex::utils::types::VectorXd create_voting_grid() const;

    /** @brief Returns the index of the L-loop's reference level in
     *  @p voting_grid: the last point <= CTRexControl::opt_thresh; 0 when the threshold lies
     *  below the grid (or is NaN), the last index for a threshold >= 1.
     *  Exact grid points: 0.75 is matched bitwise when it lies on the grid. */
    Eigen::Index optimization_point_index(const ctrex::utils::types::VectorXd& voting_grid) const;

    /** @brief Derive the 64-bit per-(experiment, L-tag) dummy block seed.
     *
     *  Packs (l_tag << 32 | k) into disjoint bit fields and mixes with the
     *  resolved base seed via mix_seed64, so block seeds live in a 64-bit
     *  domain (no birthday collisions between blocks, experiments, or the
     *  per-column engine seeds derived from them). Convention: STANDARD and
     *  SKIPL use l_tag = L-iteration; HCONCAT uses l_tag = 0 for all blocks
     *  (prefix-stable — expansions continue the same seed domain via the
     *  global column offset). */
    std::uint64_t derive_block_seed64(std::size_t experiment_k,
                                    std::size_t l_tag) const;

    /** @brief Restore X to the original scale and release the buffer claim.
     *  Idempotent (no-op if X is already denormalized). Subclasses that
     *  restore X inside their own overrides must call this instead of
     *  denormalizing directly, so the buffer claim is released. */
    void denormalize_and_release_X();

    /** @brief Coherence distance matrix 1 - |rho| of the columns of the working design, the one that the
     *  solvers see: the centered columns under CTRexControl::center, the columns as given otherwise. The scale
     *  of a column does not change its coherence. The derived selectors group and cluster on it. */
    ctrex::utils::types::MatrixXd corr_distance_matrix() const;

    /** @brief Same as corr_distance_matrix() for a subset of the columns. The coherence of a pair depends
     *  on its two columns alone, so a subset is clustered on its own distance matrix. */
    ctrex::utils::types::MatrixXd corr_distance_matrix(const std::vector<Eigen::Index>& cols) const;

    /** @brief Two coherence distances that differ by at most 2^-32 are tied, in
     *  the clustering, the cuts and the neighbor thresholds of the derived selectors. Equal coherences differ
     *  in their last bits with the scaling and the BLAS. The value lies about four orders above that rounding
     *  and far below the sampling error of a coherence, about 1 / sqrt(n). */
    static constexpr double corr_tie_tolerance = 0x1p-32;

    // ==========================================================================
    // Data members
    // ==========================================================================

    /** @brief Non-owning view of the caller's design matrix. Holds the
     *  NORMALIZED data between construction and the end of select() (or
     *  destruction); dereference as (*X_). */
    Eigen::Map<Eigen::MatrixXcd>* X_{};

    /** @brief Working copy of the response, centered only under CTRexControl::center. */
    ctrex::utils::types::VectorXcd y_;

    /** @brief Normalization parameters (means/scales of X, mean of y). */
    dn::NormalizationParams norm_params_;

    /** @brief Tracks whether X is currently in normalized state; guards
     *  against double denormalization (select() end + destructor). */
    bool X_is_normalized_{false};

    /** @brief Share of its mean that a dummy keeps: 0 under CTRexControl::center (centered dummies), else
     *  the largest modulus of dn::relative_column_means() of X, at most 1. */
    double dummy_mean_share_{0.0};

    /** @brief Circularity quotients of the working columns of X (p), which the dummies of
     *  prepare_dummies_for_L_step() take over. Empty unless CTRexControl::dummy_distribution is MATCHED.
     *  T-Rex+GVS does not read them. */
    ctrex::utils::types::VectorXcd dummy_quotients_;

    /** @brief True after restore() gave X back before a run. */
    bool released_{false};

    /** @brief True from the start of select() on, also when it ends with an exception. */
    bool has_run_{false};

    /** @brief The result of the run; default (empty, zeros) before select(). */
    CTRexResult result_{};

    /** @brief Number of samples. */
    Eigen::Index n_{};

    /** @brief Number of original variables. */
    Eigen::Index p_{};

    /** @brief Target FDR level, the third argument of the constructor. */
    double tFDR_{};

    /** @brief Control parameters. */
    CTRexControl ctrex_control_{};

    /** @brief Resolved 64-bit base seed for dummy generation: the user seed
     *  when seed >= 0, else two packed hardware-entropy draws. */
    std::uint64_t resolved_base_seed_{};

    /** @brief User-supplied seed as given (CTRexControl::seed, -1 = unseeded).
     *  Kept for components that must stay hardware-random on unseeded runs
     *  (solver tie-breaking). */
    std::int64_t seed_{-1};

    /** @brief Verbose flag (CTRexControl::verbose). */
    bool verbose_{};

    /** @brief Experiment driver (owns dummy blocks and warm-started solvers). */
    std::unique_ptr<ctrex::ctrex_selector_methods::ad::utils::experiment_runner::ExperimentRunner> experiment_runner_;

    /** @brief Retained standardized dummy blocks for HCONCAT expansion. */
    std::vector<ctrex::utils::types::MatrixXcd> stored_dummies_;

    /** @brief Name of the selector that was built. It starts the texts of the checks and the warnings. */
    std::string selector_name_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_core */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_CORE_CTREX_HPP */
