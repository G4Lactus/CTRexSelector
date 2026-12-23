// ===================================================================================
// ctrex.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_CORE_CTREX_HPP
#define CTREX_SELECTOR_METHODS_CTREX_CORE_CTREX_HPP
// ===================================================================================
/**
 * @file ctrex.hpp
 *
 * @brief The Complex T-Rex selector (CTRex): FDR-controlled variable
 * selection for high-dimensional complex-valued linear regression.
 *
 * @details C++ port of the CTrex R reference (ctrex.R) on the architecture of
 * the real-valued TRexSelector:
 *
 * 1. L-loop: calibrate the number of dummies (num_dummies = L * p) at
 *    T_stop = 1 until the estimated FDP at the optimization voting level
 *    (default 75%) drops to the target.
 * 2. T-loop: increase T_stop, warm-starting the K solvers (ctrl.solver_type,
 *    default CT-LARS), until the estimated FDP at the highest voting level
 *    exceeds the target.
 * 3. Selection: maximize the number of selected variables over all feasible
 *    (T, V) cells (estimated FDP <= tFDR).
 *
 * L-loop strategies (subset of the reference):
 * - STANDARD: fresh dummies at each L iteration (CTrex R reference behavior).
 * - HCONCAT:  horizontally expand the dummy matrices, reusing earlier draws.
 * - SKIPL:    skip the calibration; fixed num_dummies = max_dummy_multiplier * p.
 *
 * @note As in the real-valued reference, the selector operates on the
 * caller's X buffer THROUGH AN Eigen::Map: X is scaled (and, under
 * ctrl.center, centered) in place at construction and restored to its
 * original values when select() finishes (also by an exception), when a
 * constructor step after the normalization throws, or when the selector is
 * destroyed. A process-wide buffer registry rejects a second live selector on
 * the same buffer, so concurrent workflows fail loudly instead of corrupting
 * data. y is copied, and the copy is centered only under ctrl.center (the
 * caller's y is never modified).
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ctrex_utils/ctrex_data_normalizer.hpp>
#include <ctrex_selector_methods/ctrex_utils/ctrex_experiment_runner.hpp>

// utils includes
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_core
namespace ctrex::ctrex_selector_methods::ctrex_core {

// ===================================================================================

// Namespace alias for the data normalizer (scaling modes, parameters)
namespace dn = ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer;

// Namespace alias for the solver dispatch layer (solver types, hyperparams)
namespace sd = ctrex::ctrex_selector_methods::ctrex_utils::solver_dispatch;

// ===================================================================================

/**
 * @brief Classify a solver type as greedy (winner-take-all per step).
 *
 * @details Greedy solvers (the OMP family) run into a noise trap in the
 * T-loop: they keep admitting variables until the maximum number of
 * dummies is selected instead of terminating, so they need the
 * stagnation-stop guard (AUTO default) and, under CT-Rex DA, the
 * exchangeable tie-break. Equiangular LARS-path solvers terminate
 * properly on their own.
 */
inline constexpr bool isGreedySolver(sd::SolverTypeForCTRex st) noexcept {
    switch (st) {
        case sd::SolverTypeForCTRex::CTLARS:
        case sd::SolverTypeForCTRex::CTLASSO:
        case sd::SolverTypeForCTRex::CTENET:
        case sd::SolverTypeForCTRex::CTENET_AUG:
        case sd::SolverTypeForCTRex::CTIENET:
        case sd::SolverTypeForCTRex::CTIENET_AUG:
            return false;
        default:
            return true;  // CTOMP and any future greedy family member
    }
}

// ===================================================================================

/**
 * @brief Strategy for the L-loop (num_dummies calibration).
 */
enum class LLoopStrategy {
    SKIPL,     // Skip L-loop: fixed dummies = max_dummy_multiplier * p.
    STANDARD,  // Fresh dummies at each L-loop iteration (R reference).
    HCONCAT    // Horizontally expand dummy matrices (reuses earlier draws).
};


/**
 * @brief Control parameters of the Complex T-Rex selector.
 */
struct CTRexControlParameter {
    /** @brief Number of random experiments. */
    int K = 20;

    /** @brief Maximum dummy multiplier (num_dummies <= max_dummy_multiplier * p). */
    int max_dummy_multiplier = 10;

    /** @brief Cap T_stop at min(num_dummies, ceil(n / 2)). */
    bool use_max_T_stop = true;

    /** @brief Voting level of the L-loop FDP check (default 75%). The L-loop
     *  reads the last grid point <= opt_threshold: 0.75 itself when K is
     *  divisible by 4, 0.7 for K = 10; the first grid point for a threshold
     *  below the grid, the last one for a threshold >= 1. */
    double opt_threshold = 0.75;

    /** @brief Complex dummy distribution (Gaussian CN(0,1) or circular uniform). */
    ctrex::ctrex_utils::datageneration::dummygen::Distribution dummy_distribution{};

    /** @brief L-loop strategy (default STANDARD, matching the R reference). */
    LLoopStrategy lloop_strategy = LLoopStrategy::STANDARD;

    /** @brief Run the K random experiments OpenMP-parallel. */
    bool parallel_rnd_experiments = true;

    /** @brief Center X and y before scaling (complex intercept absorption).
     *  Centering is a MODEL statement: it implicitly fits an unpenalized
     *  complex intercept. Default OFF — the complex sensing models this
     *  library targets (steering / Vandermonde / Fourier dictionaries) have
     *  no intercept, and centering annihilates any constant atom (e.g. the
     *  broadside steering vector): the constructor refuses a column whose
     *  centered norm is at most sqrt(machine epsilon) times its raw norm,
     *  whatever its value or units. Enable only when your model contains a
     *  complex intercept you want absorbed.
     *  Applies to X and y ONLY: the white dummy blocks are ALWAYS centered
     *  (synthetic nulls with exact zero mean, reference convention —
     *  random draws are never constant atoms). */
    bool center = false;

    /** @brief Column scaling convention applied to X (in place) and to the
     *  dummy blocks (which are additionally always centered). Default L2;
     *  ZSCORE divides by the sample SD instead of the norm (both yield
     *  identical selections for the plain CTRex — uniform column rescaling
     *  leaves the LARS path order invariant); NONE leaves the DESIGN
     *  columns untouched (user-managed scaling; dummies then follow the
     *  unit-L2 standard). */
    dn::ScalingMode scaling_mode = dn::ScalingMode::L2;

    /** @brief Numerical zero of the selector: the threshold of the
     *  high-occurrence increment in the FDP estimate (phiPrime), the activity
     *  test |beta| > eps of the random experiments, and the near-zero scale
     *  of the dummy normalization. The dead-column test of X does not read
     *  it: that test is relative (see dn::validateX). */
    double eps = ctrex::ctrex_utils::types::kEps;

    /** @brief Solver used for the K random experiments (default CTLARS —
     *  the pre-dispatch behavior). CTIENET/CTIENET_AUG are GVS-only. */
    sd::SolverTypeForCTRex solver_type = sd::SolverTypeForCTRex::CTLARS;

    /** @brief Solver hyperparameters (lambda2 for the EN family,
     *  exchangeable tie-break for greedy solvers, ...). */
    sd::SolverHyperparameters solver_params{};

    /**
     * @brief T-loop stagnation stop. AUTO (nullopt, default): resolved by
     * solver family in the constructor — ON for greedy solvers
     * (isGreedySolver), OFF for LARS-path solvers. Greedy solvers run
     * into a noise trap in the T-loop (they keep admitting variables
     * until the maximum number of dummies is selected instead of
     * terminating); the stagnation guard breaks the loop after
     * tloop_max_stagnant_steps non-increasing conservative selection
     * counts.
     */
    std::optional<bool> tloop_stagnation_stop = std::nullopt;

    /** @brief Consecutive non-increasing T-loop iterations before the
     *  stagnation stop fires. */
    std::size_t tloop_max_stagnant_steps = 5;
};


/**
 * @brief Result of the Complex T-Rex selection.
 */
struct SelectionResult {
    /** @brief 0/1 selection indicator over the p original variables. */
    ctrex::ctrex_utils::types::VectorXi selected_var;

    /** @brief Winning voting threshold: a grid point, or exactly 1.0 when no
     *  (T, V) cell is feasible (empty selection). */
    double v_thresh{};

    /** @brief Number of selected variables per (T, V) cell. */
    ctrex::ctrex_utils::types::MatrixXd R_mat;

    /** @brief Final T_stop reached by the T-loop. */
    std::size_t T_stop{};

    /** @brief Calibrated number of dummies. */
    Eigen::Index num_dummies{};

    /** @brief Calibrated dummy factor L (num_dummies / p). */
    int dummy_factor_L{};

    /** @brief Estimated FDP per (T, V) cell (T_stop x V_len). */
    ctrex::ctrex_utils::types::MatrixXd FDP_hat_mat;

    /** @brief Relative occurrences per T (T_stop x p). */
    ctrex::ctrex_utils::types::MatrixXd Phi_mat;

    /** @brief Deflated occurrences at the final T (p): capped at 1 from
     *  above, negative values kept. */
    ctrex::ctrex_utils::types::VectorXd Phi_prime;

    /** @brief Voting grid of the T-Rex paper: (K + 2i) / (2K) for
     *  i = 0, 1, ... while below 1 (ends at 1 - 1/K or 1 - 1/(2K)). */
    ctrex::ctrex_utils::types::VectorXd voting_grid;
};


/**
 * @brief Per-experiment evaluation: the (possibly deflated) relative
 * occurrences and the FDP quantities derived from one random-experiment run.
 *
 * @details All three vectors are real. The base selector fills them by the
 * plain Phi_prime / FDP_hat math; the dependency-aware variant (ctrex_da)
 * overrides evaluateExperiment() to deflate Phi/phi_T_mat first and, for
 * BT-style methods, to stash its per-rho calibration arrays as a side effect.
 */
struct StepEvaluation {
    /** @brief Relative occurrences fed to the accumulators (p). */
    ctrex::ctrex_utils::types::VectorXd Phi;

    /** @brief Deflated occurrences Phi_prime (p). */
    ctrex::ctrex_utils::types::VectorXd Phi_prime;

    /** @brief Estimated FDP over the voting grid (V_len). */
    ctrex::ctrex_utils::types::VectorXd FDP_hat;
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
     * Map: scaled (and, under ctrl.center, centered) IN PLACE at construction
     * and restored to the original values at the end of select() or on
     * destruction. The Map (and the buffer it views) must outlive the
     * selector. Throws if another live
     * selector already holds the same buffer normalized. Throws
     * std::invalid_argument, with X untouched, for an empty X, a non-finite
     * entry (real or imaginary part) and a dead column: a zero column, a
     * column whose squared norm underflows or overflows, and under
     * ctrl.center a constant column (centered norm at most sqrt(machine
     * epsilon) times the raw norm; a relative, unit-free test).
     * @param y Complex response vector (n, finite); copied, and the copy is
     * centered only under ctrl.center (the caller's y is never modified).
     * @param tFDR Target FDR level in [0, 1] (NaN is refused).
     * @param ctrl Control parameters.
     * @param seed Seed for the dummy generation, 64 bits wide on every
     * platform (< 0: random).
     * @param verbose Verbose progress output.
     */
    CTRexSelector(Eigen::Map<Eigen::MatrixXcd>& X,
                  const Eigen::Map<Eigen::VectorXcd>& y,
                  double tFDR = 0.1,
                  CTRexControlParameter ctrl = CTRexControlParameter(),
                  std::int64_t seed = -1,
                  bool verbose = true);

    /** @brief Virtual destructor; restores X if still normalized. */
    virtual ~CTRexSelector();

    /** @brief Deleted copy constructor. */
    CTRexSelector(const CTRexSelector&) = delete;

    /** @brief Deleted copy assignment. */
    CTRexSelector& operator=(const CTRexSelector&) = delete;

    /**
     * @brief Run the full Complex T-Rex selection (L-loop, T-loop, voting).
     *
     * @details Runs once: a second call throws std::logic_error. An exception
     * that leaves select() gives X back at once (original values, buffer
     * claim released) and retires the selector, so a later call throws the
     * same std::logic_error.
     *
     * @return SelectionResult with the selected variables and diagnostics.
     */
    virtual SelectionResult select();

    /** @brief The RESOLVED stagnation-stop setting (AUTO already replaced
     *  by the solver-family default in the constructor). */
    bool getStagnationCheck() const {
        return ctrl_.tloop_stagnation_stop.value_or(false);
    }

protected:
    // ==========================================================================
    // Extension hooks (used by the GVS variant)
    // ==========================================================================

    /** @brief Called once at the start of select() (GVS: clustering, lambda_2 CV). */
    virtual void onSelectBegin() {}

    /**
     * @brief Build the experiment design for the current L iteration and hand
     * it to the runner.
     *
     * @details Default (plain CTRex): the shared working X block, the working
     * copy of y (centered only under ctrl.center), and per-experiment complex
     * dummy blocks per the configured distribution and L-loop strategy —
     * white dummies are ALWAYS centered and scaled to
     * the working convention (exact zero mean + exact norms, independent of
     * ctrl.center; reference convention). GVS overrides this with center-only
     * cluster-MVN dummies (realized norms kept) and the cEN/cIEN solver spec.
     *
     * @param num_dummies Number of dummies of this L iteration.
     * @param lloop_iteration 1-based L iteration counter (seeding tag).
     */
    virtual void buildDesign(Eigen::Index num_dummies, int lloop_iteration);

    /**
     * @brief Turn one random-experiment result into the (Phi, Phi_prime,
     * FDP_hat) triple used by the L-loop / T-loop.
     *
     * @details Default (plain CTRex): no deflation — Phi = rand_exp.Phi,
     * Phi_prime via phiPrime(), FDP_hat via fdpHat(). The ctrex_da variant
     * overrides this to apply dependency-aware deflation (and, for BT-style
     * methods, to build and stash its per-rho arrays for the 3-D selection).
     *
     * @param rand_exp Aggregated occurrence statistics of the K experiments.
     * @param T_stop Current number of allowed dummies.
     * @param num_dummies Number of dummy variables.
     * @param V Voting grid.
     */
    virtual StepEvaluation evaluateExperiment(
        const ctrex::ctrex_selector_methods::ctrex_utils::ExperimentResults& rand_exp,
        Eigen::Index T_stop,
        Eigen::Index num_dummies,
        const ctrex::ctrex_utils::types::VectorXd& V);

    /** @brief Seed per-T accumulators with the final L-loop evaluation (row 0).
     *  Default: no-op. ctrex_da seeds its per-rho BT accumulators. */
    virtual void initAccumulators(const StepEvaluation& /*eval*/) {}

    /** @brief Append the current T-iteration evaluation to the accumulators.
     *  Default: no-op. ctrex_da appends a row to its per-rho BT accumulators. */
    virtual void appendAccumulators(const StepEvaluation& /*eval*/) {}

    /** @brief Final hook before select() returns (GVS: attach extra results). */
    virtual void finalizeSelectionResult(SelectionResult& /*result*/) {}

    // ==========================================================================
    // Shared helpers
    // ==========================================================================

    /** @brief Returns the voting grid of the T-Rex paper: point i is the one
     *  division (K + 2i) / (2K), for i = 0, 1, ... while the point is < 1.
     *  It ends at 1 - 1/K (even K) or 1 - 1/(2K) (odd K) and has
     *  floor((K - 1) / 2) + 1 points; a vote share m / K on a point is the
     *  identical double. */
    ctrex::ctrex_utils::types::VectorXd makeVotingGrid() const;

    /** @brief Returns the index of the L-loop's reference level in the grid
     *  V: the last point <= ctrl.opt_threshold; 0 when the threshold lies
     *  below the grid (or is NaN), the last index for a threshold >= 1.
     *  Exact grid points: 0.75 is matched bitwise when it lies on the grid. */
    Eigen::Index optimizationPointIndex(const ctrex::ctrex_utils::types::VectorXd& V) const;

    /** @brief Derive the 64-bit per-(experiment, L-tag) dummy block seed.
     *
     *  Packs (l_tag << 32 | k) into disjoint bit fields and mixes with the
     *  resolved base seed via mix_seed64, so block seeds live in a 64-bit
     *  domain (no birthday collisions between blocks, experiments, or the
     *  per-column engine seeds derived from them). Convention: STANDARD and
     *  SKIPL use l_tag = L-iteration; HCONCAT uses l_tag = 0 for all blocks
     *  (prefix-stable — expansions continue the same seed domain via the
     *  global column offset). */
    std::uint64_t deriveBlockSeed64(std::size_t experiment_k,
                                    std::size_t l_tag) const;

    /** @brief Restore X to the original scale and release the buffer claim.
     *  Idempotent (no-op if X is already denormalized). Subclasses that
     *  restore X inside their own overrides must call this instead of
     *  denormalizing directly, so the buffer claim is released. */
    void denormalizeAndReleaseX();

    /** @brief Coherence distance matrix of the RAW column directions.
     *  Coherence-based clustering must run on the raw columns: correlation
     *  is invariant to the column scaling but NOT to centering, and a
     *  centered constant atom degenerates to a zero column with 0/0
     *  coherence. The raw Gram is computed from the working design via the
     *  rank-2 normalization correction (means/scales in norm_params_) — the
     *  raw n x p matrix is never materialized, so this stays O(p^2) extra
     *  memory for huge designs. With centering off (the default) the
     *  correction vanishes identically. */
    ctrex::ctrex_utils::types::MatrixXd rawCoherenceDistanceMatrix() const;

    /** @brief Same as rawCoherenceDistanceMatrix() restricted to a column
     *  subset (the coherence of a pair depends only on the two columns, so
     *  clustering a subset on its own distance matrix is exact). */
    ctrex::ctrex_utils::types::MatrixXd rawCoherenceDistanceMatrix(
        const std::vector<Eigen::Index>& cols) const;

    // ==========================================================================
    // Data members
    // ==========================================================================

    /** @brief Non-owning view of the caller's design matrix. Holds the
     *  NORMALIZED data between construction and the end of select() (or
     *  destruction); dereference as (*X_). */
    Eigen::Map<Eigen::MatrixXcd>* X_{};

    /** @brief Working copy of the response, centered only under ctrl.center. */
    ctrex::ctrex_utils::types::VectorXcd y_centered_;

    /** @brief Normalization parameters (means/scales of X, mean of y). */
    dn::NormalizationParams norm_params_;

    /** @brief Tracks whether X is currently in normalized state; guards
     *  against double denormalization (select() end + destructor). */
    bool X_is_normalized_{false};

    /** @brief Number of samples. */
    Eigen::Index n_{};

    /** @brief Number of original variables. */
    Eigen::Index p_{};

    /** @brief Target FDR level. */
    double tFDR_{};

    /** @brief Control parameters. */
    CTRexControlParameter ctrl_{};

    /** @brief Resolved 64-bit base seed for dummy generation: the user seed
     *  when seed >= 0, else two packed hardware-entropy draws. */
    std::uint64_t seed_base_{};

    /** @brief User-supplied seed as given (-1 = unseeded). Kept for
     *  components that must stay hardware-random on unseeded runs (solver
     *  tie-breaking). */
    std::int64_t user_seed_{-1};

    /** @brief Verbose flag. */
    bool verbose_{};

    /** @brief Experiment driver (owns dummy blocks and warm-started solvers). */
    std::unique_ptr<ctrex::ctrex_selector_methods::ctrex_utils::ExperimentRunner> runner_;

    /** @brief Retained standardized dummy blocks for HCONCAT expansion. */
    std::vector<ctrex::ctrex_utils::types::MatrixXcd> retained_dummies_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_core */

#endif /* CTREX_SELECTOR_METHODS_CTREX_CORE_CTREX_HPP */
