// ===================================================================================
// ctsolver_lars.hpp
// ===================================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LARS_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LARS_HPP
// ===================================================================================
/**
 * @file ctsolver_lars.hpp
 *
 * @brief Header file for the Complex Terminating Least Angle Regression
 * (CT-LARS) solver.
 *
 * @details The CTSolverLARS class implements the complex-valued T-LARS
 * algorithm for variable selection in complex linear regression, with support
 * for dummy variable augmentation and dummy-count early termination.
 *
 * Architecture: mirrors the real-valued TLARS_Solver of the TRexSelector
 * reference project — incremental Hermitian Cholesky rank-1 updates,
 * Kahan-compensated correlation updates, and backsolve-based equiangular
 * directions (O(k^2) per step instead of the O(k^3) full Gram inversion of
 * the ctlars R reference).
 *
 * Complex math: follows Graff et al., "Reduced-order modeling using dynamic
 * mode decomposition and least angle regression" (LARS4DMD), Section III,
 * Algorithm 2:
 * - Correlations via the Euclidean inner product over C^n: c = Z^H (y - y_hat).
 * - Maximum absolute correlation C_max = max_j |c_j| (modulus).
 * - Phase alignment via the complex signum sgn_C(z) = z / |z|.
 * - Equi-angle quantities fold through the unitary phase matrix S = diag(s):
 *   1^T (S^H G S)^-1 1 = s^H G^-1 s (real), so the UNSIGNED Hermitian Gram
 *   G = X_A^H X_A is factored (G = R^H R) and solved with the phase vector s
 *   as right-hand side: w = A_A * G^-1 s, u = X_A w, beta_A += gamma * w.
 * - Step size from the closed-form complex quadratic (Algorithm 2, step 2.6),
 *   with the numerical guards of the ctlars R reference (discriminant
 *   flooring, positive-root selection).
 *
 * Behavioral parity with the ctlars R reference:
 * - Active phases are recomputed from the CURRENT correlations each step.
 * - Exactly one variable joins the active set per step.
 * - Dummy-count termination: stop when count_active_dummies_ >= T_stop.
 * - No LASSO drop step in CT-LARS itself (pure additive LARS), no lambda
 *   path storage beyond the per-step C_max sequence.
 *
 * Shared drop machinery: like the real-valued TLARS_Solver reference, this
 * class HOSTS the LASSO-style drop machinery (compute_gamma_sign_change /
 * process_lasso_drops / refresh_dropped_correlation) for its cycling
 * descendants (CT-LASSO, CT-ENET, CT-IENET); CT-LARS never calls it.
 *
 * Complex phase bookkeeping: the reference stores entry-time signs in a
 * Sign_ vector (pushed on activation, erased on drop). CT-LARS instead
 * recomputes phases via phase_vector() from correlations_(actives_[i]),
 * which are FROZEN at their activation values (update_correlations only
 * touches inactive entries) — the complex equivalent of entry-time signs.
 * Drops therefore need no phase-vector bookkeeping: shrinking actives_
 * shrinks the phase vector automatically.
 */
// ===================================================================================

// std includes
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// Cereal includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/base_class.hpp>
#include <cereal/types/polymorphic.hpp>

// CTSolver Base class include
#include <ctsolvers/ad/ctsolver_base.hpp>

// ===================================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ===================================================================================

/**
 * @brief Complex Terminating Least Angle Regression (CT-LARS) solver.
 */
class CTSolverLARS : public CTSolverBase {
protected:
    // ==========================================================================
    // CT-LARS specific state variables
    // ==========================================================================

    /** @brief Regularization parameter sequence (max. correlation modulus per step). */
    std::vector<double> lambda_;

    /**
    * @brief Kahan summation compensation vector for incremental complex
    * correlation updates. Used to maintain numerical precision across steps.
     */
    Eigen::VectorXcd correlation_compensation_{};

    /** @brief Equiangular vector normalization value for current step
     *  (A_A = 1 / sqrt(Re(s^H G^-1 s)), real). */
    double A_A_{};

    /** @brief Kahan summation refresh interval (steps before full recomputation). */
    std::size_t kahan_refresh_interval_{20};

    /** @brief Monotonic counter of variable removals. Stays 0 in plain
     *  CT-LARS; maintained by cycling descendants (CT-LASSO, CT-ENET). */
    std::size_t num_removals_{0};

    /** @brief Pending drop-recovery step (adopted 2026-08-15 with the
     *  reference fix, TRexSelector-beyond ffcfd62), shared by the cycling
     *  descendants (CT-LASSO, CT-ENET, CT-IENET): set when the previous
     *  step ended in a drop. The next execute_step iteration then adds NO
     *  variable and moves along the REDUCED active set until an inactive
     *  genuinely catches up — the R-lars / CRAN-tlars drop-breakpoint
     *  semantics. Without it, the just-dropped variable (still exactly at
     *  the equicorrelation level) is re-added immediately and its
     *  coefficient rides a non-lasso branch (phase-misaligned with its
     *  correlation). Stays false in plain CT-LARS (no drops). Serialized
     *  so warm starts resume correctly. */
    bool drop_recovery_pending_{false};

    /** @brief Variables dropped by the MOST RECENT process_lasso_drops call.
     *  The following recovery step excludes them from candidacy: a dropped
     *  variable cannot catch up at the very breakpoint it left (its
     *  correlation falls strictly below the active level along the reduced
     *  direction — Efron's lemma); only a scale-DEPENDENT fp-noise root of
     *  the step-size quadratic says otherwise, which would break the
     *  scaling-mode invariance of the selection. Genuine re-entry happens
     *  at a later breakpoint. Serialized for warm-start correctness. */
    std::vector<std::size_t> last_dropped_vars_{};

public:

    // ============================================================================
    // Constructor/Destructor
    // ============================================================================

    /**
     * @brief Construct a CTSolverLARS object using data and configuration.
     *
     * @param X Original complex design matrix (n x p).
     * @param D Complex dummy design matrix (n x num_dummies).
     * @param y Complex response vector (n).
     * @param normalize If true, X, D, and y are centered and the predictor
     *        columns scaled (standardize semantics of the ctlars R reference).
     * @param intercept If true, the effective sample size is n - 1.
     * @param verbose If true, print status and diagnostics during execution.
     * @param scaling_mode Column-scaling convention. Default ZSCORE
     *        (magnitude-based sample SD, matching R's scale_x).
     *
     * @note X and D are not copied nor owned, so changes to X or D alter the
     *       underlying data.
     *
     * @note Has an internal column-dropping logic for near-constant columns
     *       which is active if normalize is true. Otherwise ensure that you
     *       exclude collinear columns a priori before passing X to the
     *       algorithm.
     */
    CTSolverLARS(Eigen::Map<Eigen::MatrixXcd>& X,
                  Eigen::Map<Eigen::MatrixXcd>& D,
                  Eigen::Map<Eigen::VectorXcd>& y,
                  bool normalize = true,
                  bool intercept = false,
                  bool verbose = false,
                  CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE
                 );

    /**
     * @brief Default constructor for serialization or deferred initialization.
     * @note X_ must be set via reconnect() before running any algorithm.
     */
    CTSolverLARS();

    /**
     * @brief Virtual destructor (X_ pointer is not owned, so not deleted).
     * @note Present for completeness and to support inheritance.
     */
    virtual ~CTSolverLARS() override = default;

    /** @brief Deleted copy constructor and assignment. */
    CTSolverLARS(const CTSolverLARS&) = delete;

    /** @brief Deleted copy assignment operator. */
    CTSolverLARS& operator=(const CTSolverLARS&) = delete;

    /** @brief Defaulted move constructor. */
    CTSolverLARS(CTSolverLARS&&) = default;

    /** @brief Deleted move assignment operator. */
    CTSolverLARS& operator=(CTSolverLARS&&) = delete;

    // ============================================================================
    // Main Algorithm (Overrides Pure Virtual)
    // ============================================================================

    /**
     * @brief Compute the CT-LARS solution path with early stopping based on
     * the dummy threshold.
     *
     * @param T_stop Number of dummies for early stopping threshold,
     * (0 = full solution path, default).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     *
     * @note Internal state is updated in-place; supports warm-starts (repeated
     * calls with growing T_stop continue the path) and serialization.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Convert solver type to human-readable string for reporting/logging.
     *
     * @return Static string name.
     */
    std::string solver_type_to_string() const override { return "CTLARS"; }

    // ============================================================================
    // Specific Getters and Setters for CTLARS
    // ============================================================================

    /** @brief Get regularization parameter sequence (lambda = max. correlation
     *  modulus per step). */
    const std::vector<double>& get_lambda() const noexcept { return lambda_; }

    /**
     * @brief Set Kahan summation refresh interval (steps between full recomputations).
     *
     * @param interval Number of steps between full refreshes computations.
     *                 Smaller values (10-20) provide higher numerical stability.
     *                 Larger values (50-100) reduce computational cost for stability.
     *
     * @note Must be called before execute_step(); Typical range: 10 - 50.
     *
     * @throws std::invalid_argument if @p interval is 0 (the interval stays unchanged).
     */
    void set_kahan_refresh_interval(std::size_t interval);

    /**
     * @brief Get current Kahan summation refresh interval.
     */
    std::size_t get_kahan_refresh_interval() const noexcept { return kahan_refresh_interval_; }

    /**
     * @brief Get total number of variable removals (negative actions).
     * @return Monotonic count of all drops throughout the solution path
     *         (always 0 for non-cycling solvers).
     */
    std::size_t get_num_removals() const noexcept { return num_removals_; }

    /**
     * @brief Get cycling ratio (removals / additions).
     * @return Ratio, or 0.0 if no additions yet.
     */
    double get_cycling_ratio() const {
        if (num_additions_ == 0) { return 0.0; }
        return static_cast<double>(num_removals_) /
               static_cast<double>(num_additions_);
    }

    // ============================================================================
    // De-/Serialization
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal model and path state except for input matrices.
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<CTSolverBase>(this),
            CEREAL_NVP(lambda_),
            CEREAL_NVP(correlation_compensation_),
            CEREAL_NVP(A_A_),
            CEREAL_NVP(kahan_refresh_interval_),
            CEREAL_NVP(num_removals_),
            CEREAL_NVP(drop_recovery_pending_),
            CEREAL_NVP(last_dropped_vars_)
        );
    }

    /**
     * @brief Save the current CTLARS solver/model state to file (binary serialization).
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * When you write oarchive(*this), cereal resolves the serialize template based on the static
     * type of *this at the call site — not the runtime type.
     *
     * @param filename Path to output file.
     */
    virtual void save(const std::string& filename) const;

    /**
     * @brief Load CTLARS solver state from file (binary serialization).
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized CTSolverLARS object connected to X and D.
     */
    static CTSolverLARS load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXcd>& X,
                              Eigen::Map<Eigen::MatrixXcd>& D);

protected:

    // ============================================================================
    // Internal CT-LARS math helpers
    // ============================================================================

    /**
     * @brief Update complex correlations incrementally with periodic refresh.
     *
     * @details Uses Kahan's algorithm for incremental updates c_j -= gamma * a_j
     * (complex compensation), maintaining numerical stability. Full
     * recomputation from residuals every kahan_refresh_interval_-th step
     * prevents long-term error drift accumulation.
     *
     * @param gamma Step size taken along equiangular direction (real).
     * @param a Projection vector where a[i] = X^H_{inactives[i]} * u from compute_step_size().
     */
    virtual void update_correlations(double gamma, const Eigen::Ref<const Eigen::VectorXcd>& a);

    /**
     * @brief Attempt to update the active set by adding new variables and performing Cholesky
     * updates.
     *
     * @details For each candidate, tries a Hermitian Cholesky rank-1 update and
     *          accepts on rank increase, or flags the column as dropped
     *          (collinear) otherwise. Updates actives, dropped indices, and the
     *          active-dummy counter.
     *
     * @param new_vars Candidate indices for addition.
     *
     * @return Vector of actions for this step: positive index = accepted,
     *         negative = dropped.
     */
    std::vector<int> update_active_set(const std::vector<std::size_t>& new_vars);

    /**
     * @brief Advance the running solution-path coefficients along the
     *        equiangular direction.
     *
     * @details Does NOT record the step snapshot; the caller records it
     * (after any same-step LASSO drops in cycling descendants) via
     * record_beta_step().
     *
     * @param w_A Current equiangular direction weights (for actives,
     *            phases already folded in: w = A_A * G^-1 s).
     * @param gamma Step size to move along direction (real).
     */
    void update_beta_path(const Eigen::Ref<const Eigen::VectorXcd>& w_A, double gamma);

    /**
     * @brief Construct the complex phase vector s_k = c_k / |c_k| for the
     *        current active set correlations (complex signum; Algorithm 2,
     *        step 2.3). Recomputed from the CURRENT correlations each step,
     *        matching the ctlars R reference.
     *
     * @return Eigen complex vector of size |active set| with unit-modulus entries.
     */
    Eigen::VectorXcd phase_vector() const;

    /**
     * @brief Compute the CT-LARS equiangular direction weights for the
     *        current actives/phases.
     *
     * @details w = A_A * G^-1 s via two triangular solves with the Cholesky
     * factor of the UNSIGNED Hermitian Gram (G = R^H R), where
     * A_A = 1 / sqrt(Re(s^H G^-1 s)). Sets A_A_ as a side effect.
     *
     * @param phase Phase vector over actives (unit modulus).
     *
     * @return Complex direction weights in active set space.
     */
    Eigen::VectorXcd equiangular_direction(const Eigen::Ref<const Eigen::VectorXcd>& phase);

    /**
     * @brief Compute the equiangular predictor vector for current actives.
     *
     * @param w_A Direction weights for actives.
     *
     * @return Combined predictor vector u = X_A w_A.
     */
    virtual Eigen::VectorXcd equiangular_vector(const Eigen::Ref<const Eigen::VectorXcd>& w_A) const;

    /**
     * @brief Compute maximal feasible step size along the equiangular direction.
     *
     * @details Solves the complex equi-correlation condition
     * |c_j - gamma * a_j| = C_max - gamma * A_A per inactive j via the real
     * quadratic (Graff et al., Algorithm 2, step 2.6):
     *   A = |a_j|^2 - A_A^2 + tol,
     *   B = -2 (Re(conj(a_j) c_j) - C_max * A_A),
     *   C = |c_j|^2 - C_max^2,
     *   D = max(B^2 - 4AC + tol, 1e-2 * tol)   [flooring guard from R],
     * keeping the smallest positive root over all inactives.
     *
     * @param Cmax Current maximal correlation modulus (step size scaling).
     * @param u Equiangular predictor combination.
     *
     * @return Pair of {gamma, projection_vector} where projection[i] =
     *         X^H_{inactives[i]} u. Maximum safe increment (gamma).
     */
    virtual std::pair<double, Eigen::VectorXcd> compute_step_size(
        double Cmax,
        const Eigen::Ref<const Eigen::VectorXcd>& u) const;

    // ============================================================================
    // Shared LASSO-style drop machinery (used by cycling descendants:
    // CT-LASSO, CT-ENET, CT-IENET; CT-LARS itself never calls it)
    // ============================================================================

    /**
     * @brief Compute the minimum positive step size to a coefficient
     *        "zero crossing" (LASSO modification of the LARS step),
     *        complex modulus-minimum rule.
     *
     * @details Along the coefficient ray beta_i + gamma * w_i (gamma real),
     * a complex coefficient generically never hits zero exactly. The complex
     * drop rule (decided 2026-08-15; no complex reference exists — the
     * LARS4DMD companion code has no drop machinery) drops at the
     * modulus-minimizing step
     *   z_i = -Re(conj(w_i) beta_i) / |w_i|^2,
     * the path's closest approach to the origin, which minimizes the
     * discontinuity introduced by zeroing the coefficient. For real data
     * this reduces EXACTLY to the real reference's zero crossing -beta/w.
     *
     * @param gamhat Step size from the LARS entry logic.
     * @param drops  Output: marks active variables dropping at the returned
     *               step size (size = |actives_|).
     * @param w_A    Equiangular direction weights for the active set.
     *
     * @return Smallest positive modulus-minimum step size, or gamhat if no
     *         active coefficient reaches its minimum before the next entry.
     */
    double compute_gamma_sign_change(double gamhat,
                                  std::vector<bool>& drops,
                                  const Eigen::Ref<const Eigen::VectorXcd>& w_A) const;

    /**
     * @brief Remove drop-marked variables from the active set.
     *
     * @details Processes drops in reverse index order: downdates the
     * Hermitian Cholesky factor, zeroes the running coefficient (before the
     * caller's record_beta_step(), so the recorded snapshot omits the dropped
     * variable), records a negative action, re-adds the variable to
     * inactives_ (cycling re-entry), refreshes its correlation via
     * refresh_dropped_correlation(), and updates the dummy and removal
     * counters. Deliberately does NOT touch any_dropped_ /
     * dropped_indices_ — those carry collinearity-rejection semantics.
     *
     * @param drops Boolean vector marking which active variables to drop.
     */
    void process_lasso_drops(std::vector<bool>& drops);

    /**
     * @brief Cap a recovery-step gamma at the earliest GENUINE catch-up
     * of the excluded (just-dropped) variables.
     *
     * @details The excluded variables cannot be ADDED during the recovery
     * step, but they must still BOUND it: on near-tie data a dropped
     * variable can genuinely overtake the decaying active level mid-step,
     * and overshooting past that point makes the next entry lambda jump
     * upward (non-monotone path). Roots below
     * floor_rel * (Cmax / A_A) are the scale-invariant fp-noise band of
     * the just-dropped variable's gamma = 0 crossing and are ignored.
     *
     * @param gamma Step size from the (excluded-free) entry computation.
     * @param Cmax Current active correlation level.
     * @param ac Per-excluded-variable (a_v, c_v) pairs: projection onto
     *           the equiangular vector and current correlation, both in
     *           the solver's modified-correlation convention.
     * @param floor_rel Relative root floor (default 1e-6).
     *
     * @return min(gamma, earliest genuine excluded catch-up).
     */
    double cap_gamma_by_excluded(
        double gamma, double Cmax,
        const std::vector<std::pair<Scalar, Scalar>>& ac,
        double floor_rel = 1e-6) const;

    /**
     * @brief Refresh correlations_ for a variable removed from the active set
     * so it can compete for re-entry (its entry is stale from activation time).
     *
     * @details Default: plain Hermitian correlation with the current residual
     * plus a Kahan-compensation reset (mandatory — the incremental stream
     * would otherwise apply a stale compensation to the fresh value).
     * Penalized descendants (CT-ENET, CT-IENET) override with their
     * augmented formulas.
     */
    virtual void refresh_dropped_correlation(std::size_t dropped_var);

    /**
     * @brief Hook invoked by process_lasso_drops() with the value of the
     * coefficient about to be zeroed (BEFORE remove_running_beta).
     *
     * @details The complex modulus-minimum drop zeroes a coefficient of
     * generically NONZERO modulus; the residual keeps the phantom
     * contribution (matching the reference, which never adjusts r_ on
     * drops — a no-op in real arithmetic where drops occur at exact
     * zeros). Descendants maintaining state derived from the running
     * coefficients (CT-IENET's group sums) override this to keep their
     * derived state consistent with the residual convention. Default:
     * no-op.
     */
    virtual void on_coefficient_dropped(std::size_t /*dropped_var*/,
                                      const Scalar& /*value*/) {}
};

// ===================================================================================

} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */


#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LARS_HPP */
