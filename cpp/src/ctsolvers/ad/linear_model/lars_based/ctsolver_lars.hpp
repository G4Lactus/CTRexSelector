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
 * Architecture: mirrors the real-valued TSolverLARS of the TRexSelector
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
 * - Step size from the closed-form complex quadratic (Algorithm 2, step 2.6):
 *   the first joining time of an inactive column, 0 at a tie, and at most the
 *   full least-squares step.
 *
 * Behavioral parity with the ctlars R reference:
 * - Exactly one variable joins the active set per step.
 * - Dummy-count termination: stop when num_active_dummies_ >= T_stop.
 * - No drop step (pure additive LARS), no lambda
 *   path storage beyond the per-step C_max sequence.
 *
 * No LASSO modification: on complex data the exact LASSO path is curved
 * between two knots, and a straight LARS segment does not bring a complex
 * coefficient to zero. A variable that entered stays active, here and in
 * the solvers derived from this class.
 *
 * Complex phase bookkeeping: phase_vector() reads correlations_(actives_[i]),
 * which keep their activation values, because update_correlations() touches
 * inactive entries only. That is enough: a step lowers the modulus of an
 * active correlation and does not turn its phase. The real-valued reference
 * stores the entry-time signs in a vector Sign_ instead.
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
     *  (A_A = 1 / sqrt(Re(s^H G^-1 s)), real). Not serialized: every step sets it before it is read. */
    double A_A_{};

    /** @brief Kahan summation refresh interval (steps before full recomputation). */
    std::size_t kahan_refresh_interval_{20};

    /** @brief Number of group rows at the end of the system, read by active_system_is_full(). The wrapper
     *  CTIENETAug sets it on its inner solver, also after a load, because it is not serialized. It is 0 in every
     *  other solver. */
    Eigen::Index num_group_rows_{0};

    /** @brief Data constructor for a derived or an inner solver: the public one without the progress header.
     *  @p tag (empty: the type of the solver) stands in front of the texts from the preprocessing on, because a
     *  derived class that is not built yet cannot name itself. A reader leaves out the columns of
     *  @p preset_dropped (unified indices) from the start: they are no candidates, and the limits count without
     *  them. A writer finds its own drops and ignores it. */
    CTSolverLARS(Eigen::Map<Eigen::MatrixXcd>& X,
                 Eigen::Map<Eigen::MatrixXcd>& D,
                 Eigen::Map<Eigen::VectorXcd>& y,
                 const CTSolverOptions& options,
                 std::string tag,
                 std::vector<std::size_t> preset_dropped = {});

    /** @brief Returns whether the loaded state is the one of a reader on a system of @p rows rows, @p p
     *  predictors and @p L dummies: the sizes agree, and every index lies below p + L. */
    [[nodiscard]] bool fits_system(std::size_t p, std::size_t L, Eigen::Index rows) const noexcept;

    // The solvers by row augmentation build their inner solver, check a loaded one and read its path
    friend class CTSolverENETAug;
    friend class CTSolverIENETAug;

public:

    // ============================================================================
    // Constructor/Destructor
    // ============================================================================

    /** @brief Constructs a CT-LARS solver on the data. X and D are not copied: a writer (normalize or intercept)
     *  changes them in place and drops a column without variation: a zero column, and with intercept a
     *  constant one. */
    CTSolverLARS(Eigen::Map<Eigen::MatrixXcd>& X,
                 Eigen::Map<Eigen::MatrixXcd>& D,
                 Eigen::Map<Eigen::VectorXcd>& y,
                 const CTSolverOptions& options = CTSolverOptions());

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
     * @param early_stop If true, stop when num_active_dummies_ >= T_stop.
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
     * @note It acts from the next step on. Typical range: 10 - 50. Virtual: CT-ENET reads no interval and
     *       refuses every one.
     *
     * @throws std::invalid_argument if @p interval is 0 (the interval stays unchanged).
     */
    virtual void set_kahan_refresh_interval(std::size_t interval);

    /**
     * @brief Get current Kahan summation refresh interval.
     */
    std::size_t get_kahan_refresh_interval() const noexcept { return kahan_refresh_interval_; }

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
            CEREAL_NVP(kahan_refresh_interval_)
        );
    }

    /**
     * @brief Save the current CTLARS solver/model state to file (binary serialization).
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * For oarchive(*this), cereal resolves the serialize template based on the static
     * type of *this at the call site — not the runtime type.
     *
     * @param filename Path to output file.
     */
    virtual void save(const std::string& filename) const;

    /**
     * @brief Load CTLARS solver state from file (binary serialization).
     *
     * @details X and D have to hold the values that they had at save(). A solver with normalize or intercept
     * standardized them in place, so it needs the standardized columns. Another standardized matrix is not detected,
     * and a solver with both flags off checks nothing.
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized CTSolverLARS object connected to X and D.
     *
     * @throws std::invalid_argument if the solver standardized its columns and those of X or D are not standardized,
     * or if a dimension differs.
     * @throws std::runtime_error if the file cannot be opened or is refused.
     */
    static CTSolverLARS load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXcd>& X,
                              Eigen::Map<Eigen::MatrixXcd>& D);

protected:

    // ============================================================================
    // Internal CT-LARS math helpers
    // ============================================================================

    /** @brief Returns whether the active system is full: the independent active columns are as many as the rank
     *  that their rows allow, effective_n_ less the group rows (num_group_rows_) that are zero in every active
     *  column. They fit the response exactly, and the path ends with that full step. The answer follows from the
     *  active set alone, so it holds across calls and after a load. CT-ENET reads max_actives_ instead: its
     *  system is never full at lambda2 > 0, and at lambda2 = 0 max_actives_ is this count. */
    [[nodiscard]] virtual bool active_system_is_full() const;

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
    void update_correlations(double gamma, const Eigen::Ref<const Eigen::VectorXcd>& a);

    /**
     * @brief Attempt to update the active set by adding new variables and performing Cholesky
     * updates.
     *
     * @details For each candidate, tries a Hermitian Cholesky rank-1 update and
     *          accepts on rank increase, or flags the column as dropped
     *          (collinear) otherwise. Updates actives, inactives, dropped
     *          indices, and the active-dummy counter.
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
     * @details Does NOT record the step snapshot; the caller records it via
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
     *        step 2.3). The correlations of active columns keep their
     *        activation values, whose phases hold for the whole path.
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
    Eigen::VectorXcd equiangular_vector(const Eigen::Ref<const Eigen::VectorXcd>& w_A) const;

    /**
     * @brief Compute maximal feasible step size along the equiangular direction.
     *
     * @details Solves the complex equi-correlation condition
     * |c_j - gamma * a_j| = C_max - gamma * A_A per inactive j (Graff et al.,
     * Algorithm 2, step 2.6) with CTSolverBase::joining_fraction() and keeps
     * the smallest joining time over all inactives. A tied column gives the
     * step the length 0. The step is capped at the full least-squares step
     * C_max / A_A, which is also the step that fills the active system. A
     * full step that leaves no correlation is taken as well: nothing is left
     * to fit, see level_after_full_step(). The tolerance of the options is
     * read by that check alone.
     *
     * @param Cmax Current maximal correlation modulus (step size scaling).
     * @param u Equiangular predictor combination.
     * @param fits_response Set to whether the step is the full step and fits the response.
     *
     * @return Pair of {gamma, projection_vector} where projection[i] =
     *         X^H_{inactives[i]} u. Maximum safe increment (gamma).
     */
    std::pair<double, Eigen::VectorXcd> compute_step_size(
        double Cmax,
        const Eigen::Ref<const Eigen::VectorXcd>& u,
        bool& fits_response) const;

    /** @brief Returns the level that the full step would leave: the largest correlation modulus of an inactive
     *  column with r - (C_max / A_A) u, which is projected off the active columns once more. That removes what
     *  rounding left of it in their span, so at an exact fit the level is zero within a few eps of the first
     *  level, for columns correlated up to about 1 - 1e-5. One pass over the design: the caller asks it only
     *  behind level_may_be_zero(). */
    [[nodiscard]] double level_after_full_step(double Cmax, const Eigen::Ref<const Eigen::VectorXcd>& u) const;

    /** @brief Stores zero as the correlation of every inactive column after a full step that fits the response:
     *  the check found nothing left to fit, and path_at_its_end() ends the path at the next question, also in a
     *  later call and after a load. Coefficients and residual stay those of the full step. */
    void clear_inactive_correlations();

};

// ===================================================================================

} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */


#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LARS_HPP */
