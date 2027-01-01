// ===================================================================================
// ctsolver_omp.hpp
// ===================================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_OMP_BASED_CTSOLVER_OMP_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_OMP_BASED_CTSOLVER_OMP_HPP
// ===================================================================================
/**
 * @file ctsolver_omp.hpp
 *
 * @brief Complex Terminating Orthogonal Matching Pursuit (CT-OMP) solver.
 *
 * @details A step-wise solver on the complex field. It has no continuous path, because every step
 * orthogonalizes: the coefficients are refit by least squares, and the residual is orthogonal to the
 * active columns. It can be stopped after any step, and the dummy count T_stop does so.
 * 1. The inactive column with the largest correlation modulus |x_j^H r| joins. Columns tied with it
 *    within the tolerance join in the same step.
 * 2. Optionally randomize statistically exchangeable near-ties
 *    (apply_exchangeable_tie_break; off by default in a solver, and on by
 *    default in T-Rex+DA, where greedy winner-take-all otherwise concentrates
 *    the occurrence mass and degenerates the deflation).
 * 3. Full complex least-squares refit on the active set via the Hermitian
 *    Cholesky factor (two triangular solves); the coefficients are fully
 *    complex with meaningful phase — no phase alignment is involved
 *    anywhere (selection by modulus, refit exact LS).
 * 4. Exact residual recomputation r = y - X_A beta_A each step — no
 *    incremental correlation drift, hence no Kahan machinery.
 *
 * Dummy tracking and T_stop early stopping follow the shared base
 * conventions; a multi-add step admits tied dummies only up to the
 * remaining budget (prune_tied_dummies).
 *
 * Deliberate deviation from the real-valued TOMP reference: no R_ backup in
 * update_active_set (the base update_R never mutates R_).
 */
// ===================================================================================

// std includes
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// Cereal includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/base_class.hpp>

// CTSolver Base class include
#include <ctsolvers/ad/ctsolver_base.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::omp_based namespace
namespace ctrex::ctsolvers::ad::linear_model::omp_based {

// ===================================================================================

/**
 * @brief Complex Terminating Orthogonal Matching Pursuit (CT-OMP) solver
 * with dummy variable support for FDR control.
 */
class CTSolverOMP : public CTSolverBase {

public:
    // ============================================================================
    // Constructor/Destructor
    // ============================================================================

    /** @brief Constructs a CT-OMP solver on the data. X and D are not copied: a writer (normalize or intercept)
     *  changes them in place and drops a column without variation: a zero column, and with intercept a
     *  constant one. */
    CTSolverOMP(Eigen::Map<ct::MatrixXcd>& X,
                Eigen::Map<ct::MatrixXcd>& D,
                Eigen::Map<ct::VectorXcd>& y,
                const CTSolverOptions& options = CTSolverOptions());

    /**
     * @brief Default constructor for serialization or deferred
     * initialization.
     */
    CTSolverOMP();

    /** @brief Virtual destructor. */
    ~CTSolverOMP() override = default;

    /** @brief Deleted copy constructor. */
    CTSolverOMP(const CTSolverOMP&) = delete;

    /** @brief Deleted copy assignment operator. */
    CTSolverOMP& operator=(const CTSolverOMP&) = delete;

    /** @brief Defaulted move constructor. */
    CTSolverOMP(CTSolverOMP&&) = default;

    /** @brief Deleted move assignment operator. */
    CTSolverOMP& operator=(CTSolverOMP&&) = delete;

    // ============================================================================
    // Main Algorithm (Overrides Pure Virtual)
    // ============================================================================

    /**
     * @brief Runs the steps of CT-OMP until T_stop dummies are active.
     *
     * @param T_stop Number of dummies that stops the run. With 0 (default) it
     *        goes on until the active set is full, no column is left or the
     *        largest correlation is zero.
     * @param early_stop If true, stop when num_active_dummies_ >= T_stop.
     *
     * @note Warm starts are supported: correlations are refreshed at the
     * end of every step, so a resumed run continues exactly where the
     * previous call stopped (the refit overwrites the running coefficients
     * wholesale each step).
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Convert solver type to human-readable string.
     */
    std::string solver_type_to_string() const override { return "CTOMP"; }

    // ============================================================================
    // De-/Serialization
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal model and path state except for input
     * matrices.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(cereal::base_class<CTSolverBase>(this));
    }

    /**
     * @brief Save the current CT-OMP solver/model state to file (binary
     * serialization).
     */
    void save(const std::string& filename) const;

    /**
     * @brief Load CT-OMP solver state from file (binary serialization).
     *
     * @details X and D have to hold the values that they had at save(). A solver with normalize or intercept
     * standardized them in place, so it needs the standardized columns. Another standardized matrix is not detected,
     * and a solver with both flags off checks nothing.
     *
     * @throws std::invalid_argument if the solver standardized its columns and those of X or D are not standardized,
     * or if a dimension differs.
     * @throws std::runtime_error if the file cannot be opened or is refused.
     */
    static CTSolverOMP load(const std::string& filename,
                             Eigen::Map<ct::MatrixXcd>& X,
                             Eigen::Map<ct::MatrixXcd>& D);

protected:
    // ============================================================================
    // Internal CT-OMP math helpers
    // ============================================================================

    /**
     * @brief Refresh the inactive correlations from the exact residual
     * (c_j = x_j^H r).
     */
    void update_correlations();

    /**
     * @brief Attempt to update the active set by adding new variables and
     * performing Hermitian Cholesky rank-1 updates; collinear candidates
     * are rejected (dropped_indices_).
     */
    std::vector<int> update_active_set(
        const std::vector<std::size_t>& new_vars);

    /**
     * @brief Full complex least-squares refit on the active set: solve
     * (X_A^H X_A) beta = X_A^H y via R^H (R beta) = b, then store the
     * support wholesale (set_running_beta) and snapshot the step.
     */
    void update_beta_path();

    /**
     * @brief Exact residual recomputation r = y - X_A beta_A (plain
     * product — the model is y_hat = X beta, no conjugation).
     */
    void update_residuals();
};

// ===================================================================================

} /* End of namespace ctrex::ctsolvers::ad::linear_model::omp_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_OMP_BASED_CTSOLVER_OMP_HPP */
