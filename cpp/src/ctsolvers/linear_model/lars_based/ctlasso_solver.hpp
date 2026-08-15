// ===================================================================================
// ctlasso_solver.hpp
// ===================================================================================
#ifndef CTSOLVERS_LINEAR_MODEL_LARS_BASED_CTLASSO_SOLVER_HPP
#define CTSOLVERS_LINEAR_MODEL_LARS_BASED_CTLASSO_SOLVER_HPP
// ===================================================================================
/**
 * @file ctlasso_solver.hpp
 *
 * @brief Header file for the Complex Terminating LASSO (CT-LASSO) solver
 * class, extending the CT-LARS solver.
 *
 * @details Implements CT-LASSO regression by extending CT-LARS with the
 * variable-removal logic of the real-valued TLASSO_Solver reference:
 * - Monitors the active coefficients during each CT-LARS step
 * - Removes variables at the complex modulus-minimum "zero crossing"
 *   (see CTLARS_Solver::computeGammaSignChange; the complex drop rule
 *   z_i = -Re(conj(w_i) beta_i)/|w_i|^2 reduces exactly to the reference
 *   real zero crossing -beta/w for real data)
 * - Performs Hermitian Cholesky downdates via Givens rotations
 * - Supports variable cycling (add -> remove -> re-add sequences)
 * - Tracks dummy variables and supports T_stop early termination
 *
 * Algorithm overview:
 * 1. Perform a standard CT-LARS step (add the max-|corr| variable; exactly
 *    ONE variable joins per step, ctlars-R convention)
 * 2. Compute two step sizes:
 *    - gamma_lars: CT-LARS step size to the next variable entry
 *    - gamma_sign: distance to the first modulus-minimum drop point
 * 3. Take gamma = min(gamma_lars, gamma_sign)
 * 4. If gamma = gamma_sign: remove all drop-marked variables (Cholesky
 *    downdate, negative actions, re-entry via inactives_)
 * 5. Record the beta snapshot AFTER the drops (dropped coefficients are
 *    exactly zero / absent from the support at this step)
 *
 * Cycling behavior: high cycling ratios (getCyclingRatio() > 0.5) may
 * indicate strong collinearity, numerical instability, or the need for
 * regularization tuning.
 *
 * Deliberate deviation from the real-valued reference: the reference
 * TLASSO admits ALL eps-tied candidates per step; CT-LASSO keeps the
 * CT-LARS one-join-per-step rule (ctlars-R parity). The difference is
 * measure-zero on generic data.
 *
 * REFERENCE-FAITHFUL WART (Fabian's decision, 2026-08-15): at a drop
 * breakpoint the dropped variable's correlation is still exactly at the
 * equicorrelation level, so the NEXT iteration immediately re-adds it
 * (the solver adds a variable every step; R-lars semantics would instead
 * move along the reduced active set first). The re-entered coefficient
 * can then travel against its correlation phase — a non-lasso branch
 * (its zero crossing z = 0 is filtered by z > eps). The real-valued
 * reference TLASSO behaves BIT-IDENTICALLY (verified 2026-08-15 on an
 * AR(1) fixture, and the mechanism explains the reference's own
 * validation divergence from CRAN tlars on drop-heavy data). Kept for
 * reference parity; flagged upstream.
 */
// ===================================================================================

// std includes
#include <string>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/types/base_class.hpp>
#include <cereal/archives/portable_binary.hpp>

// ctsolvers includes
#include <ctsolvers/linear_model/lars_based/ctlars_solver.hpp>

// ===================================================================================

// Embedded into ctrex::ctsolvers::linear_model::lars_based namespace
namespace ctrex::ctsolvers::linear_model::lars_based {

// ===================================================================================

/**
 * @brief Complex Terminating LASSO (CT-LASSO) solver with dummy variable
 * support for FDR control.
 */
class CTLASSO_Solver : public CTLARS_Solver {

public:
    // ==========================================================================
    // Constructors/Destructors
    // ==========================================================================

    /**
     * @brief Construct a new CT-LASSO solver with data and configuration.
     *
     * @param X Original complex design matrix (n x p).
     * @param D Complex dummy design matrix (n x num_dummies).
     * @param y Complex response vector (n).
     * @param normalize If true, X, D, and y are centered and the predictor
     *        columns scaled (standardize semantics of the ctlars R reference).
     * @param intercept If true, the effective sample size is n - 1.
     * @param verbose If true, print status and diagnostics during execution.
     * @param scaling_mode Column-scaling convention. Default ZSCORE.
     */
    CTLASSO_Solver(Eigen::Map<Eigen::MatrixXcd>& X,
                   Eigen::Map<Eigen::MatrixXcd>& D,
                   Eigen::Map<Eigen::VectorXcd>& y,
                   bool normalize = true,
                   bool intercept = false,
                   bool verbose = false,
                   ScalingMode scaling_mode = ScalingMode::ZSCORE)
        : CTLARS_Solver(X, D, y, normalize, intercept, verbose, scaling_mode) {}

    /**
     * @brief Default constructor for serialization or deferred initialization.
     * @note X_ must be set via reconnect() before running any algorithm.
     */
    CTLASSO_Solver() : CTLARS_Solver() {}

    /** @brief Deleted copy constructor. */
    CTLASSO_Solver(const CTLASSO_Solver&) = delete;

    /** @brief Deleted copy assignment operator. */
    CTLASSO_Solver& operator=(const CTLASSO_Solver&) = delete;

    /** @brief Defaulted move constructor. */
    CTLASSO_Solver(CTLASSO_Solver&&) = default;

    /** @brief Deleted move assignment operator. */
    CTLASSO_Solver& operator=(CTLASSO_Solver&&) = delete;

    /** @brief Virtual destructor. */
    ~CTLASSO_Solver() override = default;

    // ==========================================================================
    // Core Algorithm Execution
    // ==========================================================================

    /**
     * @brief Execute the CT-LASSO solution path with modulus-minimum drop
     *        detection and dummy tracking.
     *
     * @param T_stop Number of dummies for early stopping threshold
     *               (0 = full solution path, default).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     *
     * @note Overrides the CT-LARS executeStep() with variable-removal logic.
     */
    void executeStep(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Convert solver type to human-readable string for reporting/logging.
     *
     * @return Static string name.
     */
    std::string solverTypeToString() const override { return "CTLASSO"; }

    // ============================================================================
    // De-/Serialization
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal CT-LASSO solver state except for input
     * matrices (all path/drop state lives in the CT-LARS base).
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<CTLARS_Solver>(this)
        );
    }

    /**
     * @brief Save the current CT-LASSO solver/model state to file (binary
     * serialization).
     *
     * @details Must be class-specifically implemented because Cereal does not
     * use virtual dispatch: oarchive(*this) resolves the serialize template
     * on the static type at the call site.
     *
     * @param filename Path to output file.
     */
    void save(const std::string& filename) const override;

    /**
     * @brief Load CT-LASSO solver state from file (binary serialization).
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized CTLASSO_Solver object connected to X and D.
     */
    static CTLASSO_Solver load(const std::string& filename,
                               Eigen::Map<Eigen::MatrixXcd>& X,
                               Eigen::Map<Eigen::MatrixXcd>& D);
};

// ===================================================================================

} /* End of namespace ctrex::ctsolvers::linear_model::lars_based */

// ===================================================================================
// Cereal polymorphic registration
// ===================================================================================
// Required to serialize a CTLASSO_Solver held through a CTLARS_Solver /
// CTSolver_Base pointer (e.g. the inner solver of the CT-ENET/CT-IENET
// augmentation wrappers). The base relation is registered automatically via
// cereal::base_class in serialize().
#include <cereal/types/polymorphic.hpp>
CEREAL_REGISTER_TYPE(ctrex::ctsolvers::linear_model::lars_based::CTLASSO_Solver)

#endif /* CTSOLVERS_LINEAR_MODEL_LARS_BASED_CTLASSO_SOLVER_HPP */
