// ===================================================================================
// ctsolver_lasso.hpp
// ===================================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LASSO_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LASSO_HPP
// ===================================================================================
/**
 * @file ctsolver_lasso.hpp
 *
 * @brief Header file for the Complex Terminating LASSO (CT-LASSO) solver
 * class, extending the CT-LARS solver.
 *
 * @details Implements CT-LASSO regression by extending CT-LARS with the
 * variable-removal logic of the real-valued TLASSO_Solver reference:
 * - Monitors the active coefficients during each CT-LARS step
 * - Removes variables at the complex modulus-minimum "zero crossing"
 *   (see CTSolverLARS::compute_gamma_sign_change; the complex drop rule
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
 * Cycling behavior: high cycling ratios (get_cycling_ratio() > 0.5) may
 * indicate strong collinearity, numerical instability, or the need for
 * regularization tuning.
 *
 * Deliberate deviation from the real-valued reference: the reference
 * TLASSO admits ALL eps-tied candidates per step; CT-LASSO keeps the
 * CT-LARS one-join-per-step rule (ctlars-R parity). The difference is
 * measure-zero on generic data.
 *
 * DROP-RECOVERY SEMANTICS (adopted 2026-08-15 together with the upstream
 * fix, TRexSelector-beyond ffcfd62): a drop ends the breakpoint — the
 * next step adds NO variable and moves along the REDUCED active set
 * until an inactive genuinely catches up (R-lars / CRAN-tlars
 * semantics). This replaces the earlier reference-faithful behavior in
 * which the just-dropped variable (still exactly at the equicorrelation
 * level) was re-added immediately and rode a non-lasso branch. On
 * real-degenerate data the path now satisfies the LASSO KKT conditions
 * strictly (see test_ctsolvers_real_degeneration.cpp — no exemptions).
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
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lars.hpp>

// ===================================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ===================================================================================

/**
 * @brief Complex Terminating LASSO (CT-LASSO) solver with dummy variable
 * support for FDR control.
 */
class CTSolverLASSO : public CTSolverLARS {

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
    CTSolverLASSO(Eigen::Map<Eigen::MatrixXcd>& X,
                   Eigen::Map<Eigen::MatrixXcd>& D,
                   Eigen::Map<Eigen::VectorXcd>& y,
                   bool normalize = true,
                   bool intercept = false,
                   bool verbose = false,
                   CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE)
        : CTSolverLARS(X, D, y, normalize, intercept, verbose, scaling_mode) {}

    /**
     * @brief Default constructor for serialization or deferred initialization.
     * @note X_ must be set via reconnect() before running any algorithm.
     */
    CTSolverLASSO() : CTSolverLARS() {}

    /** @brief Deleted copy constructor. */
    CTSolverLASSO(const CTSolverLASSO&) = delete;

    /** @brief Deleted copy assignment operator. */
    CTSolverLASSO& operator=(const CTSolverLASSO&) = delete;

    /** @brief Defaulted move constructor. */
    CTSolverLASSO(CTSolverLASSO&&) = default;

    /** @brief Deleted move assignment operator. */
    CTSolverLASSO& operator=(CTSolverLASSO&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverLASSO() override = default;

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
     * @note Overrides the CT-LARS execute_step() with variable-removal logic.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Convert solver type to human-readable string for reporting/logging.
     *
     * @return Static string name.
     */
    std::string solver_type_to_string() const override { return "CTLASSO"; }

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
            cereal::base_class<CTSolverLARS>(this)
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
     * @return Deserialized CTSolverLASSO object connected to X and D.
     */
    static CTSolverLASSO load(const std::string& filename,
                               Eigen::Map<Eigen::MatrixXcd>& X,
                               Eigen::Map<Eigen::MatrixXcd>& D);
};

// ===================================================================================

} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

// ===================================================================================
// Cereal polymorphic registration
// ===================================================================================
// Required to serialize a CTSolverLASSO held through a CTSolverLARS /
// CTSolverBase pointer (e.g. the inner solver of the CT-ENET/CT-IENET
// augmentation wrappers). The base relation is registered automatically via
// cereal::base_class in serialize().
#include <cereal/types/polymorphic.hpp>
CEREAL_REGISTER_TYPE(ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverLASSO)

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_LASSO_HPP */
