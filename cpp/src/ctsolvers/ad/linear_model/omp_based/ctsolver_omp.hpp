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
 * @details Greedy forward selection on the complex field:
 * 1. Select the inactive variable with the maximal correlation modulus
 *    |x_j^H r| (all eps-tied candidates are admitted in one step, unlike
 *    the LARS family's one-join rule — OMP is winner-take-all per step).
 * 2. Optionally randomize statistically exchangeable near-ties
 *    (apply_exchangeable_tie_break; off by default — required under CT-Rex
 *    DA, where greedy winner-take-all otherwise concentrates the
 *    occurrence mass and degenerates the deflation).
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
 * Deliberate deviations from the real-valued TOMP reference (documented):
 * - CT preprocessing semantics: normalize controls centering+scaling
 *   (ctlars-R convention), so the constructor gates preprocess() on
 *   normalize_ only.
 * - The abort path rolls the aborted step back (actions_ popped,
 *   inactives_ rebuilt) so actions_/diagnostics stay aligned — the target
 *   repo's alignment invariant.
 * - No R_ backup in update_active_set (our base update_R never mutates R_).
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

// ===================================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::omp_based namespace
namespace ctrex::ctsolvers::ad::linear_model::omp_based {

// ===================================================================================

/** @brief OMP-family algorithm variants (future: CTGP, CTMP, ...). */
enum class SolverTypeOMPBased : int {
    CTOMP = 0
};

/**
 * @brief Complex Terminating Orthogonal Matching Pursuit (CT-OMP) solver
 * with dummy variable support for FDR control.
 */
class CTSolverOMP : public CTSolverBase {

protected:
    /** @brief Algorithm variant type. */
    SolverTypeOMPBased algo_type_{SolverTypeOMPBased::CTOMP};

    /** @brief Protected constructor for inheritance by future family
     *  members (CTGP, CTMP, ...). */
    explicit CTSolverOMP(SolverTypeOMPBased type);

public:
    // ============================================================================
    // Constructor/Destructor
    // ============================================================================

    /**
     * @brief Construct a CTSolverOMP object using data and configuration.
     *
     * @param X Original complex design matrix (n x p).
     * @param D Complex dummy design matrix (n x num_dummies).
     * @param y Complex response vector (n).
     * @param normalize If true, X, D, and y are centered and the predictor
     *        columns scaled (standardize semantics of the ctlars R
     *        reference).
     * @param intercept If true, the effective sample size is n - 1.
     * @param verbose If true, print status and diagnostics.
     * @param algorithm_type OMP-family variant. Default CTOMP.
     * @param scaling_mode Column-scaling convention. Default ZSCORE.
     */
    CTSolverOMP(Eigen::Map<Eigen::MatrixXcd>& X,
                 Eigen::Map<Eigen::MatrixXcd>& D,
                 Eigen::Map<Eigen::VectorXcd>& y,
                 bool normalize = true,
                 bool intercept = false,
                 bool verbose = false,
                 SolverTypeOMPBased algorithm_type = SolverTypeOMPBased::CTOMP,
                 CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE);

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
     * @brief Compute the CT-OMP selection path with early stopping based
     * on the dummy threshold.
     *
     * @param T_stop Number of dummies for early stopping threshold
     *        (0 = full path, default).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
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
    std::string solver_type_to_string() const override {
        switch (algo_type_) {
            case SolverTypeOMPBased::CTOMP: return "CTOMP";
        }
        return "CTOMP";
    }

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
        // Enum passes through a local int (reinterpret_cast aliasing is
        // UB); the assignment after archive() applies the loaded value and
        // is a no-op round-trip on save.
        int algo_type = static_cast<int>(algo_type_);
        archive(
            cereal::base_class<CTSolverBase>(this),
            cereal::make_nvp("algo_type", algo_type)
        );
        algo_type_ = static_cast<SolverTypeOMPBased>(algo_type);
    }

    /**
     * @brief Save the current CT-OMP solver/model state to file (binary
     * serialization).
     */
    virtual void save(const std::string& filename) const;

    /**
     * @brief Load CT-OMP solver state from file (binary serialization).
     */
    static CTSolverOMP load(const std::string& filename,
                             Eigen::Map<Eigen::MatrixXcd>& X,
                             Eigen::Map<Eigen::MatrixXcd>& D);

protected:
    // ============================================================================
    // Internal CT-OMP math helpers
    // ============================================================================

    /**
     * @brief Refresh the inactive correlations from the exact residual
     * (c_j = x_j^H r). Virtual for future greedy family members.
     */
    virtual void update_correlations();

    /**
     * @brief Attempt to update the active set by adding new variables and
     * performing Hermitian Cholesky rank-1 updates; collinear candidates
     * are rejected (dropped_indices_).
     */
    virtual std::vector<int> update_active_set(
        const std::vector<std::size_t>& new_vars);

    /**
     * @brief Full complex least-squares refit on the active set: solve
     * (X_A^H X_A) beta = X_A^H y via R^H (R beta) = b, then store the
     * support wholesale (set_running_beta) and snapshot the step.
     */
    virtual void update_beta_path();

    /**
     * @brief Exact residual recomputation r = y - X_A beta_A (plain
     * product — the model is y_hat = X beta, no conjugation).
     */
    virtual void update_residuals();
};

// ===================================================================================

} /* End of namespace ctrex::ctsolvers::ad::linear_model::omp_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_OMP_BASED_CTSOLVER_OMP_HPP */
