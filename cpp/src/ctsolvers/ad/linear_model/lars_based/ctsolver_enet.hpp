// ============================================================================
// ctsolver_enet.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_HPP
// ============================================================================
/**
 * @file ctsolver_enet.hpp
 *
 * @brief Complex Terminating Elastic Net (CT-ENET) solver via the
 * CT-LARS-EN algorithm with L2-modified Hermitian Cholesky updates and
 * dummy variables.
 *
 * @details Native Gram-modification elastic net, port of the real-valued
 * TSolverENET reference (Zou & Hastie 2005 LARS-EN):
 *  - Dummy variable augmentation for FDR-controlled variable selection,
 *    early stopping when T_stop dummies enter the active set
 *  - L1 penalty (LASSO): variable removal via the complex modulus-minimum
 *    drop rule (shared CT-LARS drop machinery)
 *  - L2 penalty (ridge): Hermitian Gram modification
 *    G_A -> (X_A^H X_A + lambda2 I) / (1 + lambda2)
 *  - When lambda2 = 0, reduces exactly to CT-LASSO
 *
 * The algorithm is equivalent to CT-LASSO on the implicitly augmented
 * columns x~_j = [d2 * x_j ; d1 * d2 * e_j] with d1 = sqrt(lambda2),
 * d2 = 1/sqrt(1 + lambda2) and REAL penalty basis vectors e_j — which
 * fixes every conjugate below: correlations gain a d1 * r_coef(j) term
 * with NO conjugation (the penalty rows are real), the Gram cross terms
 * carry no lambda2 off-diagonal contribution, and the diagonal gains
 * +lambda2.
 *
 * @note get_residuals() returns the AUGMENTED residual vector of length
 * n + p_total (observation part first, penalty part after), not the
 * n-vector returned by the sibling solvers.
 *
 * @note lambda path convention differs from CT-LARS/CT-LASSO: lambda_
 * holds the initial penalty plus one entry per step (size steps + 1),
 * decreasing by |gamma * A_A| per step (R enet convention).
 *
 * References:
 *  - Zou & Hastie (2005), "Regularization and variable selection via the
 *    elastic net"
 */
// ============================================================================

// std includes
#include <string>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/base_class.hpp>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lars.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Complex Terminating Elastic Net (CT-ENET) solver via CT-LARS-EN
 * with L1 + L2 (ridge) regularization and dummy variables.
 */
class CTSolverENET : public CTSolverLARS {

protected:
    // ============================================================================
    // Elastic Net specific state variables
    // ============================================================================
    double lambda2_{0.0}; ///< L2 regularization parameter
    double d1_{0.0};      ///< Derived parameter: sqrt(lambda2)
    double d2_{0.0};      ///< Derived parameter: 1 / sqrt(1 + lambda2)
    double l1_norm_{0.0};  ///< L1 norm (sum of moduli) of active coefficients, /d2

public:
    // ============================================================================
    // Constructors / Destructors
    // ============================================================================

    /**
     * @brief Construct a new CT-ENET solver with data and configuration.
     *
     * @param X         Complex predictor matrix (n x p).
     * @param D         Complex dummy matrix (n x num_dummies).
     * @param y         Complex response vector (size n).
     * @param lambda2   Ridge (L2) regularization parameter (>= 0).
     * @param normalize If true, X, D, and y are centered and the predictor
     *        columns scaled (standardize semantics of the ctlars R reference).
     * @param intercept If true, the effective sample size is n - 1.
     * @param verbose   If true, print detailed status. Default false.
     * @param scaling_mode Column-scaling convention. Default ZSCORE.
     */
    CTSolverENET(Eigen::Map<Eigen::MatrixXcd>& X,
                  Eigen::Map<Eigen::MatrixXcd>& D,
                  Eigen::Map<Eigen::VectorXcd>& y,
                  double lambda2,
                  bool normalize = true,
                  bool intercept = false,
                  bool verbose = false,
                  CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE);

    /**
     * @brief Default constructor for Cereal deserialization.
     */
    CTSolverENET() : CTSolverLARS() {}

    /** @brief Deleted copy constructor. */
    CTSolverENET(const CTSolverENET&) = delete;

    /** @brief Deleted copy assignment. */
    CTSolverENET& operator=(const CTSolverENET&) = delete;

    /** @brief Default move constructor. */
    CTSolverENET(CTSolverENET&&) = default;

    /** @brief Deleted move assignment. */
    CTSolverENET& operator=(CTSolverENET&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverENET() override = default;

    // ============================================================================
    // Core Algorithm Execution
    // ============================================================================

    /**
     * @brief Execute the CT-ENET solution path.
     *
     * @param T_stop     Number of dummies for early stopping threshold
     *                   (0 = full path).
     * @param early_stop If true, stop when num_active_dummies_ >= T_stop.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Convert solver type to human-readable string.
     */
    std::string solver_type_to_string() const override { return "CTENET"; }

    // ============================================================================
    // Output & Accessors
    // ============================================================================

    /**
     * @brief Compute Mallows' Cp for each step of the solution path
     * (R enet convention: residual variance from the final RSS with the
     * full p_total in the denominator; NaN when undefined).
     */
    std::vector<double> get_cp() const override;

    // The override above would hide get_cp(double sigma_hat_sq) of the base class
    using CTSolverBase::get_cp;

    /**
     * @brief Get EN-corrected coefficient vector at a given path step
     * (naive elastic net: beta_pure = beta_aug / d2, then de-normalized).
     *
     * @param step Path step index (-1 = last step).
     *
     * @throws std::out_of_range for a step outside [0, steps] other than -1, std::logic_error without a path.
     */
    Eigen::VectorXcd get_beta(int step = -1) const override;

    /**
     * @brief Get the sparse EN-corrected coefficient path (division by d2
     * applied BEFORE de-normalization via the pre_divisor seam).
     */
    SparseBetaPath get_beta_path() const override;

    /**
     * @brief Get elastic net mixing parameter
     * alpha = lambda1 / (lambda1 + lambda2).
     *
     * @return Mixing parameter in [0, 1], or 1.0 if no regularization.
     */
    double get_alpha() const;

    /** @brief Get the running L1 norm (sum of moduli) of the active
     *  coefficients on the original scale (already divided by d2). */
    double get_l1_norm() const noexcept { return l1_norm_; }

    // ============================================================================
    // Serialization & State Management
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal CT-ENET solver state except input
     * matrices.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<CTSolverLARS>(this),
            CEREAL_NVP(lambda2_),
            CEREAL_NVP(d1_),
            CEREAL_NVP(d2_),
            CEREAL_NVP(l1_norm_)
        );
    }

    /**
     * @brief Save solver state to file (binary serialization).
     */
    void save(const std::string& filename) const override;

    /**
     * @brief Load solver state from file and reconnect to data matrices.
     */
    static CTSolverENET load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXcd>& X,
                              Eigen::Map<Eigen::MatrixXcd>& D);

    /**
     * @brief Reconnect solver to data matrices after deserialization
     * (validates the augmented residual dimension n + p_total).
     */
    void reconnect(Eigen::Map<Eigen::MatrixXcd>& X,
                   Eigen::Map<Eigen::MatrixXcd>& D) override;

protected:
    // ============================================================================
    // EN-specific Cholesky & Correlation Updates
    // ============================================================================

    /**
     * @brief Full recompute of the inactive correlations with the
     * EN-specific formula over the augmented residual:
     * C_j = (x_j^H r_obs + d1 * r_coef(j)) * d2 (no conjugate on r_coef —
     * the penalty basis is real). Kahan compensations of the refreshed
     * entries are zeroed.
     */
    void update_correlations_enet();

    /**
     * @brief Hermitian Cholesky rank-1 update with the EN Gram
     * modification: diagonal (|x_new|^2 + lambda2)/(1 + lambda2), cross
     * terms x_k^H x_new / (1 + lambda2) (no lambda2 off-diagonal).
     */
    Eigen::MatrixXcd update_R(const Eigen::Ref<const Eigen::VectorXcd>& xnew,
                             double eps) override;

    /**
     * @brief Refresh the correlation of a dropped variable with the
     * EN-specific augmented-residual formula (overrides the plain-residual
     * default used by CT-LASSO).
     */
    void refresh_dropped_correlation(std::size_t dropped_var) override;

private:
    // ============================================================================
    // EN-specific Internal Helpers
    // ============================================================================

    /**
     * @brief Returns @p X after checking the CT-ENET arguments. Static, so it runs in the
     * base-initializer, before the CT-LARS base constructor preprocesses X and D in place.
     * @throws std::invalid_argument if lambda2 is negative or NaN.
     */
    static Eigen::Map<Eigen::MatrixXcd>& checked_design(Eigen::Map<Eigen::MatrixXcd>& X, double lambda2);

    /**
     * @brief Observation-space equiangular vector for EN:
     * u1 = d2 * sum_k w_A(k) x_{a_k} (size n, complex).
     */
    Eigen::VectorXcd equiangular_vector_u1(
        const Eigen::Ref<const Eigen::VectorXcd>& w_A) const;

    /**
     * @brief Penalty-space equiangular vector for EN:
     * u2(a_k) += w_A(k) * d1 * d2 (size p_total, complex).
     */
    Eigen::VectorXcd equiangular_vector_u2(
        const Eigen::Ref<const Eigen::VectorXcd>& w_A) const;

    /**
     * @brief EN step size (joining time for the next inactive variable)
     * via the complex equi-correlation quadratic with the EN-modified
     * projection a_j = d2 * (x_j^H u1 + d1 * u2(j)).
     *
     * @return Minimum positive step size (Cmax / A_A when saturated or no
     *         root qualifies).
     */
    double compute_step_size_enet(double Cmax,
                             const Eigen::Ref<const Eigen::VectorXcd>& u1,
                             const Eigen::Ref<const Eigen::VectorXcd>& u2) const;

// ============================================================================
}; /* End of class CTSolverENET */

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_HPP */
