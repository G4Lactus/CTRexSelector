// ============================================================================
// ctsolver_enet.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_HPP
// ============================================================================
/**
 * @file ctsolver_enet.hpp
 *
 * @brief Complex Terminating Elastic Net (CT-ENET) solver: complex LARS on
 * the ridge-augmented system, with L2-modified Hermitian Cholesky updates
 * and dummy variables.
 *
 * @details CT-ENET is a heuristic in the style of the elastic net, realized
 * as a ridge-modified CT-LARS path. Variables only enter.
 *
 * The lambda2 penalty pulls strongly correlated variables, whether
 * they are active or null. So a group of strongly correlated
 * variables that mixes actives and nulls cannot work.
 *
 * It is no solver of the elastic-net criterion. In the complex
 * domain the path of the minimizers of that criterion is curved
 * between two knots, and a straight LARS segment does not bring a
 * complex coefficient to zero there, so no variable leaves.
 *
 * In the real case the path is piecewise linear, and LARS-EN with
 * the LASSO modification follows it exactly, as the real-valued
 * TRexSelector does.
 *
 * The path is the complex LARS path of the ridge-augmented system. From the
 * second active variable on, its points are in general not minimizers of
 * that criterion.
 *
 * Native Gram modification after the real-valued TSolverENET reference
 * (Zou & Hastie 2005 LARS-EN), without its LASSO modification:
 *  - Dummy variable augmentation for FDR-controlled variable selection,
 *    early stopping when T_stop dummies enter the active set
 *  - L2 penalty (ridge): Hermitian Gram modification
 *    G_A -> (X_A^H X_A + lambda2 I) / (1 + lambda2)
 *  - When lambda2 = 0, the path is the one of CT-LARS
 *
 * The algorithm is CT-LARS on the implicitly augmented
 * columns x~_j = [d2 * x_j ; d1 * d2 * e_j] with d1 = sqrt(lambda2),
 * d2 = 1/sqrt(1 + lambda2) and REAL penalty basis vectors e_j — which
 * fixes every conjugate below: correlations gain a d1 * r_coef(j) term
 * with NO conjugation (the penalty rows are real), the Gram cross terms
 * carry no lambda2 off-diagonal contribution, and the diagonal gains
 * +lambda2.
 *
 * @note CTSolverOptions::lambda2 is stated for columns of norm 1. In every
 * formula of this file lambda2 is the one on the columns x_j as the solver
 * runs on them, CTSolverBase::lambda2_on_the_columns(): the stated value
 * times n - 1 when the solver scales them under ZSCORE.
 *
 * @note RSS, R2 and get_residuals() count the n data rows, and Mallows' Cp
 * takes the rule of CTSolverBase::get_cp(). The p_total penalty rows of the
 * augmented residual stay internal. These numbers belong to the fit of the
 * naive elastic net, whose coefficients are those of get_beta() without the
 * factor 1 + lambda2 / ||x_j||^2.
 *
 * @note get_lambda() holds one knot per step, the level at its start, as
 * CT-LARS and CT-IENET do. The level is the modulus that the correlations
 * x_j^H (y - X b) - lambda2 b_j of the active columns share, with the naive
 * coefficients b. Its unit is that of the columns x_j as the solver runs on
 * them, not of columns divided by sqrt(1 + lambda2). Under ZSCORE a knot is
 * sqrt(n - 1) times the one under L2, while get_lambda2() is stated for
 * columns of norm 1. From the second active variable on the phases
 * of these correlations are in general not those of b, so a knot does not
 * say that b minimizes the criterion there. The current level is kept apart
 * from the knots, for get_alpha().
 *
 * References:
 *  - Zou & Hastie (2005), "Regularization and variable selection via the
 *    elastic net"
 */
// ============================================================================

// std includes
#include <optional>
#include <string>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/optional.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/base_class.hpp>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lars.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Complex Terminating Elastic Net (CT-ENET) solver: complex LARS on
 * the ridge-augmented system, with dummy variables.
 */
class CTSolverENET : public CTSolverLARS {

protected:
    // ============================================================================
    // Elastic Net specific state variables
    // ============================================================================
    double lambda2_{0.0}; ///< L2 regularization parameter as given, for columns of norm 1
    double d1_{0.0};      ///< Derived parameter: sqrt(lambda2) of lambda2_on_the_columns()
    double d2_{0.0};      ///< Derived parameter: 1 / sqrt(1 + lambda2) of lambda2_on_the_columns()
    std::optional<double> lambda_current_;  ///< current level in the unit of the knots, unset before a step

    /** @brief Squared norms of the active columns as the solver runs on them. They are aligned with actives_ and
     *  with the entries of a path step for two reasons: no variable leaves, and a column that is refused as
     *  collinear enters neither of them, so no norm is stored for it. get_beta() reads them without X and D. */
    std::vector<double> active_squared_norms_;

public:
    // ============================================================================
    // Constructors / Destructors
    // ============================================================================

    /** @brief Constructs a CT-ENET solver on the data. X and D are not copied: a writer (normalize or intercept)
     *  changes them in place and drops a column without variation: a zero column, and with intercept a
     *  constant one. It reads lambda2 of the options (finite and >= 0). */
    CTSolverENET(Eigen::Map<Eigen::MatrixXcd>& X,
                 Eigen::Map<Eigen::MatrixXcd>& D,
                 Eigen::Map<Eigen::VectorXcd>& y,
                 const CTSolverOptions& options = CTSolverOptions());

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
     * @brief Runs the path of CT-ENET.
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
     * @brief Get EN-corrected coefficient vector at a given path step: the
     * naive ones times 1 + lambda2 / ||x_j||^2, x_j as the solver runs on it,
     * then de-normalized. On orthogonal columns this undoes the shrinkage of
     * the ridge. For columns of norm 1 it is the factor of Zou and Hastie.
     *
     * @param step Path step index (-1 = last step).
     *
     * @throws std::out_of_range for a step outside [0, steps] other than -1, std::logic_error without a path.
     */
    Eigen::VectorXcd get_beta(int step = -1) const override;

    /** @brief Get the sparse EN-corrected coefficient path, whose columns are those of get_beta(). */
    SparseBetaPath get_beta_path() const override;

    /** @brief Returns level / (level + lambda2) with the current level. Both stand on columns of norm 1, the unit
     *  of get_lambda2(), so L2 and ZSCORE return the same value. The level is the lambda1 of the elastic-net
     *  criterion only while one variable is active.
     *  @return A value in [0, 1], or 1.0 before the first step and without regularization. */
    double get_alpha() const;

    /** @brief Get the ridge parameter as it was given, for columns of norm 1. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief Refuses every interval: CT-ENET recomputes its correlations in every step and has no Kahan sum to
     *  refresh. Its wrapper CTENETAug has no such setter, and the CT-LARS inside it keeps the default interval.
     *  @throws std::invalid_argument for every @p interval. */
    void set_kahan_refresh_interval(std::size_t interval) override;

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
            CEREAL_NVP(lambda_current_),
            CEREAL_NVP(active_squared_norms_)
        );
    }

    /**
     * @brief Save solver state to file (binary serialization).
     */
    void save(const std::string& filename) const override;

    /**
     * @brief Load solver state from file and reconnect to data matrices.
     *
     * @details X and D have to hold the values that they had at save(). A solver with normalize or intercept
     * standardized them in place, so it needs the standardized columns. Another standardized matrix is not detected,
     * and a solver with both flags off checks nothing.
     *
     * @throws std::invalid_argument if the solver standardized its columns and those of X or D are not standardized,
     * or if a dimension differs.
     * @throws std::runtime_error if the file cannot be opened or is refused.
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

    /** @brief Returns the p_total penalty rows that follow the n data rows of the augmented residual. */
    Eigen::Index num_penalty_rows() const noexcept override {
        return static_cast<Eigen::Index>(p_original_ + num_dummies_);
    }

private:
    // ============================================================================
    // EN-specific Internal Helpers
    // ============================================================================

    /** @brief Returns the factor from the path coefficient of the active column @p k to the corrected one: d2 gives
     *  the naive coefficient, and 1 + lambda2 / ||x_k||^2 corrects it. */
    double correction_factor(std::size_t k) const;

    /**
     * @brief Returns @p X after checking the CT-ENET arguments. Static, so it runs in the
     * base-initializer, before the CT-LARS base constructor preprocesses X and D in place.
     * @throws std::invalid_argument if lambda2 is negative or not finite.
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
     * @param fits_response Set to whether the step is the full step and fits the response of the system,
     *        see level_after_full_step_enet().
     *
     * @return The smallest joining time over the inactives, 0 at a tie, and
     *         at most Cmax / A_A, which is also the step when saturated.
     */
    double compute_step_size_enet(double Cmax,
                             const Eigen::Ref<const Eigen::VectorXcd>& u1,
                             const Eigen::Ref<const Eigen::VectorXcd>& u2,
                             bool& fits_response) const;

    /**
     * @brief Returns the level that the full step would leave in the augmented system: the largest modulus of
     *        the EN correlation of an inactive column with the residual of that step, which is projected off
     *        the active columns once more. Twin of CTSolverLARS::level_after_full_step().
     */
    [[nodiscard]] double level_after_full_step_enet(double Cmax,
                                                    const Eigen::Ref<const Eigen::VectorXcd>& u1,
                                                    const Eigen::Ref<const Eigen::VectorXcd>& u2) const;

// ============================================================================
}; /* End of class CTSolverENET */

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_HPP */
