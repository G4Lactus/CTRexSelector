// ============================================================================
// ctsolver_ienet.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_HPP
// ============================================================================
/**
 * @file ctsolver_ienet.hpp
 *
 * @brief Complex Terminating Informed Elastic Net (CT-IENET) solver via
 * the native pathwise CT-LARS-IEN algorithm.
 *
 * @details Solves the complex IEN Lagrangian
 *   1/2 ||y - X beta||^2 + lambda1 ||beta||_1
 *     + (lambda2 / 2) sum_m |1_m^H beta|^2 / p_m
 * natively along the LARS path — no row augmentation. The group penalty
 * is absorbed into the path machinery via the Wirtinger gradient of the
 * group term (sigma_m = sum of the running coefficients in group m,
 * COMPLEX):
 *   - Gram/Cholesky: within-group coupling lambda2/p_m added to the
 *     diagonal and to same-group cross products (update_R_ienet)
 *   - correlations: c_j = x_j^H r - (lambda2/p_m) sigma_{m(j)}
 *   - joining rates: a_j = x_j^H u + (lambda2/p_m) tau_{m(j)} with the
 *     COMPLEX group direction sums tau_m = sum of w_A over group m
 *   - sigma drift along the step: sigma_m += gamma * tau_m
 * Exactly equivalent to the CTSolverIENETAug row-augmented path (the
 * same equivalence the real-valued reference proves for TIENET vs
 * TIENETAug).
 *
 * Group sizes p_m are the REAL group sizes — dummy copies do not enlarge
 * p_m; dummy layer li*p + j inherits variable j's group (contract
 * L % p == 0 when lambda2 > 0).
 *
 * Reuses the shared CT-LASSO drop machinery (modulus-minimum rule) with
 * the IEN-specific refresh_dropped_correlation.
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

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Complex Terminating Informed Elastic Net (CT-IENET) solver via
 * the native pathwise CT-LARS-IEN algorithm with dummy variables.
 */
class CTSolverIENET : public CTSolverLARS {

protected:
    // ============================================================================
    // IEN-specific state variables
    // ============================================================================
    double lambda2_{0.0};              ///< Group-penalty parameter
    Eigen::VectorXi groups_;           ///< 0-based contiguous group ids (length p)
    std::size_t M_{0};                 ///< Number of groups
    std::vector<int> group_of_unified_; ///< Group id per column of [X D]
    Eigen::VectorXd group_size_;       ///< REAL group sizes p_m
    Eigen::VectorXd l2_over_pm_;       ///< lambda2 / p_m per group
    Eigen::VectorXcd group_sums_;      ///< sigma_m: complex within-group coefficient sums
    Eigen::VectorXcd group_dir_sums_;  ///< tau_m: complex within-group direction sums

    /** @brief Accumulated zeroed-coefficient values per group (complex
     *  drops zero nonzero-modulus coefficients; the residual keeps the
     *  phantom contribution, so the refresh rebuild of sigma_m must keep
     *  it too — otherwise the native path diverges from the row-augmented
     *  twin, whose penalty residual is consistently stale. Exactly zero
     *  in real arithmetic.) */
    Eigen::VectorXcd sigma_drop_offset_;

public:
    // ============================================================================
    // Constructors / Destructors
    // ============================================================================

    /**
     * @brief Construct a new CT-IENET solver.
     *
     * @param X         Complex predictor matrix (n x p).
     * @param D         Complex dummy matrix (n x L); layer contract
     *                  L % p == 0 when lambda2 > 0.
     * @param y         Complex response vector (n).
     * @param lambda2   Group-penalty parameter (>= 0).
     * @param groups    0-based contiguous group ids, length p.
     * @param normalize If true, X, D, and y are centered and the predictor
     *                  columns scaled.
     * @param intercept If true, the effective sample size is n - 1.
     * @param verbose   If true, print detailed status.
     * @param scaling_mode Column-scaling convention. Default ZSCORE.
     */
    CTSolverIENET(Eigen::Map<Eigen::MatrixXcd>& X,
                   Eigen::Map<Eigen::MatrixXcd>& D,
                   Eigen::Map<Eigen::VectorXcd>& y,
                   double lambda2,
                   const Eigen::VectorXi& groups,
                   bool normalize = true,
                   bool intercept = false,
                   bool verbose = false,
                   CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE);

    /** @brief Default constructor for Cereal deserialization. */
    CTSolverIENET() : CTSolverLARS() {}

    /** @brief Deleted copy constructor. */
    CTSolverIENET(const CTSolverIENET&) = delete;

    /** @brief Deleted copy assignment. */
    CTSolverIENET& operator=(const CTSolverIENET&) = delete;

    /** @brief Default move constructor. */
    CTSolverIENET(CTSolverIENET&&) = default;

    /** @brief Deleted move assignment. */
    CTSolverIENET& operator=(CTSolverIENET&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverIENET() override = default;

    // ============================================================================
    // Core Algorithm Execution
    // ============================================================================

    /**
     * @brief Execute the CT-IENET solution path.
     *
     * @param T_stop     Number of dummies for early stopping (0 = full path).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Convert solver type to human-readable string. */
    std::string solver_type_to_string() const override { return "CTIENET"; }

    // ============================================================================
    // Accessors
    // ============================================================================

    /** @brief Get the group-penalty parameter. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief Get the group assignment (0-based, length p). */
    const Eigen::VectorXi& get_groups() const noexcept { return groups_; }

    // ============================================================================
    // De-/Serialization
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal CT-IENET solver state except input
     * matrices.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<CTSolverLARS>(this),
            CEREAL_NVP(lambda2_),
            CEREAL_NVP(groups_),
            CEREAL_NVP(M_),
            CEREAL_NVP(group_of_unified_),
            CEREAL_NVP(group_size_),
            CEREAL_NVP(l2_over_pm_),
            CEREAL_NVP(group_sums_),
            CEREAL_NVP(group_dir_sums_),
            CEREAL_NVP(sigma_drop_offset_)
        );
    }

    /** @brief Save solver state to file (binary serialization). */
    void save(const std::string& filename) const override;

    /** @brief Load solver state from file (binary serialization). */
    static CTSolverIENET load(const std::string& filename,
                               Eigen::Map<Eigen::MatrixXcd>& X,
                               Eigen::Map<Eigen::MatrixXcd>& D);

private:
    /**
     * @brief Returns @p X after checking the CT-IENET arguments (lambda2, groups, dummy layers). Static, so
     * it runs in the base-initializer, before the CT-LARS base constructor preprocesses X and D in place.
     * @throws std::invalid_argument when an argument is refused.
     */
    static Eigen::Map<Eigen::MatrixXcd>& checked_design(Eigen::Map<Eigen::MatrixXcd>& X,
                                                       const Eigen::Map<Eigen::MatrixXcd>& D,
                                                       double lambda2,
                                                       const Eigen::VectorXi& groups);

protected:
    // ============================================================================
    // IEN-specific path machinery
    // ============================================================================

    /**
     * @brief Active-set update via the IEN Cholesky (group coupling);
     * mirror of CTLARS::update_active_set with update_R_ienet.
     */
    std::vector<int> update_active_set_ienet(const std::vector<std::size_t>& new_vars);

    /**
     * @brief Hermitian Cholesky rank-1 update with the IEN Gram: diagonal
     * |x_j|^2 + lambda2/p_m, same-group cross products gain +lambda2/p_m
     * (REAL coupling added to the Hermitian cross terms).
     */
    Eigen::MatrixXcd update_R_ienet(std::size_t j_new, double eps);

    /**
     * @brief Recompute the complex group direction sums
     * tau_m = sum_{k in group m} w_A(k) for the current step.
     */
    void compute_group_dir_sums(const Eigen::Ref<const Eigen::VectorXcd>& w_A);

    /**
     * @brief IEN step size via the complex equi-correlation quadratic with
     * joining rates a_j = x_j^H u + (lambda2/p_m) tau_{m(j)}.
     *
     * @return Pair of {gamma, projection vector a over the inactives}.
     */
    std::pair<double, Eigen::VectorXcd> compute_step_size_ienet(
        double Cmax,
        const Eigen::Ref<const Eigen::VectorXcd>& u) const;

    /**
     * @brief Update the modified correlations: Kahan increment on
     * off-refresh steps; on refresh steps rebuild sigma_m from the running
     * sparse coefficients first, then recompute
     * c_j = x_j^H r - (lambda2/p_m) sigma_{m(j)} exactly.
     */
    void update_correlations_ienet(double gamma,
                               const Eigen::Ref<const Eigen::VectorXcd>& a);

    /**
     * @brief Refresh a dropped variable's modified correlation (IEN
     * formula) with Kahan compensation reset.
     */
    void refresh_dropped_correlation(std::size_t dropped_var) override;

    /**
     * @brief Accumulate the zeroed coefficient into sigma_drop_offset_ so
     * the refresh rebuild of sigma_m stays consistent with the (stale)
     * residual convention. No-op in real arithmetic.
     */
    void on_coefficient_dropped(std::size_t dropped_var,
                              const Scalar& value) override;
};

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_HPP */
