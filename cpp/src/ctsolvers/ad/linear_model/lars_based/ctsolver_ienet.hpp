// ============================================================================
// ctsolver_ienet.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_HPP
// ============================================================================
/**
 * @file ctsolver_ienet.hpp
 *
 * @brief Complex Terminating Informed Elastic Net (CT-IENET) solver:
 * complex LARS on the group-augmented system, in its native pathwise form.
 *
 * @details CT-IENET is a heuristic in the style of the informed elastic net,
 * realized as a CT-LARS path with the group penalty. Variables only enter.
 *
 * The group penalty acts on the mean of the coefficients of a group. It is
 * the group-mean part of the ridge penalty of the elastic net, without the
 * part that pulls the members of a group together. Where the coefficients
 * of a group are alike, it penalizes the direction that carries the signal,
 * so the informed elastic net loses power on such groups. In the complex
 * domain the mean depends on the phases of the columns.
 *
 * It is kept as the published method, to document it and to reproduce its
 * results.
 *
 * It is no solver of the informed elastic-net criterion
 *   1/2 ||y - X beta||^2 + lambda1 ||beta||_1
 *     + (lambda2 / 2) sum_m |1_m^H beta|^2 / p_m.
 * In the complex domain the path of the minimizers of that criterion is
 * curved between two knots, and a straight LARS segment does not bring a
 * complex coefficient to zero there, so no variable leaves.
 *
 * In the real case the path is piecewise linear, and the informed elastic
 * net with the LASSO modification follows it exactly, as the real-valued
 * TRexSelector does.
 *
 * The path is the complex LARS path of the group-augmented system. From the
 * second active variable on, its points are in general not minimizers of
 * that criterion.
 *
 * No row augmentation is built. The group penalty is absorbed into the
 * path machinery via the Wirtinger gradient of the group term
 * (sigma_m = sum of the running coefficients in group m, COMPLEX):
 *   - Gram/Cholesky: within-group coupling lambda2/p_m added to the
 *     diagonal and to same-group cross products (update_R_ienet)
 *   - correlations: c_j = x_j^H r - (lambda2/p_m) sigma_{m(j)}
 *   - joining rates: a_j = x_j^H u + (lambda2/p_m) tau_{m(j)} with the
 *     COMPLEX group direction sums tau_m = sum of w_A over group m
 * The path is the one of CTSolverIENETAug up to rounding. The pair tests
 * check it.
 *
 * Group sizes p_m are the REAL group sizes — dummy copies do not enlarge
 * p_m; dummy layer li*p + j inherits variable j's group (contract
 * L % p == 0 when lambda2 > 0).
 *
 * @note CTSolverOptions::lambda2 is stated for columns of norm 1. In the
 * formulas lambda2 is the one on the columns x_j as the solver runs on them,
 * CTSolverBase::lambda2_on_the_columns(): the stated value times n - 1 when
 * the solver scales them under ZSCORE.
 *
 * @note get_beta() returns the naive coefficients, without a correction for
 * the group penalty. On orthonormal columns with a whole group active the
 * penalty divides the mean of the group's coefficients by 1 + lambda2 and
 * leaves their differences, so no single factor corrects a group.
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
    double lambda2_{0.0};              ///< Group-penalty parameter as given, for columns of norm 1
    Eigen::VectorXi groups_;           ///< 0-based contiguous group ids (length p)
    std::size_t M_{0};                 ///< Number of groups
    std::vector<int> group_of_unified_; ///< Group id per column of [X D]
    Eigen::VectorXd l2_over_pm_;       ///< lambda2 / p_m per group, with lambda2_on_the_columns()
    Eigen::VectorXcd group_dir_sums_;  ///< tau_m: complex within-group direction sums, set in every step

public:
    // ============================================================================
    // Constructors / Destructors
    // ============================================================================

    /** @brief Constructs a CT-IENET solver on the data and the groups (one 0-based id per predictor, ids 0 to
     *  M - 1 without gaps). It reads lambda2 of the options (finite and >= 0). X and D are not copied: a
     *  writer (normalize or intercept) changes them in place and drops a column without variation: a zero
     *  column, and with intercept a constant one. A dropped column still counts in the size of its group. */
    CTSolverIENET(Eigen::Map<Eigen::MatrixXcd>& X,
                  Eigen::Map<Eigen::MatrixXcd>& D,
                  Eigen::Map<Eigen::VectorXcd>& y,
                  const Eigen::VectorXi& groups,
                  const CTSolverOptions& options = CTSolverOptions());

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
     * @brief Runs the path of CT-IENET.
     *
     * @details A path ends at the latest with the step that fills the active system: n active columns, or n - 1
     * with an intercept, and one more per group that holds an active column (lambda2 > 0). They fit the response
     * exactly, so a later call adds no step, also after a save and a load.
     *
     * @param T_stop     Number of dummies for early stopping (0 = full path).
     * @param early_stop If true, stop when num_active_dummies_ >= T_stop.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Convert solver type to human-readable string. */
    std::string solver_type_to_string() const override { return "CTIENET"; }

    // ============================================================================
    // Accessors
    // ============================================================================

    /** @brief Get the group-penalty parameter as it was given, for columns of norm 1. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief Get the group assignment (0-based, length p). */
    const Eigen::VectorXi& get_groups() const noexcept { return groups_; }

    /** @brief Get the number of groups M. */
    std::size_t get_num_groups() const noexcept { return M_; }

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
            CEREAL_NVP(l2_over_pm_)
        );
    }

    /** @brief Save solver state to file (binary serialization). */
    void save(const std::string& filename) const override;

    /**
     * @brief Load solver state from file (binary serialization).
     *
     * @details X and D have to hold the values that they had at save(). A solver with normalize or intercept
     * standardized them in place, so it needs the standardized columns. Another standardized matrix is not detected,
     * and a solver with both flags off checks nothing.
     *
     * @throws std::invalid_argument if the solver standardized its columns and those of X or D are not standardized,
     * or if a dimension differs.
     * @throws std::runtime_error if the file cannot be opened or is refused.
     */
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

    /** @brief Returns whether the active system is full: as many active columns as effective_n_ data rows and one
     *  row per group that holds an active column (at lambda2 = 0 the data rows alone). A group without one has a
     *  zero row there, which adds nothing to the rank. */
    [[nodiscard]] bool active_system_is_full() const override;

    /**
     * @brief Admits the candidate of the step by the Cholesky update with the
     * group coupling, update_R_ienet(), or refuses it as collinear. Returns the
     * action as CTSolverLARS::update_active_set() does.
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
     * @param fits_response Set to whether the step is the full step and fits the response of the system,
     *        see level_after_full_step_ienet().
     *
     * @return Pair of {gamma, projection vector a over the inactives}.
     */
    std::pair<double, Eigen::VectorXcd> compute_step_size_ienet(
        double Cmax,
        const Eigen::Ref<const Eigen::VectorXcd>& u,
        bool& fits_response) const;

    /**
     * @brief Returns the level that the full step would leave in the system with its group rows: the largest
     *        modulus of the modified correlation of an inactive column with the residual of that step, which is
     *        projected off the active columns once more. Twin of CTSolverLARS::level_after_full_step().
     */
    [[nodiscard]] double level_after_full_step_ienet(double Cmax,
                                                     const Eigen::Ref<const Eigen::VectorXcd>& u) const;

    /**
     * @brief Update the modified correlations: Kahan increment on
     * off-refresh steps; on refresh steps rebuild sigma_m from the running
     * sparse coefficients first, then recompute
     * c_j = x_j^H r - (lambda2/p_m) sigma_{m(j)} exactly.
     */
    void update_correlations_ienet(double gamma,
                               const Eigen::Ref<const Eigen::VectorXcd>& a);
};

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_HPP */
