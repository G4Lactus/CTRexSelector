// ============================================================================
// ctsolver_ienet_aug.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_AUG_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_AUG_HPP
// ============================================================================
/**
 * @file ctsolver_ienet_aug.hpp
 *
 * @brief Complex Terminating Informed Elastic Net via group-informed row
 * augmentation (CT-IENET-AUG): thin wrapper around an inner CT-LARS on the
 * Theorem-1 augmented system.
 *
 * @details CT-IENET-AUG is a heuristic in the style of the informed elastic
 * net, realized as a CT-LARS path with the group penalty. Variables only
 * enter.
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
 * It is no solver of the informed elastic-net criterion. In the complex
 * domain the path of the minimizers of that criterion is curved
 * between two knots, and a straight LARS segment does not bring a
 * complex coefficient to zero there, so no variable leaves.
 *
 * In the real case the path is piecewise linear, and the LASSO path on
 * the augmented system follows it exactly, as the real-valued
 * TRexSelector does.
 *
 * The path is the complex LARS path of the group-augmented system. From the
 * second active variable on, its points are in general not minimizers of
 * that criterion.
 *
 * The Informed Elastic Net (Machkour et al., CAMSAP 2023)
 * penalizes within-group coefficient sums:
 *   (lambda2 / 2) * sum_m |1_m^H beta|^2 / p_m.
 * Theorem 1 realizes it by appending M group rows to the design:
 *   B(m, j) = sqrt(lambda2) / sqrt(p_m) on group-m columns,
 *   X_aug = [X ; B]           ((n+M) x p, NO global 1/sqrt(1+lambda2)),
 *   D_aug = [D ; B tiled per dummy layer]  (contract: L % p == 0),
 *   y_aug = [y ; 0_M].
 * The solver standardizes own copies of X, D and y as CTSolverIENET does
 * in place (normalize, intercept, scaling_mode, columns without variation
 * dropped) and appends the B rows afterwards. They are REAL constants
 * embedded in the complex system and are never centered or normalized,
 * because centering or scaling them would change the penalty. An inner
 * CTSolverLARS runs on the system as a reader. It leaves out the dropped columns and
 * counts the intercept of centered data (precentered).
 *
 * CTSolverOptions::lambda2 is stated for columns of norm 1. In the formulas
 * lambda2 is the one on the standardized copies,
 * CTSolverBase::lambda2_on_the_columns(): the stated value times n - 1 under
 * ZSCORE. The inner solver reads no lambda2, so it is converted once.
 *
 * At lambda2 = 0 no row is appended: the system is the standardized copy.
 *
 * Without ties every getter returns what the one of CTSolverIENET returns,
 * up to rounding: coefficients and intercept on the original scale, RSS, R2,
 * Cp and residuals of the n data rows.
 */
// ============================================================================

// std includes
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/memory.hpp>
#include <cereal/types/base_class.hpp>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lars.hpp>

// ============================================================================

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Complex T-Informed-ElasticNet solver via group-informed data
 * augmentation (inner CT-LARS on the Theorem-1 augmented system).
 */
class CTSolverIENETAug : public CTSolverBase {

    // ========================================================================
    // Owned augmented data
    // ========================================================================
    double lambda2_{0.0};      ///< Group-penalty parameter as given, for columns of norm 1
    Eigen::VectorXi groups_;   ///< 0-based contiguous group id per predictor
    std::size_t M_{0};         ///< Number of groups

    Eigen::MatrixXcd X_aug_owned_;  ///< Augmented standardized X  ((n+M) x p)
    Eigen::MatrixXcd D_aug_owned_;  ///< Augmented standardized D  ((n+M) x L)
    Eigen::VectorXcd y_aug_owned_;  ///< Augmented centered y      (n+M)

    // ========================================================================
    // Inner forward-selection solver
    // ========================================================================
    /** @brief Inner solver on the owned buffers: CT-LARS, a reader, variables only enter. Null in a solver
     *  without data. */
    std::unique_ptr<CTSolverLARS> inner_;

    /** @brief Number of warnings of the inner solver that stand in warnings_ already. */
    std::size_t inner_warnings_taken_{0};

    // ========================================================================
    // Internal helpers
    // ========================================================================

    /** @brief Returns the group sizes p_m, which count the predictors and not the dummies. */
    Eigen::VectorXd group_sizes() const;

    /** @brief Writes the group block B(m, j) = sqrt(lambda2) / sqrt(p_m) for j in group m into the rows behind
     *  the n data rows of the owned X, and once per dummy layer into those of the owned D. */
    void add_group_rows(Eigen::Index n);

    /** @brief Creates the inner solver on the owned buffers with the options of this solver, as a reader that
     *  starts with the drop set of this solver and counts the intercept of centered data. */
    void build_inner_solver(const CTSolverOptions& options);

    /** @brief Copies the diagnostic state of the inner solver into the inherited members, so that the base
     *  getters report its progress, and appends the RSS and R2 of the data rows for its new steps. Called after
     *  construction, after every execute_step(), and after a load. */
    void sync_diagnostics_from_inner();

    /** @brief Returns the RSS of the n data rows at path column @p k: the inner RSS without the group rows,
     *  lambda2 * sum_m |sigma_m|^2 / p_m with sigma_m the complex sum of the coefficients of group m over
     *  predictors and dummies. Not below 0. */
    double data_row_rss(std::size_t k, const Eigen::VectorXd& sizes) const;

public:
    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /** @brief Constructs a CT-IENET solver by row augmentation on the data and the groups (one 0-based id per
     *  predictor, ids 0 to M - 1 without gaps). It works on copies of its own and never writes X, D or y. It
     *  applies normalize, intercept and scaling_mode to the copies at every lambda2 (finite and >= 0) and drops
     *  the columns that CTSolverIENET drops. A dropped column still counts in the size of its group. */
    CTSolverIENETAug(Eigen::Map<Eigen::MatrixXcd>& X,
                     Eigen::Map<Eigen::MatrixXcd>& D,
                     Eigen::Map<Eigen::VectorXcd>& y,
                     const Eigen::VectorXi& groups,
                     const CTSolverOptions& options = CTSolverOptions());

    /** @brief Default constructor for Cereal deserialization: a solver without data and without a path. A
     *  load connects the loaded inner solver to the loaded buffers. */
    CTSolverIENETAug() = default;

    /** @brief Deleted copy constructor. */
    CTSolverIENETAug(const CTSolverIENETAug&) = delete;

    /** @brief Deleted copy assignment. */
    CTSolverIENETAug& operator=(const CTSolverIENETAug&) = delete;

    /** @brief Default move constructor. */
    CTSolverIENETAug(CTSolverIENETAug&&) = default;

    /** @brief Deleted move assignment. */
    CTSolverIENETAug& operator=(CTSolverIENETAug&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverIENETAug() override = default;

    // ========================================================================
    // Core solver interface
    // ========================================================================

    /** @brief Execute the inner path on the augmented system (warm-start
     *  supported). */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return the solver type as a string. */
    std::string solver_type_to_string() const override { return "CTIENETAug"; }

    // ========================================================================
    // Solution extraction overrides
    // ========================================================================

    /** @brief Return the sparse coefficient path on the original scale: the coefficients of the inner solver
     *  divided by the column scales. No global factor exists for the informed elastic net. */
    SparseBetaPath get_beta_path() const override;

    /** @brief Return the coefficients at a given step on the original scale, the column of get_beta_path().
     *  @throws std::out_of_range for a step outside [0, steps] other than -1, std::logic_error without a path. */
    Eigen::VectorXcd get_beta(int step = -1) const override;

    /** @brief Get regularization parameter sequence: the knots of the inner solver, one per step, empty before
     *  the first one. They are the knots of CTSolverIENET without a conversion. */
    const std::vector<double>& get_lambda() const noexcept;

    /** @brief Returns the engine of the inner solver, which breaks the ties. */
    const std::mt19937& get_rng() const noexcept override;

    /** @brief Sets the tolerance on the wrapper and on the inner solver; refused (nothing changes) unless
     *  positive and finite. */
    void set_tolerance(double tol) override;

    /** @brief Seeds the tie-breaking engine of the inner solver, which breaks the ties, and the one of the
     *  wrapper, which stands in for it without data. Refused (nothing changes) above 2^32 - 1. */
    void set_tie_seed(long long seed) override;

    /** @brief Sets the thread budget on the wrapper and on the inner solver, whose regions take it; refused
     *  (nothing changes) below 1. */
    void set_num_threads(int n_threads) override;

    /** @brief Sets the exchangeable tie band on the wrapper and on the inner solver (inert for the inner
     *  CT-LARS, which never reads it). */
    void set_exchangeable_tie(double alpha, double floor = 0.5) override;

    /** @brief Get the group-penalty parameter as it was given, for columns of norm 1. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief Get the group assignment (0-based, length p). */
    const Eigen::VectorXi& get_groups() const noexcept { return groups_; }

    /** @brief Get the number of groups M. */
    std::size_t get_num_groups() const noexcept { return M_; }

    // ========================================================================
    // Cereal serialization
    // ========================================================================

    friend class cereal::access;

    /** @brief Serialize the name of the solver, the penalty, the groups, the standardization, the owned buffers and
     *  the inner solver. The thread budget is no part of the archive: a loaded inner solver takes the one of this
     *  solver.
     *  @throws std::runtime_error on a load of a file that is cut, damaged or of another solver. It changes
     *  nothing here. */
    template<class Archive>
    void serialize(Archive& archive) {
        if constexpr (Archive::is_loading::value) {
            run_load("load()", [&] { load_state(archive); });
        } else {
            serialize_fields(archive);
        }
    }

private:
    /** @brief The two phases of a load: every field goes into a local solver, which is checked and connected,
     *  and only then into this one. Its errors carry no tag, run_load() adds it. */
    template<class Archive>
    void load_state(Archive& archive) {
        CTSolverIENETAug loaded;
        loaded.serialize_fields(archive);
        loaded.connect_loaded_state(*this);
        take_over(loaded);
    }

    /** @brief The fields of the archive, in one list for both directions. The own engine belongs to it only
     *  without an inner solver, whose engine is the one in use. */
    template<class Archive>
    void serialize_fields(Archive& archive) {
        serialize_name(archive);
        archive(CEREAL_NVP(lambda2_), CEREAL_NVP(groups_), CEREAL_NVP(M_));
        serialize_standardization(archive);
        archive(CEREAL_NVP(X_aug_owned_), CEREAL_NVP(D_aug_owned_), CEREAL_NVP(y_aug_owned_), CEREAL_NVP(inner_));
        if (!inner_) { serialize_engine(archive); }
    }

    /** @brief Checks the fields that a load read into this solver, connects the inner solver to the buffers
     *  under the thread budget of @p target, and mirrors its diagnostics.
     *  @throws std::runtime_error naming the field that does not fit. */
    void connect_loaded_state(const CTSolverIENETAug& target);

    /** @brief The commit of a load: moves the state of @p loaded into this solver. It does not throw. */
    void take_over(CTSolverIENETAug& loaded) noexcept;

protected:
    /** @brief Returns the M group rows that follow the n data rows, none at lambda2 = 0. */
    Eigen::Index num_penalty_rows() const noexcept override {
        return lambda2_ > 0.0 ? static_cast<Eigen::Index>(M_) : 0;
    }

    /** @brief Checks the step against the path of the inner solver. */
    std::size_t checked_path_step(int step, const char* method) const override;

public:
    /** @brief Save the current solver state to file. */
    void save(const std::string& filename) const;

    /** @brief Load a solver state from file. X and D are only checked for the p and L columns of the saved
     *  state, because the wrapper owns its augmented buffers. */
    static CTSolverIENETAug load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXcd>& X,
                                  Eigen::Map<Eigen::MatrixXcd>& D);
};

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_AUG_HPP */
