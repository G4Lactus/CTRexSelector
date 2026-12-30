// ============================================================================
// ctsolver_enet_aug.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_AUG_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_AUG_HPP
// ============================================================================
/**
 * @file ctsolver_enet_aug.hpp
 *
 * @brief Complex Terminating Elastic Net via data augmentation
 * (CT-ENET-AUG): thin wrapper around an inner CT-LARS solver on the
 * row-augmented system encoding the ridge penalty.
 *
 * @details CT-ENET-AUG is a T-solver that works as a heuristic in the
 * style of the elastic net. It is no solver of the elastic-net criterion.
 *
 * It is a modification of the original CT-ENET-AUG. That solver was
 * derived from its real-valued counterpart, the LASSO path on the
 * ridge-augmented system, without the knowledge that the solution path
 * loses its piecewise linearity in the complex domain. There the exact
 * path is curved between two knots. A drop of a variable has no exact
 * basis on it, so the drop was removed.
 *
 * The solver follows the complex LARS path of the ridge-augmented system,
 * on which variables only enter. From the second active variable on, its
 * points are in general not minimizers of that criterion.
 *
 * In the real case the exact path is piecewise linear, and the LASSO path
 * on the augmented system follows it exactly, as the real-valued
 * TRexSelector does.
 *
 * The solver standardizes own copies of X, D and y as CTSolverENET does in
 * place (normalize, intercept, scaling_mode, columns without variation
 * dropped) and appends the ridge rows, which are never centered or scaled:
 *   X_aug = d2 * [X ; d1*I_p ; 0_L],
 *   D_aug = d2 * [D ; 0_p ; d1*I_L],
 *   y_aug = [y ; 0_{p+L}],
 * with d1 = sqrt(lambda2), d2 = 1/sqrt(1+lambda2). The ridge rows are
 * REAL constants embedded in the complex matrices. An inner CTSolverLARS
 * runs on this (n+p+L)-row system as a reader. It leaves out the dropped
 * columns and counts the intercept of centered data (precentered).
 *
 * At lambda2 = 0 no row is appended: the system is the standardized copy,
 * and p + L rows of zeros would lift the row bound of the inner solver.
 *
 * Before the row bound and without ties every getter returns what the one
 * of CTSolverENET returns, up to rounding: coefficients and intercept on
 * the original scale, RSS, R2, Cp and residuals of the n data rows. A late
 * step can differ on data almost without noise.
 *
 * Public interface: pass X, D, y, lambda2 and call execute_step() /
 * get_beta_path(). In-memory warm-starting is supported via the inner
 * solver.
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
 * @brief Complex T-ElasticNet solver via data augmentation (inner
 * CT-LARS on the ridge-augmented system).
 */
class CTSolverENETAug : public CTSolverBase {

    // ========================================================================
    // Owned augmented data
    // ========================================================================
    double lambda2_{0.0};  ///< Ridge parameter
    double d2_{1.0};       ///< 1 / sqrt(1 + lambda2), the scale of the data rows of the system

    Eigen::MatrixXcd X_aug_owned_;  ///< Augmented standardized X  ((n+p+L) x p)
    Eigen::MatrixXcd D_aug_owned_;  ///< Augmented standardized D  ((n+p+L) x L)
    Eigen::VectorXcd y_aug_owned_;  ///< Augmented centered y      (n+p+L)

    // ========================================================================
    // Inner forward-selection solver
    // ========================================================================
    /** @brief Inner solver on the owned buffers: CT-LARS, a reader, variables only enter. Null in a solver
     *  without data. */
    std::unique_ptr<CTSolverLARS> inner_;

    /** @brief Number of warnings of the inner solver that stand in warnings_ already. */
    std::size_t inner_warnings_taken_{0};

    /** @brief The knots of the inner solver over d2, the unit of CTSolverENET::get_lambda(). No field of the
     *  archive: sync_diagnostics_from_inner() converts them again after a load. */
    std::vector<double> knots_;

    // ========================================================================
    // Internal helpers
    // ========================================================================

    /** @brief Scales the n data rows of the owned X and D by d2 and writes the ridge entries d1 * d2 into
     *  the rows behind them. */
    void add_ridge_rows(Eigen::Index n);

    /** @brief Creates the inner solver on the owned buffers with the options of this solver, as a reader that
     *  starts with the drop set of this solver and counts the intercept of centered data. */
    void build_inner_solver(const CTSolverOptions& options);

    /** @brief Copies the diagnostic state of the inner solver into the inherited members, so that the base
     *  getters report its progress, and appends the knots and the RSS and R2 of the data rows for its new steps.
     *  Called after construction, after every execute_step(), and after a load. */
    void sync_diagnostics_from_inner();

    /** @brief Returns the RSS of the n data rows at path column @p k: the inner RSS without the ridge rows,
     *  which hold d1 * d2 * theta_j, so lambda2 / (1 + lambda2) * sum_j |theta_j|^2. Not below 0. */
    double data_row_rss(std::size_t k) const;

    /** @brief Returns the factor of CTSolverENET::correction_factor() for every active column of the inner solver,
     *  in the order of the entries of a path step. The data rows of the system hold d2 * x_j. */
    std::vector<double> correction_factors() const;

public:
    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /** @brief Constructs a CT-ENET solver by row augmentation on the data. It works on copies of its own and
     *  never writes X, D or y. It applies normalize, intercept and scaling_mode to the copies at every lambda2
     *  (finite and >= 0) and drops the columns that CTSolverENET drops. */
    CTSolverENETAug(Eigen::Map<Eigen::MatrixXcd>& X,
                    Eigen::Map<Eigen::MatrixXcd>& D,
                    Eigen::Map<Eigen::VectorXcd>& y,
                    const CTSolverOptions& options = CTSolverOptions());

    /**
     * @brief Default constructor for Cereal deserialization: a solver without data and without a path. A
     * load connects the loaded inner solver to the loaded buffers.
     */
    CTSolverENETAug() = default;

    /** @brief Deleted copy constructor. */
    CTSolverENETAug(const CTSolverENETAug&) = delete;

    /** @brief Deleted copy assignment. */
    CTSolverENETAug& operator=(const CTSolverENETAug&) = delete;

    /** @brief Default move constructor. */
    CTSolverENETAug(CTSolverENETAug&&) = default;

    /** @brief Deleted move assignment. */
    CTSolverENETAug& operator=(CTSolverENETAug&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverENETAug() override = default;

    // ========================================================================
    // Core solver interface (CTSolverBase pure virtuals)
    // ========================================================================

    /**
     * @brief Execute the CT-LARS path on the augmented system.
     *
     * Delegates to the inner solver; warm-starting is supported (calling
     * again with a larger T_stop continues the path).
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return the solver type as a string. */
    std::string solver_type_to_string() const override { return "CTENETAug"; }

    // ========================================================================
    // Solution extraction overrides
    // ========================================================================

    /**
     * @brief Return the sparse coefficient path on the original scale: the
     * corrected coefficients of CTSolverENET::get_beta_path(), theta of the
     * inner solver times d2 * (1 + lambda2 / ||x_j||^2), then divided by the
     * column scales.
     */
    SparseBetaPath get_beta_path() const override;

    /** @brief Return the coefficients at a given step on the original scale, the column of get_beta_path().
     *  @throws std::out_of_range for a step outside [0, steps] other than -1, std::logic_error without a path. */
    Eigen::VectorXcd get_beta(int step = -1) const override;

    /** @brief Get regularization parameter sequence: the level at the start of every step, the common modulus of
     *  the correlations of the active columns in the unit of CTSolverENET::get_lambda(), empty before the first
     *  step. */
    const std::vector<double>& get_lambda() const noexcept { return knots_; }

    /** @brief Get elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), 1.0 before the first step
     *  and without regularization. lambda1 is the largest correlation modulus of the active columns of the inner
     *  solver (of the inactive ones when none is active) with its residual, over d2. CTSolverENET::get_alpha()
     *  takes it from the step lengths and returns the same value up to rounding at the default tolerance. */
    double get_alpha() const;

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

    /** @brief Get the ridge parameter. */
    double get_lambda2() const noexcept { return lambda2_; }

    // ========================================================================
    // Cereal serialization
    // ========================================================================

    friend class cereal::access;

    /** @brief Serialize the name of the solver, the penalty, the standardization, the owned buffers and the inner
     *  solver. The thread budget is no part of the archive: a loaded inner solver takes the one of this solver.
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
        CTSolverENETAug loaded;
        loaded.serialize_fields(archive);
        loaded.connect_loaded_state(*this);
        take_over(loaded);
    }

    /** @brief The fields of the archive, in one list for both directions. The own engine belongs to it only
     *  without an inner solver, whose engine is the one in use. */
    template<class Archive>
    void serialize_fields(Archive& archive) {
        serialize_name(archive);
        archive(CEREAL_NVP(lambda2_), CEREAL_NVP(d2_));
        serialize_standardization(archive);
        archive(CEREAL_NVP(X_aug_owned_), CEREAL_NVP(D_aug_owned_), CEREAL_NVP(y_aug_owned_), CEREAL_NVP(inner_));
        if (!inner_) { serialize_engine(archive); }
    }

    /** @brief Checks the fields that a load read into this solver, connects the inner solver to the buffers
     *  under the thread budget of @p target, and mirrors its diagnostics.
     *  @throws std::runtime_error naming the field that does not fit. */
    void connect_loaded_state(const CTSolverENETAug& target);

    /** @brief The commit of a load: moves the state of @p loaded into this solver. It does not throw. */
    void take_over(CTSolverENETAug& loaded) noexcept;

protected:
    /** @brief Returns the p + L ridge rows that follow the n data rows, none at lambda2 = 0. */
    Eigen::Index num_penalty_rows() const noexcept override {
        return lambda2_ > 0.0 ? static_cast<Eigen::Index>(p_original_ + num_dummies_) : 0;
    }

    /** @brief Checks the step against the path of the inner solver. */
    std::size_t checked_path_step(int step, const char* method) const override;

public:
    /**
     * @brief Save the current solver state to file (binary serialization).
     */
    void save(const std::string& filename) const;

    /** @brief Load a solver state from file. X and D are only checked for the p and L columns of the saved
     *  state, because the wrapper owns its augmented buffers. */
    static CTSolverENETAug load(const std::string& filename,
                                 Eigen::Map<Eigen::MatrixXcd>& X,
                                 Eigen::Map<Eigen::MatrixXcd>& D);
};

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
#include <cereal/types/polymorphic.hpp>
CEREAL_REGISTER_TYPE(ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverENETAug)
CEREAL_REGISTER_POLYMORPHIC_RELATION(
    ctrex::ctsolvers::ad::CTSolverBase,
    ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverENETAug)

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_AUG_HPP */
