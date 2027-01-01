// ===================================================================================
// ctsolver_base.hpp
// ===================================================================================
#ifndef CTSOLVERS_AD_CTSOLVER_BASE_HPP
#define CTSOLVERS_AD_CTSOLVER_BASE_HPP
// ===================================================================================
/**
 * @file ctsolver_base.hpp
 *
 * @brief Abstract base class CTSolverBase as template for all terminating
 * variable selection solvers on complex-valued data.
 *
 * @details Complex port of the real-valued TRexSelector TSolverBase:
 * - Design matrices, response, residual, correlations, Cholesky factor, and
 *   coefficient paths are complex (Eigen::MatrixXcd / VectorXcd).
 * - "Correlations" are Hermitian inner products c_j = x_j^H r; their MODULUS
 *   |c_j| replaces the real absolute correlation everywhere.
 * - The Cholesky factor R_ is the upper-triangular factor of the Hermitian
 *   Gram matrix G = X_A^H X_A (G = R^H R) with real positive diagonal.
 * - RSS/R^2 remain real (sum |r|^2); column norms are real magnitudes.
 *
 * @note Preprocessing as in the real-valued C++ reference: `intercept` centers X, D and y and counts the
 * intercept (effective_n = n - 1, one degree of freedom), `normalize` scales the columns of X and D, and
 * `precentered` counts the intercept on data that the caller centered.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <locale>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/complex.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/polymorphic.hpp>


// Eigen includes
#include <Eigen/Dense>

// Utils includes
#include <cutils/buffer_registry.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/serialization/utils_cereal_checked_archive.hpp>
#include <cutils/serialization/utils_cereal_eigen.hpp>
#include <cutils/types/ctrex_types.hpp>

// ctsolvers includes
#include <ctsolvers/ad/ctsolver_options.hpp>
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// ===================================================================================

namespace ctrex::ctsolvers::ad {

// ===================================================================================

/** @brief Complex scalar type shared by all solvers. */
using Scalar = ctrex::cutils::types::Scalar;

// ===================================================================================

/** @brief The guard of Eigen's thread count (cutils/openmp/utils_eigen_threads.hpp). A solver step runs
 *  Eigen's own products on one thread whatever its budget: Eigen splits a product by its team size, so the
 *  last bits would move with the thread count. The budget of a solver is for its own regions. */
using EigenThreadBudgetGuard = ctrex::cutils::openmp::EigenThreadBudgetGuard;

// ===================================================================================

/**
 * @brief One recorded step of the sparse coefficient path: the coefficient
 * values on the step's support. Every index not listed is exactly zero.
 * Indices live in the unified [0, p_original + num_dummies) space.
 */
struct SparseBetaStep {
    /** @brief Global variable indices carrying a coefficient at this step. */
    std::vector<std::size_t> idx;

    /** @brief Coefficient values aligned with idx. */
    std::vector<Scalar> val;

    template<class Archive>
    void serialize(Archive& archive) { archive(idx, val); }
};


/**
 * @brief Consumer-facing sparse beta path on the original coefficient scale;
 * steps[s] corresponds to dense column s.
 */
struct SparseBetaPath {
    /** @brief Number of rows of the dense equivalent (p_original + num_dummies). */
    std::size_t p_total{0};

    /** @brief Recorded steps; steps.size() == recorded solver steps + 1. */
    std::vector<SparseBetaStep> steps;

    /** @brief Densify to the (p_total x steps) coefficient-path matrix.
     *  O(p_total * steps) memory — small-scale/test use only. */
    Eigen::MatrixXcd dense() const {
        Eigen::MatrixXcd M = Eigen::MatrixXcd::Zero(
            static_cast<Eigen::Index>(p_total),
            static_cast<Eigen::Index>(steps.size()));
        for (std::size_t s = 0; s < steps.size(); ++s) {
            for (std::size_t k = 0; k < steps[s].idx.size(); ++k) {
                M(static_cast<Eigen::Index>(steps[s].idx[k]),
                  static_cast<Eigen::Index>(s)) = steps[s].val[k];
            }
        }
        return M;
    }
};

// ===================================================================================

/**
 * @brief Abstract base class for all terminating complex variable selection
 * solvers. Provides unified state management and handles the split design
 * matrix (Original Predictors X + Dummy Predictors D) via a unified index
 * space.
 */
class CTSolverBase {
protected:
    // ==========================================================================
    // Data Members
    // ==========================================================================
    /** @brief View of the original design matrix X (disengaged until connected).
     *  Stored by value: only the underlying DATA buffer must outlive the
     *  solver, not the caller's Eigen::Map wrapper object. */
    std::optional<Eigen::Map<Eigen::MatrixXcd>> X_{};

    /** @brief View of the dummy design matrix D (disengaged until connected). */
    std::optional<Eigen::Map<Eigen::MatrixXcd>> D_{};

    /** @brief Complex response vector y. */
    Eigen::VectorXcd y_{};

    /** @brief Complex residual vector r. */
    Eigen::VectorXcd r_{};

    /** @brief Complex correlations vector (c_j = x_j^H r). */
    Eigen::VectorXcd correlations_{};

    /** @brief Upper-triangular Cholesky factor of the Hermitian active-set
     *  Gram matrix (G = R^H R), real positive diagonal. */
    Eigen::MatrixXcd R_{};

    /** @brief Rank of the last update to R. Not serialized: every update sets it before it is read. */
    int last_update_R_rank_{0};

    // ==========================================================================
    // Path and Diagnostics
    // ==========================================================================
    /** @brief Recorded sparse coefficient path (solver working scale);
     *  entry 0 is the all-zero start. */
    std::vector<SparseBetaStep> beta_path_sparse_{};

    /** @brief Running sparse coefficient vector — support indices
     *  (beta_idx_/beta_val_ aligned; beta_pos_ maps global index -> slot).
     *  After each step of a native solver the support is its active set, because no variable leaves it. */
    std::vector<std::size_t> beta_idx_{};

    /** @brief Values aligned with beta_idx_. */
    std::vector<Scalar> beta_val_{};

    /** @brief Lookup: global variable index -> slot in beta_idx_/beta_val_.
     *  Rebuilt from beta_idx_ after deserialization (not serialized). */
    std::unordered_map<std::size_t, std::size_t> beta_pos_{};

    /** @brief Residual sum of squares (sum |r|^2, real) at each step. */
    std::vector<double> rss_{};

    /** @brief Coefficient of determination (R^2, real) at each step. */
    std::vector<double> r2_{};

    /** @brief Actions taken at each step. */
    std::vector<std::vector<int>> actions_{};

    /** @brief Degrees of freedom at each step. */
    std::vector<std::size_t> dof_{};

    /** @brief Indices of the active variables at the current step, in the order of their entry. */
    std::vector<std::size_t> actives_{};

    /** @brief Indices of the inactive variables at the current step. */
    std::vector<std::size_t> inactives_{};

    /** @brief Indices of all variables dropped so far: without variation, or refused as collinear. */
    std::vector<std::size_t> dropped_indices_{};

    // ==========================================================================
    // Configuration & Preprocessing
    // ==========================================================================
    /** @brief Scale the columns of X and D in place (CTSolverOptions::normalize). Default is true. */
    bool normalize_{true};

    /** @brief Column-scaling convention applied when normalize_ is true.
     *  Default L2 (the column L2-norm); ZSCORE divides by the
     *  norm over sqrt(n - 1) instead. */
    CTSolverScalingMode scaling_mode_{CTSolverScalingMode::L2};

    /** @brief Center X and D in place and the own copy y_, and fit an intercept (CTSolverOptions::intercept). The
     *  y of the caller is never written. Default true. */
    bool intercept_{true};

    /** @brief The caller centered X, D and y (CTSolverOptions::precentered). Default false. */
    bool precentered_{false};

    /** @brief Flag indicating if verbose output is enabled. Default is false. */
    bool verbose_{false};

    /** @brief Complex means of the original predictors X. */
    Eigen::VectorXcd X_means_{};

    /** @brief Real norms of the original predictors X. */
    Eigen::VectorXd X_scales_{};

    /** @brief Complex means of the dummy predictors D. */
    Eigen::VectorXcd D_means_{};

    /** @brief Real norms of the dummy predictors D. */
    Eigen::VectorXd D_scales_{};

    /** @brief Complex mean of the response variable y. Default is 0. */
    Scalar y_mean_{0.0, 0.0};

    /** @brief Boolean that a move hands over: the moved-from object reads false afterwards. */
    struct MoveResetFlag {
        bool value{false};

        MoveResetFlag() = default;
        MoveResetFlag(MoveResetFlag&& other) noexcept : value(other.value) { other.value = false; }
        MoveResetFlag& operator=(MoveResetFlag&& other) noexcept {
            if (this != &other) {
                value = other.value;
                other.value = false;
            }
            return *this;
        }
        MoveResetFlag(const MoveResetFlag&) = delete;
        MoveResetFlag& operator=(const MoveResetFlag&) = delete;
    };

    /** @brief True while this object's in-place preprocessing is in effect on the caller's X and D: set by
     *  preprocess(), cleared by restore() and by the write-back of the destructor. Not serialized (a loaded
     *  solver never preprocessed them). */
    mutable MoveResetFlag holds_preprocessed_{};

    /** @brief Claims on the caller's X and D while this solver holds them preprocessed in place: taken in
     *  preprocess(), released by restore() and by the destructor. A reader and a loaded solver hold none.
     *  See cutils/buffer_registry.hpp. */
    mutable ctrex::cutils::buffer_registry::BufferClaim claim_x_{};
    mutable ctrex::cutils::buffer_registry::BufferClaim claim_d_{};

    /** @brief True after restore() gave X and D back: the state of the solver fits them standardized, so a
     *  step refuses until reconnect() binds matrices again. */
    mutable bool gave_back_{false};

    /** @brief Current step in the algorithm. Default is 0. */
    std::size_t current_step_{0};

    /** @brief Effective number of samples. Default is 0. */
    std::size_t effective_n_{0};

    /** @brief Maximum allowed size of the active set. Default is 0. */
    std::size_t max_actives_{0};

    /**
     * @brief Numerical tolerance for various checks (e.g., collinearity).
     * Default is machine epsilon.
     */
    double eps_ = std::numeric_limits<double>::epsilon();

    /** @brief The level at which the path starts: the largest correlation modulus before its first step. It is
     *  the scale of the end test of a path, see path_at_its_end(). 0 before a path starts. */
    double first_level_{0.0};

    /** @brief Flag indicating if the solver is connected to the data. Default is false. */
    bool is_connected_{false};

    /** @brief Thread budget of the solver's own regions, at least 1 (CTSolverOptions::n_threads). Not part
     *  of the archive: a loaded solver starts at 1. */
    int n_threads_{1};

    // ==========================================================================
    // Dummy Tracking for FDR
    // ==========================================================================
    /** @brief Number of dummy variables. Default is 0. */
    std::size_t num_dummies_{0};

    /** @brief Number of active dummy variables. Default is 0. */
    std::size_t num_active_dummies_{0};

    /** @brief Number of original predictors. Default is 0. */
    std::size_t p_original_{0};

    /** @brief Start index of dummy variables. Default is 0. */
    std::size_t dummy_start_index_{0};

    // ==========================================================================
    // Constructors
    // ==========================================================================
    /** @brief Default constructor. */
    CTSolverBase() = default;

    /** @brief Constructs the base of a solver on the data, with the options of ctsolver_options.hpp. X and D
     *  are not copied nor owned. The base checks the shapes and the tolerance and applies the tie seed and
     *  the tie band. */
    CTSolverBase(Eigen::Map<Eigen::MatrixXcd>& X,
                 Eigen::Map<Eigen::MatrixXcd>& D,
                 Eigen::Map<Eigen::VectorXcd>& y,
                 const CTSolverOptions& options);

public:
    /** @brief Writes X and D back if this solver still holds them preprocessed in place (a writer that was
     *  never restored, also when a derived constructor threw), and releases its claims. */
    virtual ~CTSolverBase();

    /** @brief Deleted copy constructor. */
    CTSolverBase(const CTSolverBase&) = delete;

    /** @brief Deleted copy assignment operator. */
    CTSolverBase& operator=(const CTSolverBase&) = delete;

    /** @brief Defaulted move constructor. */
    CTSolverBase(CTSolverBase&&) = default;

    /**
     * @brief Sets the numerical tolerance of the internal comparisons. Virtual: the augmented wrappers
     * forward it to their inner solver, also through a CTSolverBase pointer or reference.
     *
     * @throws std::invalid_argument if @p tol is not positive and finite (the tolerance stays unchanged).
     */
    virtual void set_tolerance(double tol) { eps_ = valid_tolerance(tol, message_tag()); }

    /**
     * @brief Set the random seed for reproducible tie-breaking. Virtual: the augmented wrappers forward
     * it to their inner solver, whose engine breaks the ties.
     *
     * @param seed As CTSolverOptions::tie_seed: in [0, 2^32 - 1] a fixed seed, below 0 one that is drawn from
     *             std::random_device.
     *
     * @throws std::invalid_argument if @p seed exceeds 2^32 - 1 (the engine stays).
     */
    virtual void set_tie_seed(long long seed) { take_tie_seed(seed, message_tag()); }

    /** @brief Sets the thread budget of the solver's own regions (CTSolverOptions::n_threads). Virtual: the
     *  augmented wrappers forward it to their inner solver.
     *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
    virtual void set_num_threads(int n_threads) { n_threads_ = resolve_thread_budget(n_threads, message_tag()); }

    /** @brief Returns the thread budget of the solver's own regions, at least 1. */
    [[nodiscard]] int get_num_threads() const noexcept { return n_threads_; }

    /** @brief Get the current random engine state (for serialization and reporting). Virtual: the augmented
     *  wrappers return the engine of their inner solver, which breaks the ties. */
    virtual const std::mt19937& get_rng() const noexcept { return rng_; }

    /**
     * @brief Configure the exchangeability-calibrated random tie-break for
     *        greedy candidate selection (CT-OMP family).
     *
     * @details When alpha > 0 and the step's top candidate j* is a real
     * predictor, the inactive real predictors k with |corr(x_j*, x_k)| >=
     * floor whose correlation-with-residual gap to the maximum lies within
     * alpha * ||x_j* -/+ x_k|| * ||r|| / sqrt(n) (the noise scale of the
     * pairwise ranking) are treated as statistically exchangeable with j*,
     * and ONE member of that set is picked uniformly at random (tie-break
     * RNG). Dummy picks are never randomized, so the dummy budget /
     * early-stop semantics are unchanged. The complex band uses the
     * Hermitian-dot MODULUS |x_j^H x_k| — the phase-blind generalization
     * of the reference's sign-blind |dot| (the |c| ranking is phase-blind).
     *
     * Purpose: CT-OMP picks the same member of a correlated group in most
     * experiments, and the penalty of T-Rex+DA then has no spread of votes to
     * read. The band draws one of the members that the data cannot tell apart.
     * The evidence stands in ctrex_da.hpp.
     * A CTRexDAControl sets alpha = 0.25, which CT-OMP reads. The default solver of T-Rex+DA is CT-LARS.
     * Default of a solver: 0 = off (a step keeps its picks). Virtual: the augmented
     * wrappers forward it to their inner solver (the LARS family never
     * reads the band).
     *
     * @param alpha Band width in units of the pairwise noise sd, >= 0 and finite (0: off).
     * @param floor Minimum |correlation| for exchangeability candidates, in
     *              [0, 1) (default 0.5).
     *
     * @throws std::invalid_argument if @p alpha is negative or not finite, or
     *         @p floor lies outside [0, 1), NaN included (the band stays unchanged).
     */
    virtual void set_exchangeable_tie(double alpha, double floor = 0.5) {
        take_tie_band(alpha, floor, message_tag());
    }

    // ==========================================================================
    // Pure Virtual Interface
    // ==========================================================================
    /**
     * @brief Execute a single step of the solver.
     *
     * @param T_stop The maximum number of dummy variables to include into the active set.
     * @param early_stop If true, the solver may stop early. Otherwise, the full path is computed.
     */
    virtual void execute_step(std::size_t T_stop = 0, bool early_stop = true) = 0;

    /** @brief Return the type of the solver as a string. */
    virtual std::string solver_type_to_string() const = 0;

    // ==========================================================================
    // Unified Public API
    // ==========================================================================
    /**
     * @brief Return the estimated complex regression coefficients at a given step.
     *
     * @param step Path step in [0, number of steps]; -1 reads the last step.
     *
     * @throws std::out_of_range for any other step, std::logic_error for a solver without a path.
     */
    virtual Eigen::VectorXcd get_beta(int step = -1) const;

    /** @brief Return the estimated complex intercept at a given step, 0 for every step without an intercept.
     *  With one it takes the steps of get_beta() and throws for another step as get_beta() does. */
    virtual Scalar get_intercept(int step = -1) const;

    /** @brief Return the sparse coefficient path on the original scale, all
     *  steps in one object. Consumers that genuinely need a matrix call
     *  .dense() at the call site, making the O(p_total x steps) allocation
     *  visible where it is paid. */
    virtual SparseBetaPath get_beta_path() const;

    /** @brief Return the estimated Mallow's Cp values at each step. */
    virtual std::vector<double> get_cp() const;

    /** @brief Return the estimated Mallow's Cp values at each step with provided sigma squared. */
    std::vector<double> get_cp(double sigma_hat_sq) const;

    /** @brief Returns whether this solver holds the caller's X and D preprocessed in place. A solver built
     *  with normalize or intercept is such a writer: it claims both matrices until restore() or its
     *  destruction, which write them back, and a second writer on a claimed matrix throws. A reader (both
     *  flags off) and a loaded solver never write or claim. */
    [[nodiscard]] bool holds_preprocessed() const noexcept { return holds_preprocessed_.value; }

    /**
     * @brief Reverse the in-place preprocessing (centering/scaling) applied to
     * the design matrices at construction, and release the claims on them.
     *
     * @details Idempotent: only the object whose preprocessing is in effect
     * writes back, once. A no-op for readers (normalize = false, intercept = false), the
     * augmented wrappers (they standardize own copies), a loaded solver and a
     * moved-from object. Afterwards execute_step() throws until reconnect() binds matrices.
     * The write-back runs through the views of the solver, so X and D must still be alive. The response
     * of the caller was never written, because the constructor centers a copy of it.
     */
    void restore() const;

    /**
     * @brief Reconnect the solver with new data matrices.
     *
     * @details X and D have to hold the values that the state of the solver fits, also after restore(): a solver
     * with normalize or intercept standardized them in place, so it needs the standardized columns. Another
     * standardized matrix is not detected, and a solver with both flags off checks nothing. The two solvers by row
     * augmentation run on own copies and take any columns.
     *
     * @param X Reference to the new design matrix (n x p); n must equal the length of the solver's
     *          response (any n for a solver without one, the augmented wrappers).
     * @param D Reference to the new dummy design matrix (n x num_dummies).
     *
     * @throws std::invalid_argument if a dimension differs, if the solver standardized its columns and those of X
     *         or D are not standardized, or if a writer that holds X and D preprocessed is given other matrices:
     *         it writes back through its views. The solver stays as it was.
     */
    void reconnect(Eigen::Map<Eigen::MatrixXcd>& X, Eigen::Map<Eigen::MatrixXcd>& D) {
        bind_columns(X, D, /*at_load=*/false);
    }

    // --- Inline Getters (no explicit inline attribute necessary) ---
    /** @brief Return the residual sum of squares at each step. */
    const std::vector<double>& get_rss() const noexcept { return rss_; }

    /** @brief Return the R-squared values at each step. */
    const std::vector<double>& get_r2() const noexcept { return r2_; }

    /** @brief Return the degrees of freedom at each step. */
    const std::vector<std::size_t>& get_dof() const noexcept { return dof_; }

    /** @brief Return the complex residuals of the n data rows at the current step, y minus the fit on the
     *  scale of the solver. The penalty rows that an elastic net carries behind them, on an implicit or on a
     *  built augmented system, are left out, so the squared norm is the RSS of the step. */
    Eigen::VectorXcd get_residuals() const {
        return r_.head(std::max<Eigen::Index>(r_.size() - num_penalty_rows(), 0));
    }

    /**
     * @brief Return the actions taken at each step.
     *
     * @details Entries are signed and 1-based: +(j + 1) records the entry of
     * the 0-based variable j, and -(j + 1) its refusal as collinear. The
     * 0-based index of an entry a is |a| - 1.
     */
    const std::vector<std::vector<int>>& get_actions() const noexcept { return actions_; }

    /** @brief Return the indices of the active variables at the current step, in the order of their entry. */
    const std::vector<std::size_t>& get_actives() const noexcept { return actives_; }

    /** @brief Return the indices of the inactive variables at the current step. */
    const std::vector<std::size_t>& get_inactives() const noexcept { return inactives_; }

    /** @brief Return the indices of all variables dropped so far: without variation, or refused as collinear. */
    const std::vector<std::size_t>& get_dropped_indices() const noexcept { return dropped_indices_; }

    /** @brief The floor of the rank test of a new column, relative to its squared norm. The squared pivot
     *  is a difference of two numbers near that norm. For a column that depends on the active ones it is
     *  rounding of some machine epsilons times the squared weights of the dependence, so a threshold of one
     *  machine epsilon decides by the last bit. */
    static constexpr double rank_tolerance_floor = 1e-12;

    /** @brief The tie tolerance of the path solvers, no option: an inactive column whose correlation modulus lies
     *  within 2^-32 of the level, relative to it, is tied. The step then has the length 0, and the column joins
     *  in the next step. So the order in which tied columns join does not change the path. Of exact copies one
     *  joins without a penalty and the others are refused, see draw_among_copies(). CT-OMP admits the columns
     *  within tol of the largest correlation in one step. */
    static constexpr double correlation_tie_tolerance = 0x1p-32;

    /** @brief Return the number of active variables at the current step. */
    std::size_t get_num_actives() const noexcept { return actives_.size(); }

    /** @brief Return the starting index of dummy variables. */
    std::size_t get_dummy_start_index() const noexcept { return dummy_start_index_; }

    /** @brief Return the number of active dummy variables at the current step. */
    std::size_t get_num_active_dummies() const noexcept { return num_active_dummies_; }

    /** @brief Return the number of steps taken so far. */
    std::size_t get_num_steps() const noexcept { return current_step_; }

    /** @brief Return whether the solver is currently connected to data. */
    bool is_connected() const noexcept { return is_connected_; }

    /** @brief Return the indices of active predictor variables at the current step. */
    std::vector<std::size_t> get_active_predictor_indices() const;

    /** @brief Return the indices of active dummy variables at the current step. */
    std::vector<std::size_t> get_active_dummy_indices() const;

    /**
     * @brief Return all warnings recorded so far (dropped columns, collinear
     * rejections, numerical issues). Warnings are always recorded and printed
     * to the warning stream regardless of the verbose flag.
     */
    const std::vector<std::string>& get_warnings() const noexcept { return warnings_; }

    /** @brief Clear the recorded warnings. */
    void clear_warnings() noexcept { warnings_.clear(); }

protected:
    // ==========================================================================
    // Unified Internal Tools
    // ==========================================================================

    /** @brief Encode the addition of 0-based variable @p j for actions_
     *  (signed and 1-based, see get_actions()). */
    static constexpr int action_add(std::size_t j) noexcept {
        return static_cast<int>(j) + 1;
    }

    /** @brief Encode the refusal of the collinear 0-based variable @p j for actions_
     *  (signed and 1-based, see get_actions()). */
    static constexpr int action_drop(std::size_t j) noexcept {
        return -(static_cast<int>(j) + 1);
    }

    /**
     * @brief Unified index management. Returns an Eigen::Ref to the correct
     * column from either X_ or D_ with zero copy overhead.
     *
     * @param j The unified column index (0 to p_original + num_dummies - 1).
     *
     * @return A reference to the j-th column of X_ if j < p_original.
     */
    inline Eigen::Ref<const Eigen::VectorXcd> get_column(std::size_t j) const {
        if (j < p_original_) {
            return X_->col(static_cast<Eigen::Index>(j));
        } else {
            return D_->col(static_cast<Eigen::Index>(j - p_original_));
        }
    }

    /** @brief 1 when the model carries an intercept, fitted by this solver (intercept_) or removed by the
     *  centering of the caller (precentered_), else 0. The row bound effective_n_, the degrees of freedom
     *  and Cp count it. */
    [[nodiscard]] std::size_t intercept_dof() const noexcept { return (intercept_ || precentered_) ? 1 : 0; }

    /** @brief Returns the penalty that acts on the columns as the solver runs on them. lambda2 is stated for columns
     *  of norm 1, so it is @p lambda2 times the squared norm that the own scaling gives every column: 1 under L2,
     *  n - 1 under ZSCORE. Without normalize the columns are the caller's, and nothing is converted. It reads
     *  serialized fields alone, so a loaded solver converts alike.
     *  @throws std::invalid_argument if the product is not finite. */
    [[nodiscard]] double lambda2_on_the_columns(double lambda2) const;

    /** @brief Returns the norm that the own scaling gives every column: 1 under L2, sqrt(n - 1) under ZSCORE, and
     *  1 without normalize, where the columns are the caller's. A level on columns of norm 1 is the level of the
     *  solver over this norm. */
    [[nodiscard]] double norm_of_the_columns() const { return std::sqrt(lambda2_on_the_columns(1.0)); }

    /** @brief Returns the number of penalty rows that follow the n data rows in r_: 0 here, overridden by a
     *  solver that runs on an augmented system. */
    [[nodiscard]] virtual Eigen::Index num_penalty_rows() const noexcept { return 0; }

    /** @brief The preprocessing of a writer, part of its constructor: refuses entries that are not finite,
     *  claims X and D and standardizes them in place with standardize_blocks(). */
    void preprocess();

    /** @brief The standardization alone, in place and without a claim, a check of the entries or a warning: X
     *  (n x p), then D (n x num_dummies), then the centering of y. The statistics and the drop set go into this
     *  solver, the drops of D behind p. A solver by row augmentation runs it on its own copies. */
    void standardize_blocks(Eigen::Ref<Eigen::MatrixXcd> X, Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y);

    /** @brief Logs one warning per column that standardize_blocks() dropped. */
    void log_dropped_columns() const;

    /** @brief Writes the progress header of a new sequence under the tag of the solver, with the n data rows
     *  and the numbers of columns. The constructor of the solver that is built calls it. */
    void log_sequence_header() const;

    /**
     * @brief Checks the shape of a design: X has at least one row and one column, y has one entry per
     * row of X, D has the rows of X, and an intercept needs at least two rows.
     *
     * @throws std::invalid_argument naming @p owner when a check fails.
     */
    void validate_design(const Eigen::Map<Eigen::MatrixXcd>& X,
                        const Eigen::Map<Eigen::MatrixXcd>& D,
                        const Eigen::Map<Eigen::VectorXcd>& y,
                        bool intercept,
                        const std::string& owner) const;

    /**
     * @brief Returns @p tol when it is positive and finite.
     *
     * @throws std::invalid_argument naming @p owner otherwise.
     */
    double valid_tolerance(double tol, const std::string& owner) const;

    /**
     * @brief Returns @p n_threads when it is at least 1.
     *
     * @throws std::invalid_argument naming @p owner otherwise.
     */
    int resolve_thread_budget(int n_threads, const std::string& owner) const;

    /**
     * @brief Checks the band of set_exchangeable_tie() and takes it. A constructor calls it with the band of
     * its options, before the solver knows its tag.
     *
     * @throws std::invalid_argument naming @p owner if @p alpha is negative or not finite, or @p floor lies
     *         outside [0, 1).
     */
    void take_tie_band(double alpha, double floor, const std::string& owner);

    /** @brief Checks the seed of set_tie_seed() and seeds the tie-break engine, as take_tie_band() does it.
     *  @throws std::invalid_argument naming @p owner if @p tie_seed exceeds 2^32 - 1. */
    void take_tie_seed(long long tie_seed, const std::string& owner);

    /** @brief Returns whether @p alpha is a width of the tie band: finite and not negative. The rule of
     *  take_tie_band() and of the check of a load. */
    [[nodiscard]] static bool is_tie_alpha(double alpha) noexcept;

    /** @brief Returns whether @p floor is a floor of the tie band: in [0, 1). The rule of take_tie_band() and of
     *  the check of a load. */
    [[nodiscard]] static bool is_tie_floor(double floor) noexcept;

    /** @brief Returns the team size of a region with @p work matrix entries under the budget of the solver:
     *  1 for a budget of 1, below the work threshold and inside a team of the caller, else the budget. */
    [[nodiscard]] int threads_for(double work) const noexcept;

    /** @brief Refuses the matrix @p M of the caller, "X" or "D" as @p which says, with a non-finite entry (real
     *  or imaginary part), whose column a standardization turns into NaN. With @p on_a_copy the text says that
     *  the solver standardizes a copy and not M itself.
     *  @throws std::invalid_argument naming the first such entry (0-based indices). */
    void refuse_non_finite(const char* which, const Eigen::Ref<const Eigen::MatrixXcd>& M,
                           bool on_a_copy = false) const;

    /** @brief Refuses a response with a non-finite entry (real or imaginary part), which leaves no finite
     *  correlation for the path. Throws std::invalid_argument that names the first such entry (0-based). */
    void refuse_non_finite(const Eigen::Ref<const Eigen::VectorXcd>& y) const;

    /** @brief Writes X and D back through the stored views if this solver holds them preprocessed, and
     *  releases its claims. Does nothing otherwise. */
    void write_back_owned_buffers() const noexcept;

    /** @brief Returns the text of the refusal of a writer on a matrix (@p which: "X" or "D") that another
     *  live writer holds. */
    std::string writer_claim_message(const char* which) const;

    /**
     * @brief Logs a warning when @p which was standardized before this solver standardized it again: under
     * intercept every mean is zero relative to the root mean square @p rms of its column, and under
     * normalize every scale is 1, both within 1e-10.
     */
    void warn_if_already_preprocessed(const char* which, const Eigen::VectorXcd& means,
                                      const Eigen::VectorXd& scales, const Eigen::VectorXd& rms) const;

    /** @brief Validate that the solver is connected to data. */
    void validate_connected() const;

    /** @brief Refuses a step of a solver without data.
     *  @throws std::logic_error with the text of an unconnected solver, in every case. */
    [[noreturn]] void refuse_without_data() const;

    /** @brief Initialize inactives_ to all predictor indices not in dropped_indices_. */
    void initialize_inactives();

    // ============================================================================
    // Beta Path Storage (sparse)
    // ============================================================================

    /**
     * @brief Reset the sparse path storage and record the all-zero step 0.
     * Call once at the end of construction.
     */
    void init_beta_path_storage();

    /** @brief Returns the path column of @p step: the step itself, and the last one for -1. Virtual: the
     *  augmented wrappers read the path of their inner solver.
     *  @throws std::out_of_range for any other step, std::logic_error without a path, both naming @p method. */
    virtual std::size_t checked_path_step(int step, const char* method) const;

    /** @brief Current coefficient of global variable @p j (0 if not in support). */
    Scalar running_beta(std::size_t j) const;

    /**
     * @brief Mutable reference to the coefficient of global variable @p j,
     * inserting a zero entry if @p j is not yet in the support.
     */
    Scalar& running_beta_ref(std::size_t j);

    /** @brief Clear the running support (all coefficients exactly zero). */
    void clear_running_beta();

    /**
     * @brief Replace the running coefficients with values over the given
     * indices (full-refit solvers).
     *
     * @param idx Global variable indices (typically actives_).
     * @param values Coefficients aligned with idx.
     */
    void set_running_beta(const std::vector<std::size_t>& idx,
                        const Eigen::Ref<const Eigen::VectorXcd>& values);

    /**
     * @brief Snapshot the running coefficients as the next recorded path step.
     * Call exactly once per recorded step, AFTER all same-step mutations.
     */
    void record_beta_step();

    /** @brief Divides every value of a sparse path by its column scale under normalize_. Does nothing without
     *  scales. */
    void scale_sparse_path(SparseBetaPath& path) const;

    /** @brief Divides dense coefficients (p_original + num_dummies) by their column scales under normalize_.
     *  Does nothing without scales. */
    void scale_coefficients(Eigen::VectorXcd& coef) const;

    // ============================================================================
    // Tools of the solvers by row augmentation
    // ============================================================================

    /** @brief Copies the diagnostics of an inner solver into this one, its drop set included, which starts with
     *  the own drops. The RSS and R2 are left out, because the inner ones count the penalty rows. The inner
     *  warnings behind the first @p warnings_taken are appended to the own ones and counted there. */
    void mirror_diagnostics(const CTSolverBase& inner, std::size_t& warnings_taken);

    /** @brief Checks the tolerance and the tie band that a load read, by the rules of the constructor.
     *  @throws std::runtime_error naming the first field that does not fit (misfit()). */
    void check_loaded_settings() const;

    /** @brief Checks the standardization that a load read against the sizes p and L that it read.
     *  @throws std::runtime_error naming the first field that does not fit (misfit()). */
    void check_loaded_standardization() const;

    /** @brief The common part of reconnect() and load(): checks X and D against the state and binds them. @p at_load
     *  names the call in the texts.
     *  @throws std::invalid_argument as reconnect() does, before the solver changes. */
    void bind_columns(Eigen::Map<Eigen::MatrixXcd>& X, Eigen::Map<Eigen::MatrixXcd>& D, bool at_load);

    /** @brief Refuses raw columns. Under normalize_ the scale of a column of X and D is 1 within 1e-6, under
     *  intercept_ its mean is 0 within 1e-6 of its root mean square and the rounding of the mean that was
     *  subtracted. A column of dropped_indices_ is left out. Does nothing for a reader.
     *  @throws std::invalid_argument with the first column that is not standardized. */
    void refuse_raw_columns(const Eigen::Map<Eigen::MatrixXcd>& X, const Eigen::Map<Eigen::MatrixXcd>& D,
                            bool at_load) const;

    /** @brief Returns the error of a load whose field @p field holds a value that no solver of the sizes of the
     *  archive writes: a wrong size, or a value that is wrong in itself. It has no tag: run_load() adds it. */
    std::runtime_error misfit(const char* field) const;

    /** @brief Returns the error of a load of a file that names the solver @p name and not this one. A name that is
     *  empty or holds another sign than a letter or a digit is none. It has no tag: run_load() adds it. */
    std::runtime_error foreign_file(const std::string& name) const;

    /** @brief Returns the tie-break engine that an archive holds as @p text. The form belongs to the C++ standard
     *  library: libstdc++ writes the 624 words of the state and its position, libc++ and MSVC the words alone.
     *  @throws std::runtime_error for a text that this library does not write. It has no tag: run_load() adds it. */
    std::mt19937 engine_of(const std::string& text) const;

    /** @brief Runs @p load, the reading of an archive into this solver.
     *  @throws std::runtime_error with the tag of this solver and @p source for every error of @p load: a cut
     *  file, a length that the file does not hold, a field that does not fit. */
    template <typename Load>
    void run_load(const std::string& source, Load&& load) const {
        try {
            std::forward<Load>(load)();
        } catch (const std::exception& e) {
            throw std::runtime_error(
                concat_msg(message_tag(), ": ", source, ": the file is cut, damaged or of another solver: ", e.what()));
        }
    }

    /** @brief The commit of a load: moves what serialize_standardization() and mirror_diagnostics() put into
     *  @p loaded into this solver. It only moves, so it does not throw. The thread budget stays, because it is
     *  no part of an archive. */
    void take_loaded_state(CTSolverBase& loaded) noexcept;

    // ============================================================================
    // Correlation Utilities
    // ============================================================================

    /**
    * @brief Initialize correlations_ as X^H y over all inactive columns.
    * Called once in the constructor after preprocessing.
    */
    void initialize_correlations();

    /** @brief Finds the inactive columns tied at the largest correlation modulus: returns that modulus and every
     *  column within eps_ times it. Virtual, so a descendant can choose its ties another way.
     *  @return {Cmax, tied_indices} */
    virtual std::pair<double, std::vector<std::size_t>>
        find_tied_max_correlations() const;

    /** @brief Returns whether the path is at its end: the level @p Cmax is zero within rounding, that is at
     *  most 100 * eps_ times the level at which the path started. Before the first step it notes that level.
     *  A response in other units ends its path at the same step. */
    [[nodiscard]] bool path_at_its_end(double Cmax) noexcept {
        if (actions_.empty()) { first_level_ = Cmax; }
        return level_is_zero(Cmax);
    }

    /** @brief Returns whether a level, a largest correlation modulus, is zero within rounding: at most
     *  100 * eps_ times the level at which the path started. */
    [[nodiscard]] bool level_is_zero(double level) const noexcept { return level <= 100 * eps_ * first_level_; }

    /** @brief Returns whether a level by the running numbers of a path may be zero, so that an exact check is worth
     *  its passes over the design. The bound opens the check and decides nothing. It is sqrt(eps_) times the first
     *  level, at least twice the bound of level_is_zero(), and at least the rounding of the running numbers, which
     *  grows with the condition of the active columns. */
    [[nodiscard]] bool level_may_be_zero(double level) const noexcept {
        // The squared ratio of the pivots stands for the condition of the Gram matrix, which exceeds it
        const auto pivots = R_.diagonal().real();
        const double ratio = pivots.maxCoeff() / pivots.minCoeff();
        const double rounding = 1e4 * std::numeric_limits<double>::epsilon() * ratio * ratio;
        return level <= std::max({std::sqrt(eps_), 200 * eps_, rounding}) * first_level_;
    }

    /** @brief The most projections of one residual in level_off_the_actives(). At a correlation of 1 - 1e-8 four
     *  are enough, and the closer the active columns come to dependence, the less a projection removes. */
    static constexpr int most_projections = 20;

    /** @brief Projects a residual off the active columns by the Cholesky factor, as long as a projection halves what
     *  is left in their span, and at most @p limit times. The functions are those of level_off_the_actives(). */
    template <typename Correlation, typename Subtraction>
    void project_off_the_actives(const Correlation& correlation, const Subtraction& subtract, int limit) const {
        const auto num_actives = static_cast<Eigen::Index>(actives_.size());
        Eigen::VectorXcd in_actives(num_actives);
        double before = 0.0;
        for (int round = 0; round < limit; ++round) {
            for (Eigen::Index k = 0; k < num_actives; ++k) {
                in_actives(k) = correlation(actives_[static_cast<std::size_t>(k)]);
            }
            const double left = in_actives.cwiseAbs().maxCoeff();
            if (round > 0 && left >= 0.5 * before) { return; }
            before = left;

            const Eigen::VectorXcd correction = backsolve(R_, backsolve_adjoint(R_, in_actives));
            for (Eigen::Index k = 0; k < num_actives; ++k) {
                subtract(actives_[static_cast<std::size_t>(k)], correction(k));
            }
        }
    }

    /** @brief Returns the largest correlation modulus of an inactive column with a residual projected off the active
     *  columns. The caller hands over the running residual of the full step. Where its level is not zero, the
     *  response takes its place, because the running residual holds the rounding of all steps. @p correlation (j)
     *  reads the correlation of column j with the residual, @p subtract (j, c) subtracts c times column j from it,
     *  and @p start_over () sets it to the response of the system. */
    template <typename Correlation, typename Subtraction, typename StartOver>
    [[nodiscard]] double level_off_the_actives(const Correlation& correlation, const Subtraction& subtract,
                                               const StartOver& start_over) const {
        // A pass over the design, serial: it runs only behind level_may_be_zero()
        const auto level_now = [&] {
            double level = 0.0;
            for (const std::size_t j : inactives_) { level = std::max(level, std::abs(correlation(j))); }
            return level;
        };
        project_off_the_actives(correlation, subtract, 1);
        const double level = level_now();
        if (level_is_zero(level)) { return level; }

        start_over();
        project_off_the_actives(correlation, subtract, most_projections);
        return level_now();
    }

    /**
     * @brief Refresh correlations_ as X^H r over all inactive columns.
     * Shared full-recompute helper.
     */
    void refresh_inactive_correlations();

    // ============================================================================
    // Hermitian Cholesky update
    // ============================================================================

    /**
     * @brief Cholesky rank-1 update adding xnew to the active set factor R.
     *
     * @details The Hermitian Gram matrix satisfies G = R^H R with R upper
     * triangular and real positive diagonal. The new column is
     * r = R^-H g with g_k = x_k^H x_new, and the new pivot
     * rpp = sqrt(|x_new|^2 - r^H r) (real).
     *
     * Default implementation covers the standard unpenalized case.
     * Override in penalized variants to incorporate an L2 penalty term into
     * the pivot computation.
     *
     * @param xnew  New column to incorporate (from get_column(j)).
     * @param eps   Numerical tolerance for collinearity detection (see depends_on_the_actives()).
     *
     * @return      Updated (k+1 x k+1) upper-triangular Cholesky factor, or the present one for a column
     *              that it refuses. last_update_R_rank_ tells the two apart.
     */
    virtual Eigen::MatrixXcd update_R(const Eigen::Ref<const Eigen::VectorXcd>& xnew, double eps);

    /** @brief Returns whether a new column adds no direction to the active ones: the squared pivot
     *  @p rpp_sq of its Cholesky update lies below max(tol, rank_tolerance_floor) times its squared norm
     *  @p xtx. A tolerance above the floor makes the test stricter. */
    static bool depends_on_the_actives(double rpp_sq, double xtx, double tol) noexcept {
        return rpp_sq < std::max(tol, rank_tolerance_floor) * xtx;
    }

    /** @brief Returns the joining time of an inactive column as a fraction t of the full step Cmax / A_A. With
     *  alpha = a_j / A_A and kappa = c_j / Cmax it is the first t > 0 with |kappa - t alpha| = 1 - t, and 0 for
     *  a column that is tied within correlation_tie_tolerance. It is 1, the full step, for a column whose
     *  correlation falls with the level (kappa = alpha): that column never joins. */
    static double joining_fraction(Scalar alpha, Scalar kappa) noexcept {
        // A tied column gives the step the length 0, whichever way its correlation moves
        constexpr double tied_from = (1.0 - correlation_tie_tolerance) * (1.0 - correlation_tie_tolerance);
        if (std::norm(kappa) >= tied_from) { return 0.0; }

        // The squared equation qa t^2 + qb t + qc = 0 with qc < 0
        const double qa = std::norm(alpha) - 1.0;
        const double qb = 2.0 * (1.0 - std::real(std::conj(alpha) * kappa));
        const double qc = std::norm(kappa) - 1.0;
        const double root = std::sqrt(std::max(qb * qb - 4.0 * qa * qc, 0.0));
        // The column moves towards the level (no division by qa). Else it moves away first and returns: then
        // |alpha| > 1 and qa > 0
        const double t = (qb > 0.0) ? -2.0 * qc / (qb + root) : (-qb + root) / (2.0 * qa);
        if (t <= 0.5) { return t; }

        // In the second half of the step the root above cancels, most at the full step. There |alpha| < 3,
        // and the rest of the step is computed without cancellation
        return 1.0 - rest_of_full_step(alpha, kappa);
    }

    /** @brief Returns the rest s = 1 - t of the full step at which an inactive column joins, from its excess
     *  e = kappa - alpha at the full step: the root in [0, 1) of qa s^2 + 2 h s + |e|^2 = 0 with
     *  qa = |alpha|^2 - 1 and h = Re(conj(alpha) e). No term cancels where the step reaches least squares
     *  (e = 0). For |alpha| far above 1 the excess loses kappa, so joining_fraction() asks only above t = 0.5. */
    static double rest_of_full_step(Scalar alpha, Scalar kappa) noexcept {
        const Scalar excess = kappa - alpha;
        const double e2 = std::norm(excess);
        const double qa = std::norm(alpha) - 1.0;
        const double h = std::real(std::conj(alpha) * excess);
        // The root as |e|^2 over root - h. That denominator is 0 only where the excess is 0: the full step
        const double denominator = std::sqrt(std::max(h * h - qa * e2, 0.0)) - h;
        return denominator > 0.0 ? e2 / denominator : 0.0;
    }

    // ==========================================================================
    // Triangular Solvers (stateless)
    // ==========================================================================

    /**
     * @brief Solve R x = b for x (upper-triangular, R n x n, complex).
     *
     * @param R Upper-triangular matrix (Cholesky factor).
     * @param b Right-hand side vector.
     *
     * @return Solution vector x.
     *
     * @note Uses Eigen's triangular solve; throws if singular/ill-conditioned.
     */
    static Eigen::VectorXcd backsolve(const Eigen::Ref<const Eigen::MatrixXcd>& R,
                                      const Eigen::Ref<const Eigen::VectorXcd>& b);

    /**
     * @brief Solve R^H x = b for x (adjoint solve; R upper-triangular, n x n).
     *
     * @details Complex analogue of the real transpose solve: with G = R^H R,
     * the two-solve sequence backsolve(R, backsolve_adjoint(R, b)) computes
     * G^-1 b.
     *
     * @param R Upper-triangular matrix (Cholesky factor).
     * @param b Right-hand side vector.
     *
     * @return Solution vector x.
     */
    static Eigen::VectorXcd backsolve_adjoint(const Eigen::Ref<const Eigen::MatrixXcd>& R,
                                             const Eigen::Ref<const Eigen::VectorXcd>& b);


    // ==========================================================================
    // Tie Handling
    // ==========================================================================

    /** @brief Random engine for tie-breaking dummy selection at T_stop boundary. */
    std::mt19937 rng_{std::random_device{}()};

    /**
     * @brief Prune tied dummy candidates to respect T_stop budget.
     *
     * @details If new_vars contains more dummy entries than the remaining budget
     * (T_stop - num_active_dummies_), a random subset of size `budget` is retained.
     * Real predictor ties are never pruned.
     * No-op if early_stop is false, T_stop is 0, or new_vars has <= 1 entry.
     *
     * @param new_vars
     * @param T_stop
     * @param early_stop
     */
    void prune_tied_dummies(std::vector<std::size_t>& new_vars,
                          std::size_t T_stop,
                          bool early_stop);

    /** @brief Exchangeable-tie band width in pairwise-noise sd units
     *  (0 = off; see set_exchangeable_tie()). */
    double exch_tie_alpha_{0.0};

    /** @brief Minimum |correlation| for exchangeable-tie candidates. */
    double exch_tie_floor_{0.5};

    /**
     * @brief Replace the step's additions with one random member of the
     *        exchangeable tie set (greedy solvers; see set_exchangeable_tie()).
     *
     * @details No-op when exch_tie_alpha_ <= 0, when new_vars is empty, or
     * when the top candidate is a dummy. Otherwise, if at least one
     * inactive real predictor is exchangeable with the top candidate
     * (|corr| >= exch_tie_floor_ and gap within the noise band), new_vars
     * is replaced by a single uniformly drawn member of the tie set. Uses
     * rng_, so user-seeded runs remain reproducible via set_tie_seed(). The exact
     * copies of the top candidate stay out, draw_among_copies() draws them.
     *
     * Call AFTER prune_tied_dummies() and BEFORE the active-set update.
     *
     * @param new_vars Step additions proposed by find_tied_max_correlations().
     */
    void apply_exchangeable_tie_break(std::vector<std::size_t>& new_vars);

    /** @brief Returns the inactive original variable @p j and its exact copies, ascending. A copy is an inactive
     *  original variable of the same length, also with another phase, that the rank test depends_on_the_actives()
     *  refuses beside it, so also one in single precision. */
    std::vector<std::size_t> exact_copies_of(std::size_t j) const;

    /**
     * @brief Replaces every original variable of new_vars that has exact copies by one uniformly drawn copy.
     * @details The last bits would pick the same copy in every random experiment. Without a copy nothing is drawn
     * from rng_, see exact_copies_of().
     *
     * The last rule on new_vars, BEFORE the active-set update, in CT-LARS and CT-OMP, which admit one copy, and in
     * the elastic nets at lambda2 = 0. With a penalty CT-ENET admits all copies, and CT-IENET one or two of a group.
     */
    void draw_among_copies(std::vector<std::size_t>& new_vars);

    // ==========================================================================
    // Logging utilities
    // ==========================================================================

    /**
    * @brief Log a message.
    *
    * @param msg The message to log.
    */
    void log_msg(const std::string& msg) const;

    /**
    * @brief Log a warning message.
    *
    * @details Warnings are printed to the warning stream unconditionally
    * (NOT gated by verbose_) and recorded in warnings_ for programmatic
    * retrieval via get_warnings().
    *
    * @param msg The warning message to log.
    */
    void log_warning(const std::string& msg) const;

    /** @brief Recorded warnings (mutable: recording happens in const contexts). */
    mutable std::vector<std::string> warnings_{};

    /** @brief The owner in the text of a check that a constructor runs before the tag of the solver is known. */
    static constexpr const char* shared_check_owner = "CT-solver";

    /** @brief The tag that a wrapper or the constructor of a derived solver handed over, empty for a solver
     *  that speaks for itself. It is no part of a saved state, so a wrapper hands it over again after a load. */
    std::string message_tag_{};

    /** @brief Returns the tag in front of the errors and the warnings of this solver: its own type, or the
     *  tag of the solver that runs this one as its inner solver. */
    std::string message_tag() const { return message_tag_.empty() ? solver_type_to_string() : message_tag_; }

    /** @brief Lets an inner solver speak under the tag of the solver that runs it. */
    static void hand_over_message_tag(CTSolverBase& inner, std::string tag) { inner.message_tag_ = std::move(tag); }

    /**
    *@brief Log an informational message.
    *
    * @param msg The informational message to log.
    */
    void log_info(const std::string& msg) const;

    /**
     * @brief Concatenate multiple arguments into a single string message.
     *
     * @tparam Args The types of the arguments to concatenate.
     *
     * @param args The arguments to concatenate.
     * @return A string containing the concatenated arguments.
     */
    template<typename... Args>
    std::string concat_msg(Args&&... args) const {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        (oss << ... << args);
        return oss.str();
    }

    // ==========================================================================
    // Base Serialization
    // ==========================================================================

    friend class cereal::access;

    /**
     * @brief Shared implementation for the per-solver save() methods.
     *
     * @tparam Derived Concrete solver type. Cereal resolves the serialize
     * template on the STATIC type at the archive call site, so the derived
     * object must be passed explicitly (no virtual dispatch).
     */
    template <typename Derived>
    void save_impl(const Derived& self, const std::string& filename) const {
        std::ofstream ofs(filename, std::ios::binary);
        if (!ofs.is_open()) {
            throw std::runtime_error(
                concat_msg(message_tag(), ": save(): cannot open '", filename, "' for writing."));
        }
        cereal::PortableBinaryOutputArchive oarchive(ofs);
        oarchive(self);
        log_info(concat_msg("[", solver_type_to_string(), "] saved to '", filename, "'"));
    }

    /** @brief Shared implementation for the per-solver static load() methods:
     *  default-construct, deserialize, and reconnect to the given maps. Every
     *  error of the reading carries the tag of the solver and the name of the file.
     *  @throws std::invalid_argument for raw columns (refuse_raw_columns()). */
    template <typename Derived>
    static Derived load_impl(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXcd>& X,
                            Eigen::Map<Eigen::MatrixXcd>& D) {
        Derived solver;
        std::ifstream is(filename, std::ios::binary);
        if (!is.is_open()) {
            throw std::runtime_error(
                solver.concat_msg(solver.message_tag(), ": load(): cannot open '", filename, "' for reading."));
        }
        solver.run_load(solver.concat_msg("load() of '", filename, "'"), [&] {
            ctrex::cutils::serialization::CheckedInputArchive iarchive(is);
            iarchive(solver);
            solver.check_loaded_standardization();
        });
        solver.bind_columns(X, D, /*at_load=*/true);
        return solver;
    }

    /**
     * @brief Serialize all necessary data members to reconstruct the solver's state.
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     *
     * @note X_ and D_ are not serialized and must be reconnected after deserialization.
     *
     * @throws std::runtime_error on a load of a file of another solver, of a tie-break engine that this C++
     * standard library does not write, and of a tolerance or a tie band that no solver writes.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        serialize_name(archive);

        // Enums pass through a local int (reinterpret_cast aliasing is UB);
        // the assignments after archive() apply loaded values and are no-op
        // round-trips on save.
        int scaling_mode = static_cast<int>(scaling_mode_);

        archive(
            // Step tracking
            CEREAL_NVP(current_step_),

            // Solution path (sparse; beta_pos_ is rebuilt below)
            CEREAL_NVP(beta_path_sparse_),
            CEREAL_NVP(beta_idx_), CEREAL_NVP(beta_val_),
            CEREAL_NVP(actions_),
            CEREAL_NVP(rss_), CEREAL_NVP(r2_), CEREAL_NVP(dof_),

            // Active set
            CEREAL_NVP(actives_), CEREAL_NVP(inactives_),
            CEREAL_NVP(dropped_indices_), CEREAL_NVP(max_actives_),

            // Cholesky Factor
            CEREAL_NVP(R_),

            // Residuals and correlations
            CEREAL_NVP(y_), CEREAL_NVP(r_), CEREAL_NVP(correlations_),

            // Preprocessing
            CEREAL_NVP(normalize_), CEREAL_NVP(intercept_), CEREAL_NVP(precentered_),
            CEREAL_NVP(verbose_), cereal::make_nvp("scaling_mode", scaling_mode),
            CEREAL_NVP(X_means_), CEREAL_NVP(X_scales_),
            CEREAL_NVP(D_means_), CEREAL_NVP(D_scales_),
            CEREAL_NVP(y_mean_), CEREAL_NVP(effective_n_),

            // Numerics, tie-breaking, and diagnostics
            CEREAL_NVP(eps_), CEREAL_NVP(first_level_),
            CEREAL_NVP(exch_tie_alpha_), CEREAL_NVP(exch_tie_floor_)
        );
        serialize_engine(archive);
        archive(
            CEREAL_NVP(warnings_),

            // T-Solver specific
            CEREAL_NVP(num_dummies_), CEREAL_NVP(num_active_dummies_),
            CEREAL_NVP(p_original_), CEREAL_NVP(dummy_start_index_)
        );

        scaling_mode_ = static_cast<CTSolverScalingMode>(scaling_mode);

        // Rebuild the support lookup from the (de)serialized beta_idx_
        // (harmless no-op on save: rebuilding from unchanged beta_idx_).
        beta_pos_.clear();
        beta_pos_.reserve(beta_idx_.size());
        for (std::size_t s = 0; s < beta_idx_.size(); ++s) {
            beta_pos_[beta_idx_[s]] = s;
        }
        if constexpr (Archive::is_loading::value) { check_loaded_settings(); }
    }

    /** @brief Serializes the name of the solver, the first field of its file. It is the name of the object itself
     *  (solver_type_to_string()), so a derived solver, whose fields follow those of its base, is no file of the base.
     *  @throws std::runtime_error on a load of a file with another name or none. No other field is read then. */
    template<class Archive>
    void serialize_name(Archive& archive) const {
        const std::string own = solver_type_to_string();
        std::uint64_t length = own.size();
        archive(cereal::make_nvp("name_length", length));
        if constexpr (Archive::is_loading::value) {
            // A file of something else can state any length, so it is checked in front of the memory
            constexpr std::uint64_t longest_name = 64;
            std::string name(length <= longest_name ? static_cast<std::size_t>(length) : 0, '\0');
            archive(cereal::binary_data(name.data(), name.size()));
            if (name != own) { throw foreign_file(name); }
        } else {
            archive(cereal::binary_data(own.data(), own.size()));
        }
    }

    /** @brief Serializes the tie-break engine. std::mt19937 streams its full state as text, so the text goes
     *  through a string in the classic locale and a tie breaks alike after a load.
     *  @throws std::runtime_error on a load of a text that this C++ standard library does not write (engine_of()). */
    template<class Archive>
    void serialize_engine(Archive& archive) {
        std::string rng_state = concat_msg(rng_);
        archive(cereal::make_nvp("rng_state", rng_state));
        if constexpr (Archive::is_loading::value) { rng_ = engine_of(rng_state); }
    }

    /** @brief Serializes what a solver by row augmentation holds of its own beside its system: the tolerance,
     *  the tie band, the sizes, the flags, the scaling mode, the statistics of the standardization, the drop set
     *  and the warnings. Its diagnostics are those of the inner solver, which a load mirrors again. */
    template<class Archive>
    void serialize_standardization(Archive& archive) {
        // The enum passes through a local int, as in serialize()
        int scaling_mode = static_cast<int>(scaling_mode_);
        archive(
            CEREAL_NVP(eps_), CEREAL_NVP(exch_tie_alpha_), CEREAL_NVP(exch_tie_floor_),
            CEREAL_NVP(p_original_), CEREAL_NVP(num_dummies_),
            CEREAL_NVP(dummy_start_index_), CEREAL_NVP(effective_n_),
            CEREAL_NVP(normalize_), CEREAL_NVP(intercept_), CEREAL_NVP(precentered_),
            CEREAL_NVP(verbose_), cereal::make_nvp("scaling_mode", scaling_mode),
            CEREAL_NVP(X_means_), CEREAL_NVP(X_scales_),
            CEREAL_NVP(D_means_), CEREAL_NVP(D_scales_),
            CEREAL_NVP(y_mean_), CEREAL_NVP(dropped_indices_), CEREAL_NVP(warnings_)
        );
        scaling_mode_ = static_cast<CTSolverScalingMode>(scaling_mode);
    }
};

// ============================================================================
} // namespace ctrex::ctsolvers::ad

#endif /* CTSOLVERS_AD_CTSOLVER_BASE_HPP */
