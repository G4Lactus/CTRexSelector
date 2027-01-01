// ===================================================================================
// ctrex_solver_dispatch.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_SOLVER_DISPATCH_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_SOLVER_DISPATCH_HPP
// ===================================================================================
/**
 * @file ctrex_solver_dispatch.hpp
 *
 * @brief Solver dispatch layer for the CT-Rex selector methods: runtime
 * solver-type enum, hyperparameters, construction config, and the type
 * factory.
 *
 * @details Modeled on the real-valued reference's trex_solver_dispatch,
 * reduced to the CT-Rex solver roster. Deliberate architectural
 * difference from the reference: this layer is a FRESH-CONSTRUCTION
 * FACTORY ONLY — the ExperimentRunner owns warm starts natively (its
 * solvers_ vector persists across T-loop calls) and serialized warm
 * starts are permanently out of CTRex scope, so there are no dispatch
 * lifecycle paths.
 *
 * The factory hands the tolerance, the tie seed and the tie band to the
 * constructor of the solver in its CTSolverOptions. A solver by row
 * augmentation applies them to itself and to its inner solver.
 */
// ===================================================================================

// std includes
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

// Eigen includes
#include <Eigen/Dense>

// ctsolvers includes
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

namespace ctrex::ctrex_selector_methods::ad::utils::solver_dispatch {

// ===================================================================================

/**
 * @brief Runtime solver selection for the CT-Rex selector methods.
 *
 * @details CTIENET and CTIENET_AUG are GVS-only (they require a group
 * assignment); dispatching them without groups throws.
 */
enum class CTSolverType : int {
    CTLARS = 0,       ///< Complex terminating LARS (default of the plain selector and of T-Rex+DA)
    CTENET = 1,       ///< Native Gram-modification complex elastic net
    CTENET_AUG = 2,   ///< Row-augmented complex elastic net (inner CT-LARS)
    CTIENET = 3,      ///< Native pathwise complex informed EN (GVS-only)
    CTIENET_AUG = 4,  ///< Group-augmented complex informed EN (GVS-only)
    CTOMP = 5         ///< Complex terminating orthogonal matching pursuit
};

/** @brief Human-readable solver-type name. */
inline const char* solver_type_name(CTSolverType t) {
    switch (t) {
        case CTSolverType::CTLARS:     return "CTLARS";
        case CTSolverType::CTENET:     return "CTENET";
        case CTSolverType::CTENET_AUG: return "CTENET_AUG";
        case CTSolverType::CTIENET:    return "CTIENET";
        case CTSolverType::CTIENET_AUG: return "CTIENET_AUG";
        case CTSolverType::CTOMP:      return "CTOMP";
    }
    return "UNKNOWN";
}

/**
 * @brief Solver-specific hyperparameters travelling alongside the type. Each field says which selector
 * reads it and which one refuses a value at construction.
 */
struct CTSolverParams {
    /** @brief Ridge or group penalty of the elastic-net solvers, ignored by CTLARS and CTOMP. In a control it is
     *  stated for columns of norm 1: the selector applies it times 1 under L2, times n - 1 under ZSCORE, and as it
     *  is under NONE. The plain selector and T-Rex+DA read it and refuse a value that is negative or not finite.
     *  T-Rex+GVS reads the lambda2 of its own control and refuses any value but the default here. */
    double lambda2 = 0.1;

    /** @brief Numerical tolerance of the solver (CTSolverOptions::tol). Default: machine epsilon, the default
     *  of the solver. Every selector hands it to its solvers and refuses a value that is not positive and
     *  finite. */
    double tol = std::numeric_limits<double>::epsilon();

    /** @brief Width of the exchangeable-tie band of CTOMP, ignored by the other solvers. 0: off, the default here.
     *  A CTRexDAControl starts at 0.25, and a caller who replaces its solver_params as a whole sets 0 again. The
     *  plain selector and T-Rex+DA read it and refuse a value that is negative or not finite. T-Rex+GVS runs no
     *  greedy solver and refuses any value but the default here. */
    double exch_tie_alpha = 0.0;

    /** @brief Minimum |correlation| of an exchangeable-tie candidate (default 0.5), read by the same two
     *  selectors and only when exch_tie_alpha > 0. They refuse a value outside [0, 1). T-Rex+GVS refuses any
     *  value but the default. */
    double exch_tie_floor = 0.5;
};

/**
 * @brief Construction-time configuration: data views + preprocessing
 * flags + hyperparameters + tie seed + thread budget + groups.
 */
struct SolverConfig {
    Eigen::Map<ct::MatrixXcd>& X;
    Eigen::Map<ct::MatrixXcd>& D;
    Eigen::Map<ct::VectorXcd>& y;

    /** @brief The flags of CTSolverOptions. The runner leaves normalize, intercept, verbose and scaling_mode as
     *  they are here: the selector standardizes the data itself, and its solvers are readers. */
    bool normalize = false;
    bool intercept = false;

    /** @brief The caller centered X, D and y (CTSolverOptions::precentered): the solver counts the
     *  intercept and touches no data. */
    bool precentered = false;

    bool verbose = false;
    ctrex::ctsolvers::ad::CTSolverScalingMode scaling_mode =
        ctrex::ctsolvers::ad::CTSolverScalingMode::L2;

    /** @brief The hyperparameters, handed on as they are. For a reader (normalize = false) lambda2 is the one on
     *  the columns of X and D, which the caller converted. */
    CTSolverParams hyperparams{};

    /** @brief Tie-break seed for the fresh solver, handed on as CTSolverOptions::tie_seed. < 0 (default
     *  here, the selector without a seed): seeded from std::random_device. */
    long long tie_seed = -1;

    /** @brief Thread budget of the regions of the fresh solver, handed on as CTSolverOptions::n_threads
     *  (default 1, at least 1). */
    int n_threads = 1;

    /** @brief Group assignment (0-based contiguous ids, length p). CTIENET and CTIENET_AUG need it, and
     *  T-Rex+GVS supplies it. The other solvers ignore it. Empty by default. */
    ct::VectorXi groups{};
};

// ===================================================================================
// Factory
// ===================================================================================

namespace detail {

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

/** @brief Returns the options of a solver for the config: its flags, its hyperparameters, its tie seed and
 *  its thread budget. */
inline ctrex::ctsolvers::ad::CTSolverOptions to_solver_options(const SolverConfig& cfg) {
    ctrex::ctsolvers::ad::CTSolverOptions options;
    options.normalize = cfg.normalize;
    options.intercept = cfg.intercept;
    options.precentered = cfg.precentered;
    options.verbose = cfg.verbose;
    options.scaling_mode = cfg.scaling_mode;
    options.tol = cfg.hyperparams.tol;
    options.tie_seed = cfg.tie_seed;
    options.n_threads = cfg.n_threads;
    options.exch_tie_alpha = cfg.hyperparams.exch_tie_alpha;
    options.exch_tie_floor = cfg.hyperparams.exch_tie_floor;
    options.lambda2 = cfg.hyperparams.lambda2;
    return options;
}

/** @brief Construct a solver of concrete type TSolver from the config. The constructor applies the
 *  tolerance, the tie seed, the tie band and the thread budget of the options, for a wrapper also to its
 *  inner solver. */
template <typename TSolver>
std::unique_ptr<TSolver> make_solver_for_config(const SolverConfig& cfg) {
    const ctrex::ctsolvers::ad::CTSolverOptions options = to_solver_options(cfg);

    if constexpr (std::is_same_v<TSolver, lars::CTSolverIENET> ||
                  std::is_same_v<TSolver, lars::CTSolverIENETAug>) {
        return std::make_unique<TSolver>(cfg.X, cfg.D, cfg.y, cfg.groups, options);
    } else if constexpr (std::is_same_v<TSolver, omp::CTSolverOMP> ||
                         std::is_same_v<TSolver, lars::CTSolverLARS> ||
                         std::is_same_v<TSolver, lars::CTSolverENET> ||
                         std::is_same_v<TSolver, lars::CTSolverENETAug>) {
        return std::make_unique<TSolver>(cfg.X, cfg.D, cfg.y, options);
    } else {
        static_assert(!sizeof(TSolver*),
                      "make_solver_for_config: unsupported solver type");
    }
}

} // namespace detail

/**
 * @brief The one dispatch switch: construct a fresh solver of the
 * requested type, upcast to the base.
 *
 * @throws std::logic_error for CTIENET / CTIENET_AUG without a group assignment, an internal branch: a
 * selector that cannot run them refuses them at construction.
 */
inline std::unique_ptr<ctrex::ctsolvers::ad::CTSolverBase> make_solver_by_type(
    CTSolverType solver_type, const SolverConfig& cfg) {

    namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
    namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

    switch (solver_type) {
        case CTSolverType::CTLARS:
            return detail::make_solver_for_config<lars::CTSolverLARS>(cfg);
        case CTSolverType::CTENET:
            return detail::make_solver_for_config<lars::CTSolverENET>(cfg);
        case CTSolverType::CTENET_AUG:
            return detail::make_solver_for_config<lars::CTSolverENETAug>(cfg);
        case CTSolverType::CTIENET:
            if (cfg.groups.size() == 0) {
                throw std::logic_error(
                    "CT-Rex selector (solver dispatch): solver_type = CTIENET needs a group assignment. "
                    "Use CTRexGVSSelector with gvs_type = IEN.");
            }
            return detail::make_solver_for_config<lars::CTSolverIENET>(cfg);
        case CTSolverType::CTIENET_AUG:
            if (cfg.groups.size() == 0) {
                throw std::logic_error(
                    "CT-Rex selector (solver dispatch): solver_type = CTIENET_AUG needs a group assignment. "
                    "Use CTRexGVSSelector with gvs_type = IEN.");
            }
            return detail::make_solver_for_config<lars::CTSolverIENETAug>(cfg);
        case CTSolverType::CTOMP:
            return detail::make_solver_for_config<omp::CTSolverOMP>(cfg);
    }
    throw std::logic_error("CT-Rex selector (solver dispatch): unknown solver type.");
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::utils::solver_dispatch */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_SOLVER_DISPATCH_HPP */
