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

// ===================================================================================

namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch {

// ===================================================================================

/**
 * @brief Runtime solver selection for the CT-Rex selector methods.
 *
 * @details CTIENET and CTIENET_AUG are GVS-only (they require a group
 * assignment); dispatching them without groups throws.
 */
enum class CTSolverType : int {
    CTLARS = 0,       ///< Complex terminating LARS (default)
    CTLASSO = 1,      ///< Complex terminating LASSO (modulus-minimum drops)
    CTENET = 2,       ///< Native Gram-modification complex elastic net
    CTENET_AUG = 3,   ///< Row-augmented complex elastic net (inner CT-LASSO)
    CTIENET = 4,      ///< Native pathwise complex informed EN (GVS-only)
    CTIENET_AUG = 5,  ///< Group-augmented complex informed EN (GVS-only)
    CTOMP = 6         ///< Complex terminating orthogonal matching pursuit
};

/** @brief Human-readable solver-type name. */
inline const char* solver_type_name(CTSolverType t) {
    switch (t) {
        case CTSolverType::CTLARS:     return "CTLARS";
        case CTSolverType::CTLASSO:    return "CTLASSO";
        case CTSolverType::CTENET:     return "CTENET";
        case CTSolverType::CTENET_AUG: return "CTENET_AUG";
        case CTSolverType::CTIENET:    return "CTIENET";
        case CTSolverType::CTIENET_AUG: return "CTIENET_AUG";
        case CTSolverType::CTOMP:      return "CTOMP";
    }
    return "UNKNOWN";
}

/**
 * @brief Solver-specific hyperparameters travelling alongside the type.
 */
struct CTSolverParams {
    /** @brief Ridge / group penalty for the EN/IEN families (working
     *  column scale). Ignored by CTLARS/CTLASSO/CTOMP. */
    double lambda2 = 0.1;

    /** @brief Numerical tolerance of the solver (CTSolverOptions::tol).
     *  Default: machine epsilon, the default of the solver. */
    double tol = std::numeric_limits<double>::epsilon();

    /** @brief AUG wrappers: use a pure CT-LARS inner solver instead of
     *  the default CT-LASSO. */
    bool aug_use_lars = false;

    /** @brief Exchangeable tie-break band width (greedy solvers under
     *  CT-Rex DA; recommended 0.25 there). 0 = off. Applied to every
     *  solver type at construction (inert for the LARS family, which
     *  never calls the band). */
    double exch_tie_alpha = 0.0;

    /** @brief Minimum |correlation| for exchangeable-tie candidates. */
    double exch_tie_floor = 0.5;

    /** @brief Group assignment (0-based contiguous, length p) — REQUIRED
     *  by CTIENET / CTIENET_AUG (GVS supplies it); empty otherwise. */
    Eigen::VectorXi groups{};
};

/**
 * @brief Construction-time configuration: data views + preprocessing
 * flags + hyperparameters + tie seed.
 */
struct SolverConfig {
    Eigen::Map<Eigen::MatrixXcd>& X;
    Eigen::Map<Eigen::MatrixXcd>& D;
    Eigen::Map<Eigen::VectorXcd>& y;

    bool normalize = false;
    bool intercept = false;

    /** @brief The caller centered X, D and y (CTSolverOptions::precentered): the solver counts the
     *  intercept and touches no data. */
    bool precentered = false;

    bool verbose = false;
    ctrex::ctsolvers::ad::CTSolverScalingMode scaling_mode =
        ctrex::ctsolvers::ad::CTSolverScalingMode::L2;

    CTSolverParams hyperparams{};

    /** @brief Tie-break seed for the fresh solver, handed on as CTSolverOptions::tie_seed. < 0 (default
     *  here, the selector without a seed): seeded from std::random_device. */
    long long tie_seed = -1;

    /** @brief Thread budget of the regions of the fresh solver, handed on as CTSolverOptions::n_threads
     *  (default 1, at least 1). */
    int n_threads = 1;
};

// ===================================================================================
// Factory
// ===================================================================================

namespace detail {

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

/** @brief Returns the options of a solver for the config: its flags, its hyperparameters, its tie seed and
 *  its thread budget. */
inline ctrex::ctsolvers::ad::CTSolverOptions options_of(const SolverConfig& cfg) {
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
    options.aug_use_lars = cfg.hyperparams.aug_use_lars;
    return options;
}

/** @brief Construct a solver of concrete type TSolver from the config. The constructor applies the
 *  tolerance, the tie seed, the tie band and the thread budget of the options, for a wrapper also to its
 *  inner solver. */
template <typename TSolver>
std::unique_ptr<TSolver> make_solver_for_config(const SolverConfig& cfg) {
    const ctrex::ctsolvers::ad::CTSolverOptions options = options_of(cfg);

    if constexpr (std::is_same_v<TSolver, lars::CTSolverIENET> ||
                  std::is_same_v<TSolver, lars::CTSolverIENETAug>) {
        return std::make_unique<TSolver>(cfg.X, cfg.D, cfg.y, cfg.hyperparams.groups, options);
    } else if constexpr (std::is_same_v<TSolver, omp::CTSolverOMP>) {
        return std::make_unique<TSolver>(cfg.X, cfg.D, cfg.y, options, omp::SolverTypeOMPBased::CTOMP);
    } else if constexpr (std::is_same_v<TSolver, lars::CTSolverLARS> ||
                         std::is_same_v<TSolver, lars::CTSolverLASSO> ||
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
    CTSolverType type, const SolverConfig& cfg) {

    namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
    namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

    switch (type) {
        case CTSolverType::CTLARS:
            return detail::make_solver_for_config<lars::CTSolverLARS>(cfg);
        case CTSolverType::CTLASSO:
            return detail::make_solver_for_config<lars::CTSolverLASSO>(cfg);
        case CTSolverType::CTENET:
            return detail::make_solver_for_config<lars::CTSolverENET>(cfg);
        case CTSolverType::CTENET_AUG:
            return detail::make_solver_for_config<lars::CTSolverENETAug>(cfg);
        case CTSolverType::CTIENET:
            if (cfg.hyperparams.groups.size() == 0) {
                throw std::logic_error(
                    "CT-Rex selector (solver dispatch): solver_type = CTIENET needs a group assignment. "
                    "Use CTRexGVSSelector with gvs_type = IEN.");
            }
            return detail::make_solver_for_config<lars::CTSolverIENET>(cfg);
        case CTSolverType::CTIENET_AUG:
            if (cfg.hyperparams.groups.size() == 0) {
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

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_SOLVER_DISPATCH_HPP */
