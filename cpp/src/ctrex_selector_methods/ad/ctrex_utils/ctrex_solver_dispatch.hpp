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
 * Post-construction knobs (setTolerance / setTieSeed / setExchangeableTie)
 * are applied by the factory right after construction. The three setters
 * are virtual: the augmentation wrappers override them and apply each knob
 * to themselves and to their inner solver, so a call through a
 * CTSolver_Base pointer reaches the inner solver as well.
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
enum class SolverTypeForCTRex : int {
    CTLARS = 0,       ///< Complex terminating LARS (default)
    CTLASSO = 1,      ///< Complex terminating LASSO (modulus-minimum drops)
    CTENET = 2,       ///< Native Gram-modification complex elastic net
    CTENET_AUG = 3,   ///< Row-augmented complex elastic net (inner CT-LASSO)
    CTIENET = 4,      ///< Native pathwise complex informed EN (GVS-only)
    CTIENET_AUG = 5,  ///< Group-augmented complex informed EN (GVS-only)
    CTOMP = 6         ///< Complex terminating orthogonal matching pursuit
};

/** @brief Human-readable solver-type name. */
inline const char* solverTypeName(SolverTypeForCTRex t) {
    switch (t) {
        case SolverTypeForCTRex::CTLARS:     return "CTLARS";
        case SolverTypeForCTRex::CTLASSO:    return "CTLASSO";
        case SolverTypeForCTRex::CTENET:     return "CTENET";
        case SolverTypeForCTRex::CTENET_AUG: return "CTENET_AUG";
        case SolverTypeForCTRex::CTIENET:    return "CTIENET";
        case SolverTypeForCTRex::CTIENET_AUG: return "CTIENET_AUG";
        case SolverTypeForCTRex::CTOMP:      return "CTOMP";
    }
    return "UNKNOWN";
}

/**
 * @brief Solver-specific hyperparameters travelling alongside the type.
 */
struct SolverHyperparameters {
    /** @brief Ridge / group penalty for the EN/IEN families (working
     *  column scale). Ignored by CTLARS/CTLASSO/CTOMP. */
    double lambda2 = 0.1;

    /** @brief Numerical tolerance forwarded to the solver
     *  (setTolerance). Default: machine epsilon = solver default. */
    double tol = std::numeric_limits<double>::epsilon();

    /** @brief AUG wrappers: use a pure CT-LARS inner solver instead of
     *  the default CT-LASSO. */
    bool use_lars_inner = false;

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
    bool verbose = false;
    ctrex::ctsolvers::ad::ScalingMode scaling_mode =
        ctrex::ctsolvers::ad::ScalingMode::L2;

    SolverHyperparameters hyperparams{};

    /** @brief Tie-break seed for the fresh solver (< 0: keep the
     *  random_device default). Applied on the CONCRETE type. */
    long long tie_seed = -1;
};

// ===================================================================================
// Factory
// ===================================================================================

namespace detail {

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

/** @brief Construct a solver of concrete type TSolver from the config. */
template <typename TSolver>
std::unique_ptr<TSolver> makeSolverForConfig(const SolverConfig& cfg) {
    std::unique_ptr<TSolver> solver;

    if constexpr (std::is_same_v<TSolver, lars::CTLARS_Solver> ||
                  std::is_same_v<TSolver, lars::CTLASSO_Solver>) {
        solver = std::make_unique<TSolver>(
            cfg.X, cfg.D, cfg.y, cfg.normalize, cfg.intercept, cfg.verbose,
            cfg.scaling_mode);
    } else if constexpr (std::is_same_v<TSolver, lars::CTENET_Solver>) {
        solver = std::make_unique<TSolver>(
            cfg.X, cfg.D, cfg.y, cfg.hyperparams.lambda2, cfg.normalize,
            cfg.intercept, cfg.verbose, cfg.scaling_mode);
    } else if constexpr (std::is_same_v<TSolver, lars::CTENETAug_Solver>) {
        solver = std::make_unique<TSolver>(
            cfg.X, cfg.D, cfg.y, cfg.hyperparams.lambda2, cfg.normalize,
            cfg.intercept, cfg.verbose, cfg.scaling_mode,
            cfg.hyperparams.use_lars_inner);
    } else if constexpr (std::is_same_v<TSolver, lars::CTIENET_Solver>) {
        solver = std::make_unique<TSolver>(
            cfg.X, cfg.D, cfg.y, cfg.hyperparams.lambda2,
            cfg.hyperparams.groups, cfg.normalize, cfg.intercept,
            cfg.verbose, cfg.scaling_mode);
    } else if constexpr (std::is_same_v<TSolver, lars::CTIENETAug_Solver>) {
        solver = std::make_unique<TSolver>(
            cfg.X, cfg.D, cfg.y, cfg.hyperparams.lambda2,
            cfg.hyperparams.groups, cfg.normalize, cfg.intercept,
            cfg.verbose, cfg.scaling_mode,
            cfg.hyperparams.use_lars_inner);
    } else if constexpr (std::is_same_v<TSolver, omp::CTOMP_Solver>) {
        solver = std::make_unique<TSolver>(
            cfg.X, cfg.D, cfg.y, cfg.normalize, cfg.intercept, cfg.verbose,
            omp::SolverTypeOMPBased::CTOMP, cfg.scaling_mode);
    } else {
        static_assert(!sizeof(TSolver*),
                      "makeSolverForConfig: unsupported solver type");
    }

    // Post-construction knobs (virtual setters: the AUG wrappers apply
    // them to themselves and to their inner solver).
    solver->setTolerance(cfg.hyperparams.tol);
    if (cfg.tie_seed >= 0) {
        solver->setTieSeed(static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(cfg.tie_seed) & 0x7FFFFFFFULL));
    }
    solver->setExchangeableTie(cfg.hyperparams.exch_tie_alpha,
                               cfg.hyperparams.exch_tie_floor);
    return solver;
}

} // namespace detail

/**
 * @brief The one dispatch switch: construct a fresh solver of the
 * requested type, upcast to the base.
 *
 * @throws std::invalid_argument for CTIENET / CTIENET_AUG without a group
 * assignment (GVS-only solvers).
 */
inline std::unique_ptr<ctrex::ctsolvers::ad::CTSolver_Base> makeSolverByType(
    SolverTypeForCTRex type, const SolverConfig& cfg) {

    namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
    namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

    switch (type) {
        case SolverTypeForCTRex::CTLARS:
            return detail::makeSolverForConfig<lars::CTLARS_Solver>(cfg);
        case SolverTypeForCTRex::CTLASSO:
            return detail::makeSolverForConfig<lars::CTLASSO_Solver>(cfg);
        case SolverTypeForCTRex::CTENET:
            return detail::makeSolverForConfig<lars::CTENET_Solver>(cfg);
        case SolverTypeForCTRex::CTENET_AUG:
            return detail::makeSolverForConfig<lars::CTENETAug_Solver>(cfg);
        case SolverTypeForCTRex::CTIENET:
            if (cfg.hyperparams.groups.size() == 0) {
                throw std::invalid_argument(
                    "makeSolverByType: CTIENET is GVS-only — it needs a "
                    "group assignment (hyperparams.groups).");
            }
            return detail::makeSolverForConfig<lars::CTIENET_Solver>(cfg);
        case SolverTypeForCTRex::CTIENET_AUG:
            if (cfg.hyperparams.groups.size() == 0) {
                throw std::invalid_argument(
                    "makeSolverByType: CTIENET_AUG is GVS-only — it needs "
                    "a group assignment (hyperparams.groups).");
            }
            return detail::makeSolverForConfig<lars::CTIENETAug_Solver>(cfg);
        case SolverTypeForCTRex::CTOMP:
            return detail::makeSolverForConfig<omp::CTOMP_Solver>(cfg);
    }
    throw std::invalid_argument("makeSolverByType: unknown solver type.");
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_SOLVER_DISPATCH_HPP */
