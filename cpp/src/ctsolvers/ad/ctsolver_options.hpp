// ===================================================================================
// ctsolver_options.hpp
// ===================================================================================
#ifndef CTSOLVERS_AD_CTSOLVER_OPTIONS_HPP
#define CTSOLVERS_AD_CTSOLVER_OPTIONS_HPP
// ===================================================================================
/**
 * @file ctsolver_options.hpp
 *
 * @brief The options of a T-solver: every input of a constructor except X, D, y and the groups.
 */
// ===================================================================================

// std includes
#include <limits>

// T-solvers includes
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctsolvers::ad
namespace ctrex::ctsolvers::ad {

/** @brief The scaling of the columns of a solver that normalizes. */
using CTSolverScalingMode = solver_utils::preprocessing::CTSolverScalingMode;

/**
 * @brief Every T-solver input except X, D, y and the groups of the informed elastic net. Each solver reads
 * the fields of its family. The options hold at construction only: T_stop and early_stop belong to
 * execute_step(). The defaults are those of a direct call. A selector scales and centers the data itself. It
 * sets normalize = false and intercept = false, and precentered = true under its option center, and it gives
 * every solver a tie seed of its own.
 */
struct CTSolverOptions {
    /** @brief Scale the columns of X and D in place (see scaling_mode). Off when the caller scaled the
     *  data, as the selectors do. */
    bool normalize = true;

    /** @brief Center X and D in place and the solver's own copy of y, and fit an intercept, which counts in the
     *  degrees of freedom and in Cp. CT-LARS and CT-OMP then hold at most n - 1 active columns. CT-ENET with
     *  lambda2 > 0 has no row bound, and CT-IENET with lambda2 > 0 holds at most n - 1 plus the number of groups
     *  with an active column. The y of the caller is never written. Off when the caller centered the data or
     *  the model has no intercept. */
    bool intercept = true;

    /** @brief Whether a solver with these options writes into X and D (a writer). With both flags off it
     *  only reads them (a reader). The two solvers by row augmentation work on copies of their own and never
     *  write X or D. */
    [[nodiscard]] bool writes_design() const noexcept { return normalize || intercept; }

    /** @brief The caller centered X, D and y (intercept = false on centered data, as the selectors do under
     *  center). Centered columns span at most n - 1 dimensions, so the solver counts the intercept as with
     *  intercept = true, in the degrees of freedom, in Cp and in the number of active columns. The data are
     *  not touched. Redundant when intercept is true. */
    bool precentered = false;

    /** @brief Scaling of the columns when normalize is true: L2 (default) divides by the norm, and ZSCORE by
     *  the norm over sqrt(n - 1), the sample SD of a centered column. */
    CTSolverScalingMode scaling_mode = CTSolverScalingMode::L2;

    /** @brief Print status and diagnostics during execution. */
    bool verbose = false;

    /** @brief Thread budget of the solver's own OpenMP regions, the passes over the design. 1 (default):
     *  serial. At least 1, another value is refused when the solver is built. A region forms a team only
     *  above the work threshold of cutils/openmp/utils_openmp.hpp and outside a team of the caller. The
     *  search of CTENET for the length of a step, one of its two passes per step, has no region and runs on
     *  one thread. Not part of the archive: a loaded solver starts at 1. */
    int n_threads = 1;

    /** @brief Numerical tolerance of the solver, positive and finite: the rank test of a new column (never
     *  below CTSolverBase::rank_tolerance_floor, 1e-12), the tie band of the search for the largest
     *  correlation, relative to it, and the end of a path: a level of at most 100 * tol times the first level,
     *  now or after a full step. So a tolerance far above the default ends a path early, and 0.01 ends it before
     *  its first step. No other step length reads the tolerance. */
    double tol = std::numeric_limits<double>::epsilon();

    /** @brief Seed of the tie-break engine (the shuffle of tied dummies, the exchangeable-tie draw and the draw
     *  among exact copies). 0 (default) to 2^32 - 1: a fixed seed, so a run repeats also where exact ties occur.
     *  < 0: seeded from std::random_device. A larger seed is refused. Solvers that run as repeated experiments
     *  need a tie seed each, as a selector gives them: with one seed for all of them, every experiment draws the
     *  same member of a tie. */
    long long tie_seed = 0;

    /** @brief Width of the exchangeable-tie band of the greedy solvers, in units of the pairwise
     *  ranking-noise sd. 0 (default): off. The path solvers ignore it. Every solver refuses a value that is
     *  negative or not finite. */
    double exch_tie_alpha = 0.0;

    /** @brief Minimum |correlation| of an exchangeable-tie candidate, in [0, 1). Read only when
     *  exch_tie_alpha > 0. Every solver refuses a value outside [0, 1). */
    double exch_tie_floor = 0.5;

    /** @brief L2 (ridge or group-ridge) penalty weight, finite and >= 0. Read by CTENET, CTENETAug, CTIENET
     *  and CTIENETAug. With 0 the path is the one of CT-LARS. It is stated for columns of
     *  norm 1, and whoever scales the columns converts it: a solver with normalize applies it times 1 under L2
     *  and times n - 1 under ZSCORE. With normalize = false nothing is converted, and the penalty acts relative
     *  to the squared norm of each column. */
    double lambda2 = 0.1;
};

} // namespace ctrex::ctsolvers::ad

#endif /* End of CTSOLVERS_AD_CTSOLVER_OPTIONS_HPP */
