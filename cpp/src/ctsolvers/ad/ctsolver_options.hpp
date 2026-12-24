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
 * execute_step().
 */
struct CTSolverOptions {
    /** @brief Center X, D and y and scale the columns of X and D in place (see scaling_mode). Off when the
     *  caller preprocessed the data, as the selectors do. */
    bool normalize = true;

    /** @brief Count an intercept: the effective sample size is n - 1, and the intercept enters the degrees
     *  of freedom. */
    bool intercept = false;

    /** @brief Scaling of the columns when normalize is true: ZSCORE (sample SD, default) or L2. */
    CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE;

    /** @brief Print status and diagnostics during execution. */
    bool verbose = false;

    /** @brief Numerical tolerance of the internal comparisons of the solver (collinearity, step roots).
     *  Positive and finite, another value is refused when the solver is built. */
    double tol = std::numeric_limits<double>::epsilon();

    /** @brief Seed of the tie-break engine (the shuffle of tied dummies, the exchangeable-tie draw).
     *  < 0 (default): seeded from std::random_device. */
    long long tie_seed = -1;

    /** @brief Width of the exchangeable-tie band of the greedy solvers, in units of the pairwise
     *  ranking-noise sd. 0 (default): off. The path solvers ignore it. */
    double exch_tie_alpha = 0.0;

    /** @brief Minimum |correlation| of an exchangeable-tie candidate, in [0, 1). Read only when
     *  exch_tie_alpha > 0. */
    double exch_tie_floor = 0.5;

    /** @brief L2 (ridge or group-ridge) penalty weight, >= 0. Read by CTENET, CTENETAug, CTIENET and
     *  CTIENETAug. With 0 the elastic nets reduce to their lasso. */
    double lambda2 = 0.1;

    /** @brief CTENETAug and CTIENETAug: run the augmented system with a pure CT-LARS inner path, which
     *  never drops a variable, in place of the CT-LASSO inner path. */
    bool aug_use_lars = false;
};

} // namespace ctrex::ctsolvers::ad

#endif /* End of CTSOLVERS_AD_CTSOLVER_OPTIONS_HPP */
