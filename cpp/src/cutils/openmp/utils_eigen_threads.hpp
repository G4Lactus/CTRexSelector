// ===================================================================================
// utils_eigen_threads.hpp
// ===================================================================================
#ifndef CUTILS_OPENMP_UTILS_EIGEN_THREADS_HPP
#define CUTILS_OPENMP_UTILS_EIGEN_THREADS_HPP
// ===================================================================================
/**
 * @file utils_eigen_threads.hpp
 *
 * @brief A thread budget for Eigen's own parallel products, for the scope of a computation.
 */
// ===================================================================================

#include <Eigen/Core>

#include <cutils/openmp/utils_openmp.hpp>

// ===================================================================================

namespace ctrex::cutils::openmp {

/** @brief Sets the thread count of Eigen's own products to a budget for its scope and restores the former
 *  count at the end, so nothing leaks into the host process. Inside a team of a caller it does nothing:
 *  that caller owns the setting, and a write from a worker thread would race. Port of the reference's
 *  EigenThreadBudgetGuard (utils_eigen_threads.hpp). */
class EigenThreadBudgetGuard {
public:
    /** @brief Sets Eigen's thread count to @p n_threads, or to 1 for a value below 1. */
    explicit EigenThreadBudgetGuard(int n_threads)
        : active_(omp_in_parallel() == 0), previous_(active_ ? Eigen::nbThreads() : 0) {
        if (active_) { Eigen::setNbThreads(n_threads > 0 ? n_threads : 1); }
    }

    ~EigenThreadBudgetGuard() {
        if (active_) { Eigen::setNbThreads(previous_); }
    }

    EigenThreadBudgetGuard(const EigenThreadBudgetGuard&) = delete;
    EigenThreadBudgetGuard& operator=(const EigenThreadBudgetGuard&) = delete;

private:
    /** @brief False inside a team of a caller, where the guard writes nothing. */
    bool active_;

    /** @brief Eigen's thread count before the guard. */
    int previous_;
};

// ===================================================================================
} /* End of namespace ctrex::cutils::openmp */

#endif /* End of CUTILS_OPENMP_UTILS_EIGEN_THREADS_HPP */
