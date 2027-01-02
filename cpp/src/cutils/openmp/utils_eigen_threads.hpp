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

#include <algorithm>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <Eigen/Core>

#include <cutils/openmp/utils_openmp.hpp>

// ===================================================================================

namespace ctrex::utils::openmp {

namespace detail {

/** @brief The budgets of all live guards of the process, and the lock of this state. */
struct EigenThreadRegister {
    std::mutex mutex;

    /** @brief The budgets of every thread that is inside guards, the innermost one last. No list is empty. */
    std::map<std::thread::id, std::vector<int>> budgets;

    /** @brief Eigen's thread count before the first of the live guards. */
    int host_count = 1;
};

/** @brief Returns the register of the process. It is never destroyed, so an object with static storage can
 *  still run a guard while the program ends. */
inline EigenThreadRegister& eigen_thread_register() {
    static EigenThreadRegister* const instance = new EigenThreadRegister();
    return *instance;
}

/** @brief Sets Eigen's thread count to the smallest of the innermost budgets of all threads, or to the count
 *  of the host where no guard is live. The caller holds the lock. */
inline void set_eigen_threads_locked(const EigenThreadRegister& reg) {
    if (reg.budgets.empty()) {
        // Eigen caps a count at the OpenMP limit of the calling thread, so a lower limit is raised for this call
        const int own_limit = omp_get_max_threads();
        if (own_limit < reg.host_count) { omp_set_num_threads(reg.host_count); }
        Eigen::setNbThreads(reg.host_count);
        if (own_limit < reg.host_count) { omp_set_num_threads(own_limit); }
        return;
    }
    int smallest = reg.budgets.begin()->second.back();
    for (const auto& of_thread : reg.budgets) { smallest = std::min(smallest, of_thread.second.back()); }
    Eigen::setNbThreads(smallest);
}

} // namespace detail

/** @brief Sets the thread count of Eigen's own products to a budget for its scope and restores the former
 *  count at the end. Eigen has one count per process: while several threads are inside guards it is the
 *  smallest of their innermost budgets, so a pin of 1 holds, and the last guard restores the count of the
 *  host. Inside a team of a caller it does nothing: that caller owns the setting. Port of the reference's
 *  EigenThreadBudgetGuard (utils_eigen_threads.hpp). */
class EigenThreadBudgetGuard {
public:
    /** @brief Enters the budget @p n_threads, or 1 for a value below 1. The guard ends in the same thread. */
    explicit EigenThreadBudgetGuard(int n_threads) : active_(omp_in_parallel() == 0) {
        if (!active_) { return; }
        const int budget = std::max(n_threads, 1);
        const std::thread::id caller = std::this_thread::get_id();
        detail::EigenThreadRegister& reg = detail::eigen_thread_register();
        const std::lock_guard<std::mutex> lock(reg.mutex);
        if (reg.budgets.empty()) { reg.host_count = Eigen::nbThreads(); }
        const auto own = reg.budgets.find(caller);
        if (own == reg.budgets.end()) {
            reg.budgets.emplace(caller, std::vector<int>{budget});
        } else {
            own->second.push_back(budget);
        }
        detail::set_eigen_threads_locked(reg);
    }

    ~EigenThreadBudgetGuard() {
        if (!active_) { return; }
        detail::EigenThreadRegister& reg = detail::eigen_thread_register();
        const std::lock_guard<std::mutex> lock(reg.mutex);
        const auto own = reg.budgets.find(std::this_thread::get_id());
        own->second.pop_back();
        if (own->second.empty()) { reg.budgets.erase(own); }
        detail::set_eigen_threads_locked(reg);
    }

    EigenThreadBudgetGuard(const EigenThreadBudgetGuard&) = delete;
    EigenThreadBudgetGuard& operator=(const EigenThreadBudgetGuard&) = delete;

private:
    /** @brief False inside a team of a caller, where the guard writes nothing. */
    bool active_;
};

// ===================================================================================
} /* End of namespace ctrex::utils::openmp */

#endif /* End of CUTILS_OPENMP_UTILS_EIGEN_THREADS_HPP */
