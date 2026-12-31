// ===================================================================================
// utils_openmp.hpp
// ===================================================================================
#ifndef CUTILS_OPENMP_UTILS_OPENMP_HPP
#define CUTILS_OPENMP_UTILS_OPENMP_HPP
// ===================================================================================
/**
 * @file utils_openmp.hpp
 *
 * @brief OpenMP Compatibility Layer
 *
 * @details
 * The primary reason for this file is to act as a compilation safeguard.
 * If the CTRex framework is compiled on a system or compiler without OpenMP support
 * (e.g., standard macOS Clang without Homebrew), directly including <omp.h> or calling
 * OpenMP functions would cause fatal compilation errors.
 *
 * This header intercepts those calls and provides graceful single-threaded stubs
 * (e.g., forcing max_threads to 1). This guarantees that the entire codebase can
 * compile flawlessly and execute sequentially on any machine, regardless of its
 * OpenMP capabilities.
 *
 * Usage: a source file includes this header instead of the raw <omp.h>:
 * #include <cutils/openmp/utils_openmp.hpp>
 *
 * Compiler flags:
 * - GCC/Clang: -fopenmp
 * - MSVC: -openmp:llvm (/openmp refuses the unsigned loop indices of the library)
 */
// ===================================================================================

#include <atomic>
#include <stdexcept>
#include <string>

// ===================================================================================

#if defined(_OPENMP)
// OpenMP is available - use native implementation
#include <omp.h>
#define HAS_OPENMP 1
#else
// OpenMP is not available - provide single-threaded stubs
#define HAS_OPENMP 0

// Stub implementations for OpenMP API if omp.h is not available
// ----------------------------------------------------------------

/** @brief Get the thread number (always 0 in single-threaded mode) */
inline int omp_get_thread_num() {
    return 0;
}

/** @brief Get the number of threads (always 1 in single-threaded mode) */
inline int omp_get_num_threads() {
    return 1;
}

/** @brief Get the maximum number of threads (always 1 in single-threaded mode) */
inline int omp_get_max_threads() {
    return 1;
}

/** @brief Set the number of threads (no-op in single-threaded mode) */
inline void omp_set_num_threads(int /* nthread */) {}

/** @brief Check if currently in parallel region (always 0 in single-threaded mode) */
inline int omp_in_parallel() { return 0; }

#endif


// Embedded into namespace ctrex::cutils::openmp
namespace ctrex::cutils::openmp {

// ===================================================================================
// The thread budget of the library
// ===================================================================================

// Every OpenMP region of the library takes its team size from a budget: an option of a solver or a
// selector, or the default budget below for a kernel without an option of its own. The budget starts
// at 1, and the team of the OpenMP runtime is never used, so a default call runs on one thread.

/** @brief Work of a region, in matrix entries, below which it stays serial: starting a team costs more
 *  than the work there. */
inline constexpr double parallel_work_threshold = 1.0e6;

namespace detail {

/** @brief Returns the storage of the default thread budget of the library. */
inline std::atomic<int>& default_threads() {
    static std::atomic<int> value{1};
    return value;
}

} // namespace detail

/** @brief Returns the default thread budget of the library, 1 at the start. */
[[nodiscard]] inline int get_num_threads() { return detail::default_threads().load(std::memory_order_relaxed); }

/** @brief Sets the default thread budget of the library and returns the former one. The thread count of
 *  the process stays as it is.
 *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
inline int set_num_threads(int n_threads) {
    if (n_threads < 1) {
        throw std::invalid_argument("set_num_threads: n_threads must be >= 1. Got: " + std::to_string(n_threads));
    }
    return detail::default_threads().exchange(n_threads, std::memory_order_relaxed);
}

/** @brief Returns the number of threads that the OpenMP runtime can run here, 1 without OpenMP. It is an
 *  upper bound for a budget, not the budget. */
[[nodiscard]] inline int get_max_threads() {
    #if HAS_OPENMP
        return omp_get_max_threads();
    #else
        return 1;
    #endif
}

/** @brief Returns the team size of a region with @p budget threads and @p work matrix entries: 1 for a
 *  budget of 1 or less, for work below parallel_work_threshold and inside a team of the caller, and the
 *  budget otherwise. */
[[nodiscard]] inline int threads_for(int budget, double work) noexcept {
    if (budget <= 1 || work < parallel_work_threshold || omp_in_parallel() != 0) { return 1; }
    return budget;
}

/** @brief Probe for the tests: the largest team that a region of the library ran on since the last reset.
 *  Off by default, and record() is one relaxed load while it is off. */
namespace team_probe {

namespace detail {

/** @brief Returns the switch of the probe. */
inline std::atomic<bool>& enabled() {
    static std::atomic<bool> value{false};
    return value;
}

/** @brief Returns the storage of the largest recorded team. */
inline std::atomic<int>& max_team() {
    static std::atomic<int> value{0};
    return value;
}

} // namespace detail

/** @brief Switches the probe on or off. */
inline void enable(bool on) { detail::enabled().store(on, std::memory_order_relaxed); }

/** @brief Forgets the recorded maximum. */
inline void reset() { detail::max_team().store(0, std::memory_order_relaxed); }

/** @brief Returns the largest team recorded since the last reset, 0 when no region recorded. */
[[nodiscard]] inline int max_team() { return detail::max_team().load(std::memory_order_relaxed); }

/** @brief Records the size of the current team. A region of the library calls it inside its team. */
inline void record() {
    if (!detail::enabled().load(std::memory_order_relaxed)) { return; }
    const int team = omp_get_num_threads();
    auto& recorded = detail::max_team();
    int current = recorded.load(std::memory_order_relaxed);
    while (team > current && !recorded.compare_exchange_weak(current, team, std::memory_order_relaxed)) {}
}

} // namespace team_probe

// ===================================================================================
} /* End of namespace ctrex::cutils::openmp */
// ===================================================================================
#endif /* CUTILS_OPENMP_UTILS_OPENMP_HPP */
