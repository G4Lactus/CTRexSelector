// ===================================================================================
// eigen_threads.hpp
// ===================================================================================
#ifndef CTREX_TESTS_SUPPORT_EIGEN_THREADS_HPP
#define CTREX_TESTS_SUPPORT_EIGEN_THREADS_HPP
// ===================================================================================
/**
 * @file eigen_threads.hpp
 *
 * @brief Eigen's own thread count in a test: whether it is live, and a count for a scope.
 */
// ===================================================================================

#include <Eigen/Core>

namespace ctrex::test::support {

/**
 * @brief Sets Eigen's thread count while an instance lives and restores the former count.
 */
class EigenThreadsScope {
public:
    explicit EigenThreadsScope(int n_threads) : previous_(Eigen::nbThreads()) { Eigen::setNbThreads(n_threads); }
    ~EigenThreadsScope() { Eigen::setNbThreads(previous_); }
    EigenThreadsScope(const EigenThreadsScope&) = delete;
    EigenThreadsScope& operator=(const EigenThreadsScope&) = delete;

private:
    int previous_;
};

/**
 * @brief Returns whether Eigen keeps a thread count of two. It does in a build with OpenMP and without
 * BLAS where the runtime offers two threads: Eigen caps a count at the threads of the OpenMP runtime,
 * and under BLAS its count is always 1.
 */
inline bool eigen_keeps_two_threads() {
    const EigenThreadsScope two(2);
    return Eigen::nbThreads() == 2;
}

} /* End of namespace ctrex::test::support */

#endif /* CTREX_TESTS_SUPPORT_EIGEN_THREADS_HPP */
