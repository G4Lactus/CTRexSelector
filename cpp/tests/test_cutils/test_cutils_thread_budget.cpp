// The thread budget of the library (cutils/openmp): the default budget of 1 and its setter, the team size of
// a region from a budget and its work, the probe that records team sizes, and the guard of Eigen's thread
// count. After the reference's test_utils_thread_budget.cpp.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <Eigen/Core>

#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/openmp/utils_openmp.hpp>

namespace omp_utils = ctrex::cutils::openmp;

namespace ctrex::test::utils {

namespace {

/** @brief Returns the size of a team that asks for two threads: 2 where the runtime gives them, else 1. */
int size_of_a_team_of_two() {
    int team = 1;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    return team;
}

/** @brief Returns whether Eigen keeps a thread count of two. It does in a build with OpenMP and without
 *  BLAS, where the runtime offers two threads: Eigen caps a count at the threads of the OpenMP runtime, and
 *  under BLAS its count is always 1. */
bool eigen_keeps_two_threads() {
    const int before = Eigen::nbThreads();
    Eigen::setNbThreads(2);
    const bool keeps = Eigen::nbThreads() == 2;
    Eigen::setNbThreads(before);
    return keeps;
}

} // namespace

/** @brief The budget of the library starts at 1, the setter returns the former budget and refuses a value
 *  below 1, and the thread count of the process is not touched. */
TEST(ThreadBudget, TheDefaultBudgetIsOneAndTheSetterChecks) {
    EXPECT_EQ(omp_utils::get_num_threads(), 1);
    const int runtime_threads = omp_utils::get_max_threads();
    EXPECT_GE(runtime_threads, 1);

    EXPECT_EQ(omp_utils::set_num_threads(3), 1);
    EXPECT_EQ(omp_utils::get_num_threads(), 3);
    EXPECT_EQ(omp_utils::get_max_threads(), runtime_threads);  // the budget is the library's alone

    for (const int below_one : {0, -3}) {
        try {
            (void)omp_utils::set_num_threads(below_one);
            ADD_FAILURE() << "a budget of " << below_one << " was taken";
        } catch (const std::invalid_argument& e) {
            EXPECT_EQ(std::string(e.what()),
                      "set_num_threads: n_threads must be >= 1. Got: " + std::to_string(below_one));
        }
        EXPECT_EQ(omp_utils::get_num_threads(), 3);
    }

    EXPECT_EQ(omp_utils::set_num_threads(1), 3);
    EXPECT_EQ(omp_utils::get_num_threads(), 1);
}

/** @brief A region stays serial for a budget of 1 or less, for work below the threshold and inside a team of
 *  the caller. Otherwise it takes its budget. */
TEST(ThreadBudget, ThreadsForFollowsTheBudgetTheWorkAndTheTeam) {
    const double threshold = omp_utils::parallel_work_threshold;
    EXPECT_EQ(threshold, 1.0e6);
    EXPECT_EQ(omp_utils::threads_for(1, 1e12), 1);
    EXPECT_EQ(omp_utils::threads_for(0, 1e12), 1);
    EXPECT_EQ(omp_utils::threads_for(4, threshold - 1.0), 1);
    EXPECT_EQ(omp_utils::threads_for(4, threshold), 4);

    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    std::array<int, 2> inside{0, 0};
    #pragma omp parallel num_threads(2)
    {
        inside[static_cast<std::size_t>(omp_get_thread_num())] = omp_utils::threads_for(4, 1e12);
    }
    EXPECT_EQ(inside[0], 1);
    EXPECT_EQ(inside[1], 1);
}

/** @brief The probe is off by default, records the largest team while it is on and forgets it at a reset. */
TEST(ThreadBudget, TheTeamProbeRecordsTheLargestTeam) {
    omp_utils::team_probe::reset();
    #pragma omp parallel num_threads(2)
    {
        omp_utils::team_probe::record();
    }
    EXPECT_EQ(omp_utils::team_probe::max_team(), 0);  // off: nothing is recorded

    omp_utils::team_probe::enable(true);
    omp_utils::team_probe::record();  // outside a region the team is one thread
    EXPECT_EQ(omp_utils::team_probe::max_team(), 1);
    #pragma omp parallel num_threads(2)
    {
        omp_utils::team_probe::record();
    }
    EXPECT_EQ(omp_utils::team_probe::max_team(), size_of_a_team_of_two());
    omp_utils::team_probe::record();  // a smaller team later does not lower the maximum
    EXPECT_EQ(omp_utils::team_probe::max_team(), size_of_a_team_of_two());

    omp_utils::team_probe::reset();
    EXPECT_EQ(omp_utils::team_probe::max_team(), 0);
    omp_utils::team_probe::enable(false);
}

/** @brief The guard sets Eigen's thread count to its budget, takes 1 for a budget below 1, and restores the
 *  former count. Inside a team of a caller it writes nothing. The counts stay within two threads, because
 *  Eigen caps a count at the threads of the OpenMP runtime, which are three or four on a test machine. */
TEST(ThreadBudget, TheEigenGuardSetsAndRestores) {
    if (!eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const int before = Eigen::nbThreads();
    Eigen::setNbThreads(2);
    {
        const omp_utils::EigenThreadBudgetGuard guard(1);
        EXPECT_EQ(Eigen::nbThreads(), 1);
        {
            const omp_utils::EigenThreadBudgetGuard wider(2);
            EXPECT_EQ(Eigen::nbThreads(), 2);
        }
        EXPECT_EQ(Eigen::nbThreads(), 1);  // the inner guard gave the count of the outer one back
    }
    EXPECT_EQ(Eigen::nbThreads(), 2);
    {
        // Eigen reads a count of 0 as every thread of the runtime, the guard takes 1 for it
        const omp_utils::EigenThreadBudgetGuard below_one(0);
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
    EXPECT_EQ(Eigen::nbThreads(), 2);

    if (size_of_a_team_of_two() == 2) {
        std::array<int, 2> under_the_guard{0, 0};
        #pragma omp parallel num_threads(2)
        {
            const omp_utils::EigenThreadBudgetGuard inert(1);
            under_the_guard[static_cast<std::size_t>(omp_get_thread_num())] = Eigen::nbThreads();
        }
        EXPECT_EQ(under_the_guard[0], 2);  // no member of the team wrote the count
        EXPECT_EQ(under_the_guard[1], 2);
        EXPECT_EQ(Eigen::nbThreads(), 2);
    }
    Eigen::setNbThreads(before);
}

} /* End of namespace ctrex::test::utils */
