// The thread budget of the library (cutils/openmp): the default budget of 1 and its setter, the team size of
// a region from a budget and its work, the probe that records team sizes, the guard of Eigen's thread count,
// and the dummy generator as a kernel that takes a budget. After the reference's test_utils_thread_budget.cpp.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Core>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/eigen_threads.hpp"

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace omp_utils = ctrex::utils::openmp;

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

/** @brief Sets the default team of the OpenMP runtime while an instance lives. Under a team of two a region
 *  that took the team of the runtime shows as two threads, under a team of one as one thread. */
struct RuntimeTeamScope {
    int previous = omp_get_max_threads();
    explicit RuntimeTeamScope(int n_threads) { omp_set_num_threads(n_threads); }
    ~RuntimeTeamScope() { omp_set_num_threads(previous); }
    RuntimeTeamScope(const RuntimeTeamScope&) = delete;
    RuntimeTeamScope& operator=(const RuntimeTeamScope&) = delete;
};

/** @brief Returns the largest team that the regions of the library ran on while @p run was executed. */
template <typename Run>
int largest_team_during(Run&& run) {
    omp_utils::team_probe::enable(true);
    omp_utils::team_probe::reset();
    run();
    const int team = omp_utils::team_probe::max_team();
    omp_utils::team_probe::enable(false);
    omp_utils::team_probe::reset();
    return team;
}

/** @brief True when two matrices hold the same bits. */
bool same_bits(const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
}

/** @brief A guard of Eigen's thread count in a thread of its own. It is alive when the constructor returns,
 *  and a test ends it with end(). */
class GuardInAnotherThread {
public:
    explicit GuardInAnotherThread(int budget)
        : thread_([this, budget] {
              const omp_utils::EigenThreadBudgetGuard guard(budget);
              alive_.set_value();
              may_end_.get_future().wait();
          }) {
        alive_.get_future().wait();
    }

    /** @brief Ends the guard and returns when its thread is done. */
    void end() {
        may_end_.set_value();
        thread_.join();
    }

private:
    std::promise<void> alive_;
    std::promise<void> may_end_;
    std::thread thread_;  // the last member, because the thread uses the two promises
};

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
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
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

/** @brief The count of the host comes back also when the last guard ends in a thread whose OpenMP limit is lower
 *  than that count: Eigen caps a count at the limit of the calling thread. The limit of the thread stays. */
TEST(ThreadBudget, TheCountOfTheHostComesBackUnderALowerLimitOfTheThread) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const fx::EigenThreadsScope host(2);
    const RuntimeTeamScope lower_limit(1);
    {
        const omp_utils::EigenThreadBudgetGuard pin(1);
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
    EXPECT_EQ(Eigen::nbThreads(), 2);
    EXPECT_EQ(omp_get_max_threads(), 1);  // the limit of the thread is as it was
}

/** @brief Nested guards that four threads enter and leave at the same time leave Eigen's thread count as it
 *  was before, in every round. */
TEST(ThreadBudget, TheGuardsOfSeveralThreadsLeaveTheCountAsItWas) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const fx::EigenThreadsScope host(2);
    for (int round = 0; round < 100; ++round) {
        std::atomic<int> waiting{4};
        std::vector<std::thread> callers;
        for (const int budget : {1, 2, 1, 2}) {
            callers.emplace_back([&waiting, budget] {
                --waiting;
                while (waiting.load() > 0) { std::this_thread::yield(); }  // the four threads start together
                for (int repeat = 0; repeat < 50; ++repeat) {
                    const omp_utils::EigenThreadBudgetGuard outer(budget);
                    std::this_thread::yield();  // lets another thread in while the guard is alive
                    const omp_utils::EigenThreadBudgetGuard inner(3 - budget);
                }
            });
        }
        for (std::thread& caller : callers) { caller.join(); }
        ASSERT_EQ(Eigen::nbThreads(), 2) << "round " << round;
    }
}

/** @brief A pin of one thread holds while a guard of two threads begins and ends in another thread. */
TEST(ThreadBudget, APinOfOneHoldsThroughTheGuardOfAnotherThread) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const fx::EigenThreadsScope host(2);
    {
        const omp_utils::EigenThreadBudgetGuard pin(1);
        GuardInAnotherThread other(2);
        EXPECT_EQ(Eigen::nbThreads(), 1);
        other.end();
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
    EXPECT_EQ(Eigen::nbThreads(), 2);
}

/** @brief The guards of one thread nest as they do alone while an older guard lives in another thread, and
 *  the end of that older guard does not lift the pin. */
TEST(ThreadBudget, TheNestingOfAThreadIsItsOwn) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const fx::EigenThreadsScope host(2);
    GuardInAnotherThread older(2);
    {
        const omp_utils::EigenThreadBudgetGuard pin(1);
        EXPECT_EQ(Eigen::nbThreads(), 1);
        {
            const omp_utils::EigenThreadBudgetGuard wider(2);
            EXPECT_EQ(Eigen::nbThreads(), 2);
        }
        EXPECT_EQ(Eigen::nbThreads(), 1);
        older.end();
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
    EXPECT_EQ(Eigen::nbThreads(), 2);
}

/** @brief The work of a loop of seeded engines counts every draw and every seeding, in entries of a plain
 *  pass: 5,000 columns of 150 complex entries lie above the threshold, 20 columns of 25 below it. */
TEST(ThreadBudget, TheWorkOfASeededLoopCountsDrawsAndSeedings) {
    EXPECT_EQ(dummygen::seeded_loop_work(3, 10, 100.0), 3.0 * (10.0 * 80.0 + 100.0));
    EXPECT_EQ(dummygen::seeded_loop_work(10, 0, dummygen::seed_seq_engine_work), 320'000.0);
    EXPECT_GE(dummygen::seeded_loop_work(5000, 2 * 150, dummygen::seed_seq_engine_work),
              omp_utils::parallel_work_threshold);
    EXPECT_LT(dummygen::seeded_loop_work(20, 2 * 25, dummygen::seed_seq_engine_work),
              omp_utils::parallel_work_threshold);
}

/** @brief The two dummy generators run on one thread by default, also where the OpenMP runtime would give a
 *  team. Under a budget of their own or of the library they form a team, also where the runtime would give
 *  none, and they draw the same numbers there. */
TEST(ThreadBudget, TheDummyGeneratorFollowsItsBudget) {
    const std::size_t n = 400;
    const std::size_t p = 300;
    ct::VectorXcd quotients(3);
    quotients << ct::Scalar(1.0, 0.0), ct::Scalar(-0.3, 0.6), ct::Scalar(0.0, 0.0);
    const auto draw = [&](bool matched, ct::MatrixXcd& D, auto... n_threads) {
        if (matched) {
            dummygen::generate_matched_dummies(D, n, p, 11, quotients, 0, n_threads...);
        } else {
            dummygen::generate_dummies(D, n, p, 11, dummygen::DummyDistribution::complex_gaussian(), 0, n_threads...);
        }
    };
    for (const bool matched : {false, true}) {
        SCOPED_TRACE(matched ? "generate_matched_dummies" : "generate_dummies");
        ct::MatrixXcd serial(n, p);
        {
            const RuntimeTeamScope runtime(2);
            EXPECT_EQ(largest_team_during([&] { draw(matched, serial); }), 1);
        }

        if (size_of_a_team_of_two() < 2) { continue; }
        const RuntimeTeamScope runtime(1);
        ct::MatrixXcd own_budget(n, p);
        EXPECT_EQ(largest_team_during([&] { draw(matched, own_budget, 2); }), 2);
        EXPECT_TRUE(same_bits(own_budget, serial));

        ct::MatrixXcd library_budget(n, p);
        const int former = omp_utils::set_num_threads(2);
        EXPECT_EQ(largest_team_during([&] { draw(matched, library_budget); }), 2);
        EXPECT_EQ(omp_utils::set_num_threads(former), 2);
        EXPECT_TRUE(same_bits(library_budget, serial));
    }
    EXPECT_EQ(omp_utils::get_num_threads(), 1);
}

/** @brief A matrix of 150 by 5,000 has fewer entries than the work threshold, yet its draws and its 5,000
 *  seedings lie far above it, so the generator forms a team. 20 columns form one from 150 rows on, because
 *  a complex entry counts as two draws, and stay on one thread with 25 rows. */
TEST(ThreadBudget, AGeneratorThatSeedingDominatesFormsATeam) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const RuntimeTeamScope runtime(1);
    const std::size_t n = 150;
    const std::size_t p = 5000;
    ASSERT_LT(static_cast<double>(n * p), omp_utils::parallel_work_threshold);
    ct::MatrixXcd wide(n, p);
    EXPECT_EQ(largest_team_during([&] {
                  dummygen::generate_dummies(wide, n, p, 11, dummygen::DummyDistribution::complex_gaussian(), 0, 2);
              }), 2);

    // 20 * (2 * 150 * 80 + 32,000) = 1.12e6, and 8.8e5 if an entry were one draw
    ct::MatrixXcd narrow(n, 20);
    EXPECT_EQ(largest_team_during([&] {
                  dummygen::generate_dummies(narrow, n, 20, 11, dummygen::DummyDistribution::complex_gaussian(), 0, 2);
              }), 2);

    ct::MatrixXcd small(25, 20);
    EXPECT_EQ(largest_team_during([&] {
                  dummygen::generate_dummies(small, 25, 20, 11, dummygen::DummyDistribution::complex_gaussian(), 0, 2);
              }), 1);
}

} /* End of namespace ctrex::test::utils */
