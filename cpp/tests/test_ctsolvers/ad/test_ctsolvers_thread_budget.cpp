// The thread budget of a T-solver (CTSolverOptions::n_threads): 1 by default and checked, the regions of a
// solver form a team only under a budget above 1 and above the work threshold, a wrapper hands its budget to
// its inner solver, and a path does not depend on the budget.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;
namespace omp_utils = ctrex::utils::openmp;
using ctrex::ctsolvers::ad::CTSolverOptions;

namespace ctrex::test::ctsolvers::ad::thread_budget {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

/** @brief A design of n rows, p variables and p dummies with three active variables. With n = 1200 and
 *  p = 500 a pass over the inactive columns stays above the work threshold of a region, 1e6 entries, also
 *  after the first variables became active. */
struct Design {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    Design(Eigen::Index n, Eigen::Index p) : X(n, p), D(n, p), y(n) {
        dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 101);
        dummygen::generate_dummies(D, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 202);
        ct::MatrixXcd noise(n, 1);
        dummygen::generate_dummies(noise, static_cast<std::size_t>(n), 1, 303);
        y = 3.0 * X.col(1) - 2.0 * X.col(4) + 2.5 * X.col(7) + noise.col(0);
    }
};

/** @brief The large design of the tests, built once. */
const Design& large_design() {
    static const Design design(1200, 500);
    return design;
}

/** @brief Returns the groups of the informed elastic nets: five neighbouring columns per group. */
Eigen::VectorXi groups_of_five(Eigen::Index p) {
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) { groups(j) = static_cast<int>(j / 5); }
    return groups;
}

/** @brief Builds a solver of type T, with groups of five for the informed elastic nets. */
template <typename T>
std::unique_ptr<T> make_solver(MatMap& X, MatMap& D, VecMap& y, const CTSolverOptions& options) {
    if constexpr (std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>) {
        return std::make_unique<T>(X, D, y, groups_of_five(X.cols()), options);
    } else {
        return std::make_unique<T>(X, D, y, options);
    }
}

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

/** @brief Returns the text of the exception that @p action throws, or a note that none came. */
template <typename Action>
std::string refusal_of(Action&& action) {
    try {
        action();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(no std::invalid_argument)";
}

/** @brief True when two matrices hold the same bits. */
template <typename Matrix>
bool same_bits(const Matrix& A, const Matrix& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
}

} // namespace

/** @brief The budget is 1 by default, a value below 1 is refused at construction and by the setter, the
 *  setter of a wrapper keeps to the same rule, and the budget is no part of the archive. */
TEST(CTSolverThreadBudget, TheBudgetIsOneByDefaultAndChecked) {
    Design d(40, 10);
    MatMap Xm(d.X.data(), d.X.rows(), d.X.cols());
    MatMap Dm(d.D.data(), d.D.rows(), d.D.cols());
    VecMap ym(d.y.data(), d.y.size());
    const CTSolverOptions reader{.normalize = false, .intercept = false};
    EXPECT_EQ(reader.n_threads, 1);

    lars::CTSolverLARS solver(Xm, Dm, ym, reader);
    EXPECT_EQ(solver.get_num_threads(), 1);
    solver.set_num_threads(3);
    EXPECT_EQ(solver.get_num_threads(), 3);
    EXPECT_EQ(refusal_of([&] { solver.set_num_threads(0); }), "CTLARS: n_threads must be >= 1. Got: 0");
    EXPECT_EQ(solver.get_num_threads(), 3);

    CTSolverOptions below_one = reader;
    below_one.n_threads = 0;
    const std::string refusal = "CT-solver: n_threads must be >= 1. Got: 0";
    EXPECT_EQ(refusal_of([&] { lars::CTSolverLARS refused(Xm, Dm, ym, below_one); }), refusal);
    EXPECT_EQ(refusal_of([&] { omp::CTSolverOMP refused(Xm, Dm, ym, below_one); }), refusal);
    EXPECT_EQ(refusal_of([&] { lars::CTSolverENETAug refused(Xm, Dm, ym, below_one); }), refusal);
    EXPECT_EQ(refusal_of([&] { lars::CTSolverIENETAug refused(Xm, Dm, ym, groups_of_five(10), below_one); }),
              refusal);

    lars::CTSolverENETAug wrapper(Xm, Dm, ym, reader);
    EXPECT_EQ(wrapper.get_num_threads(), 1);
    wrapper.set_num_threads(2);
    EXPECT_EQ(wrapper.get_num_threads(), 2);
    EXPECT_EQ(refusal_of([&] { wrapper.set_num_threads(-1); }), "CTENETAug: n_threads must be >= 1. Got: -1");
    EXPECT_EQ(wrapper.get_num_threads(), 2);

    // A loaded solver starts at 1, whatever the budget of the solver that was saved
    const std::string file = ::testing::TempDir() + "ctsolver_thread_budget.bin";
    solver.execute_step(2, true);
    solver.save(file);
    const auto loaded = lars::CTSolverLARS::load(file, Xm, Dm);
    EXPECT_EQ(loaded.get_num_threads(), 1);
    std::remove(file.c_str());
}

/** @brief A solver runs its regions on one thread by default. Under a budget of 2 they form a team of two
 *  where a pass reaches the work threshold, and stay serial on a small design. */
TEST(CTSolverThreadBudget, TheRegionsOfASolverFollowItsBudget) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const Design& large = large_design();
    ct::MatrixXcd X = large.X, D = large.D;
    ct::VectorXcd y = large.y;
    MatMap Xm(X.data(), X.rows(), X.cols());
    MatMap Dm(D.data(), D.rows(), D.cols());
    VecMap ym(y.data(), y.size());

    // A writer, so the regions of the preprocessing run too
    const auto team_of = [&](const CTSolverOptions& options) {
        return largest_team_during([&] {
            lars::CTSolverLARS solver(Xm, Dm, ym, options);
            solver.execute_step(2, true);
        });
    };
    EXPECT_EQ(team_of(CTSolverOptions{}), 1);
    EXPECT_EQ(team_of(CTSolverOptions{.n_threads = 2}), 2);

    // The setter gives the budget as the options do
    EXPECT_EQ(largest_team_during([&] {
                  lars::CTSolverLARS solver(Xm, Dm, ym, CTSolverOptions{});
                  solver.set_num_threads(2);
                  solver.execute_step(2, true);
              }), 2);

    // Below the work threshold a budget forms no team
    Design small(60, 20);
    MatMap Xs(small.X.data(), small.X.rows(), small.X.cols());
    MatMap Ds(small.D.data(), small.D.rows(), small.D.cols());
    VecMap ys(small.y.data(), small.y.size());
    EXPECT_EQ(largest_team_during([&] {
                  lars::CTSolverLARS solver(Xs, Ds, ys, CTSolverOptions{.n_threads = 2});
                  solver.execute_step(2, true);
              }), 1);
}

/** @brief The regions of the path of a wrapper are the ones of its inner solver, which takes the budget at
 *  construction and from the setter of the wrapper. Both flags are off, so no standardization forms a team. */
TEST(CTSolverThreadBudget, AWrapperHandsItsBudgetToItsInnerSolver) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const Design& large = large_design();
    ct::MatrixXcd X = large.X, D = large.D;
    ct::VectorXcd y = large.y;
    MatMap Xm(X.data(), X.rows(), X.cols());
    MatMap Dm(D.data(), D.rows(), D.cols());
    VecMap ym(y.data(), y.size());
    const CTSolverOptions serial{.normalize = false, .intercept = false, .lambda2 = 0.5};
    CTSolverOptions two = serial;
    two.n_threads = 2;

    const auto team_of = [&](auto build, bool by_setter) {
        return largest_team_during([&] {
            auto solver = build(by_setter ? serial : two);
            if (by_setter) { solver->set_num_threads(2); }
            solver->execute_step(2, true);
        });
    };
    const auto enet = [&](const CTSolverOptions& o) { return make_solver<lars::CTSolverENETAug>(Xm, Dm, ym, o); };
    const auto ienet = [&](const CTSolverOptions& o) { return make_solver<lars::CTSolverIENETAug>(Xm, Dm, ym, o); };

    EXPECT_EQ(largest_team_during([&] { enet(serial)->execute_step(2, true); }), 1);
    EXPECT_EQ(team_of(enet, /*by_setter=*/false), 2);
    EXPECT_EQ(team_of(enet, /*by_setter=*/true), 2);
    EXPECT_EQ(largest_team_during([&] { ienet(serial)->execute_step(2, true); }), 1);
    EXPECT_EQ(team_of(ienet, /*by_setter=*/false), 2);
    EXPECT_EQ(team_of(ienet, /*by_setter=*/true), 2);
}

/** @brief The column passes of the preprocessing give the same bits on a team of four as on one thread, for
 *  the statistics, the standardized matrix and the matrix that is restored from it. */
TEST(CTSolverThreadBudget, ThePreprocessingGivesTheSameBitsOnATeam) {
    namespace su_preproc = ctrex::ctsolvers::ad::solver_utils::preprocessing;
    const Design d(300, 200);
    struct Pass {
        ct::MatrixXcd standardized, restored;
        ct::VectorXcd means;
        ct::VectorXd scales;
        std::vector<std::size_t> dropped;
    };
    const auto pass_with = [&](int n_threads) {
        Pass pass;
        ct::MatrixXcd X = d.X;
        X.col(17).setConstant(ct::Scalar(2.0, -1.0));  // a column without variation is dropped
        su_preproc::preprocess_mat_statistics(X, /*center=*/true, /*normalize=*/true, ct::epsilon, pass.means,
                                       pass.scales, pass.dropped, su_preproc::CTSolverScalingMode::ZSCORE, n_threads);
        pass.standardized = X;
        su_preproc::restore_mat_statistics(X, true, pass.means, true, pass.scales, n_threads);
        pass.restored = X;
        return pass;
    };
    const Pass one = pass_with(1);
    const Pass four = pass_with(4);
    EXPECT_TRUE(same_bits(one.standardized, four.standardized));
    EXPECT_TRUE(same_bits(one.restored, four.restored));
    EXPECT_TRUE(same_bits(one.means, four.means));
    EXPECT_EQ((one.scales - four.scales).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ(one.dropped, four.dropped);
    EXPECT_EQ(one.dropped, std::vector<std::size_t>{17});

    // The team size is the caller's: the function forms the team it is given, also on a small matrix
    if (size_of_a_team_of_two() == 2) {
        EXPECT_EQ(largest_team_during([&] { (void)pass_with(2); }), 2);
        EXPECT_EQ(largest_team_during([&] { (void)pass_with(1); }), 1);
    }
}

template <typename T>
class CTSolverThreadBudgetOfEverySolver : public ::testing::Test {};

using EverySolver = ::testing::Types<lars::CTSolverLARS, lars::CTSolverENET, lars::CTSolverENETAug,
                                     lars::CTSolverIENET, lars::CTSolverIENETAug, omp::CTSolverOMP>;
TYPED_TEST_SUITE(CTSolverThreadBudgetOfEverySolver, EverySolver);

/** @brief A solver with a budget of 4 standardizes the design to the same bits and takes the same path, bit
 *  for bit, as with a budget of 1. */
TYPED_TEST(CTSolverThreadBudgetOfEverySolver, ThePathDoesNotDependOnTheBudget) {
    const lg::ScopedWarningsOff quiet(true);
    const Design& large = large_design();

    using Actions = std::remove_cvref_t<decltype(std::declval<const TypeParam&>().get_actions())>;
    struct Run {
        ct::MatrixXcd X_standardized;
        Actions actions;
        ct::VectorXcd beta;
    };
    const auto run_with = [&](int n_threads) {
        ct::MatrixXcd X = large.X, D = large.D;
        ct::VectorXcd y = large.y;
        MatMap Xm(X.data(), X.rows(), X.cols());
        MatMap Dm(D.data(), D.rows(), D.cols());
        VecMap ym(y.data(), y.size());
        auto solver = make_solver<TypeParam>(Xm, Dm, ym, CTSolverOptions{.n_threads = n_threads, .lambda2 = 0.5});
        solver->execute_step(3, true);
        return Run{X, solver->get_actions(), solver->get_beta(-1)};
    };

    const Run one = run_with(1);
    const Run four = run_with(4);
    EXPECT_GE(one.actions.size(), 3u);
    EXPECT_EQ(one.actions, four.actions);
    EXPECT_TRUE(same_bits(one.X_standardized, four.X_standardized));
    EXPECT_TRUE(same_bits(one.beta, four.beta));
}

/** @brief The steps of every solver run on a team of two under a budget of 2 and on one thread by default. The
 *  constructor and the first steps come before the count, so their regions cannot stand in for those of a step. */
TYPED_TEST(CTSolverThreadBudgetOfEverySolver, TheStepsRunOnTheBudget) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const lg::ScopedWarningsOff quiet(true);
    const Design& large = large_design();
    ct::MatrixXcd X = large.X, D = large.D;
    ct::VectorXcd y = large.y;
    MatMap Xm(X.data(), X.rows(), X.cols());
    MatMap Dm(D.data(), D.rows(), D.cols());
    VecMap ym(y.data(), y.size());
    const auto team_of_the_steps = [&](int n_threads) {
        const CTSolverOptions options{.normalize = false, .intercept = false, .n_threads = n_threads, .lambda2 = 0.5};
        auto solver = make_solver<TypeParam>(Xm, Dm, ym, options);
        solver->execute_step(1, true);
        const std::size_t steps = solver->get_num_steps();
        const int team = largest_team_during([&] { solver->execute_step(3, true); });
        EXPECT_GT(solver->get_num_steps(), steps) << "no step was counted";
        return team;
    };
    EXPECT_EQ(team_of_the_steps(1), 1);
    EXPECT_EQ(team_of_the_steps(2), 2);
}

} /* End of namespace ctrex::test::ctsolvers::ad::thread_budget */
