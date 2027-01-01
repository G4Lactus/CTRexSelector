// The thread options of a selector: experiments in sequence and one thread by default, the K-loop on
// max_outer_threads under parallel experiments, and max_inner_threads as the budget of the solvers and of
// the column passes of the selector. After the reference's test_utils_thread_budget.cpp.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/quiet_control.hpp"

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;
namespace er = ctrex::ctrex_selector_methods::ad::utils::experiment_runner;
namespace disp = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch;
namespace fx = ctrex::test::support;
namespace omp_utils = ctrex::utils::openmp;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_thread_budget {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

/** @brief A white complex design of n rows and p variables with three active variables. */
struct Design {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Design(Eigen::Index n, Eigen::Index p) : X(n, p), y(n) {
        dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 101);
        ct::MatrixXcd noise(n, 1);
        dummygen::generate_dummies(noise, static_cast<std::size_t>(n), 1, 303);
        y = 3.0 * X.col(1) - 2.0 * X.col(4) + 2.5 * X.col(7) + noise.col(0);
    }
};

/** @brief The large design of the tests, built once: 1e6 entries, the work threshold of a region. With as
 *  many dummies a pass of a solver over its inactive columns stays above the threshold as well. */
const Design& large_design() {
    static const Design design(500, 2000);
    return design;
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

/** @brief Returns the text of the std::invalid_argument that @p action throws, or a note that none came. */
template <typename Action>
std::string refusal_of(Action&& action) {
    try {
        action();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(no std::invalid_argument)";
}

/** @brief True when two matrices or vectors hold the same bits. */
template <typename Derived>
bool same_bits(const Eigen::PlainObjectBase<Derived>& A, const Eigen::PlainObjectBase<Derived>& B) {
    using Entry = typename Derived::Scalar;
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(Entry)) == 0;
}

/** @brief True when two results of a selection hold the same bits in every field. */
bool same_result(const tc::CTRexResult& a, const tc::CTRexResult& b) {
    return same_bits(a.selected_var, b.selected_var) && a.selected_indices == b.selected_indices &&
           std::memcmp(&a.v_thresh, &b.v_thresh, sizeof(double)) == 0 && a.T_stop == b.T_stop &&
           a.T_star == b.T_star && a.num_dummies == b.num_dummies &&
           a.dummy_multiplier_L == b.dummy_multiplier_L && same_bits(a.R_mat, b.R_mat) &&
           same_bits(a.FDP_hat_mat, b.FDP_hat_mat) && same_bits(a.Phi_mat, b.Phi_mat) &&
           same_bits(a.Phi_prime, b.Phi_prime) && same_bits(a.voting_grid, b.voting_grid);
}

/** @brief A control for a short run: two experiments and as many dummies as variables. */
tc::CTRexControl short_run() {
    auto control = fx::quiet_control<tc::CTRexControl>(3);
    control.K = 2;
    control.max_dummy_multiplier = 1;
    return control;
}

/** @brief Selector probe that reads what the selector states to its runner and builds a design alone. */
class RunnerThreadProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    using tc::CTRexSelector::prepare_dummies_for_L_step;
    int runner_outer_threads() const { return experiment_runner_->get_max_outer_threads(); }
    int runner_inner_threads() const { return experiment_runner_->get_max_inner_threads(); }
};

/** @brief Runner probe that hands out the solver of an experiment. */
class SolverProbeRunner : public er::ExperimentRunner {
public:
    using er::ExperimentRunner::ExperimentRunner;
    using er::ExperimentRunner::make_solver;
};

/** @brief Selector probe that runs the setup of T-Rex+DA alone and reads its neighbor lists. */
class NeighborScanProbe : public da::CTRexDASelector {
public:
    using da::CTRexDASelector::CTRexDASelector;
    using da::CTRexDASelector::gr_j_list_;
    using da::CTRexDASelector::on_select_begin;
};

} // namespace

/** @brief The experiments run in sequence and every budget is 1 by default. A thread option below 1 is
 *  refused under the name of the selector that was built, before X is touched. */
TEST(CTRexThreadBudget, TheThreadOptionsAreSerialByDefaultAndChecked) {
    const tc::CTRexControl defaults;
    EXPECT_FALSE(defaults.parallel_rnd_experiments);
    EXPECT_EQ(defaults.max_outer_threads, 1);
    EXPECT_EQ(defaults.max_inner_threads, 1);

    Design d(40, 10);
    const ct::MatrixXcd X0 = d.X;
    MatMap Xm(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap ym(d.y.data(), d.y.size());

    auto outer = short_run();
    outer.max_outer_threads = 0;  // refused also while the experiments run in sequence
    EXPECT_EQ(refusal_of([&] { tc::CTRexSelector refused(Xm, ym, 0.2, outer); }),
              "CTRexSelector: max_outer_threads must be >= 1. Got: 0");

    auto inner = fx::quiet_control<da::CTRexDAControl>(3);
    inner.max_inner_threads = -2;
    EXPECT_EQ(refusal_of([&] { da::CTRexDASelector refused(Xm, ym, 0.2, inner); }),
              "CTRexDASelector: max_inner_threads must be >= 1. Got: -2");

    auto grouped = fx::quiet_control<tg::CTRexGVSControl>(3);
    grouped.max_inner_threads = 0;
    EXPECT_EQ(refusal_of([&] { tg::CTRexGVSSelector refused(Xm, ym, 0.2, grouped); }),
              "CTRexGVSSelector: max_inner_threads must be >= 1. Got: 0");
    EXPECT_TRUE(same_bits(d.X, X0));
}

/** @brief The selector hands the outer count to its runner only under parallel experiments, capped at K, and
 *  the inner budget in both modes. */
TEST(CTRexThreadBudget, TheSelectorHandsItsThreadOptionsToTheRunner) {
    struct Case { bool parallel; int outer; int inner; int runner_outer; int runner_inner; };
    for (const Case& c : {Case{false, 1, 1, 1, 1}, Case{false, 4, 3, 1, 3}, Case{true, 2, 1, 2, 1},
                          Case{true, 50, 2, 4, 2}}) {
        Design d(40, 10);
        MatMap Xm(d.X.data(), d.X.rows(), d.X.cols());
        const VecMap ym(d.y.data(), d.y.size());
        auto control = short_run();
        control.K = 4;
        control.parallel_rnd_experiments = c.parallel;
        control.max_outer_threads = c.outer;
        control.max_inner_threads = c.inner;
        const RunnerThreadProbe selector(Xm, ym, 0.2, control);
        EXPECT_EQ(selector.runner_outer_threads(), c.runner_outer) << c.parallel << " " << c.outer;
        EXPECT_EQ(selector.runner_inner_threads(), c.runner_inner) << c.parallel << " " << c.inner;
    }
}

/** @brief The runner is serial by default, refuses a thread option below 1 and keeps what it had, and every
 *  solver that it builds takes the inner budget. */
TEST(CTRexThreadBudget, TheRunnerChecksItsThreadOptionsAndHandsTheBudgetToItsSolvers) {
    Design d(40, 10);
    ct::MatrixXcd D(40, 10);
    dummygen::generate_dummies(D, 40, 10, 202);
    const auto set_design = [&](er::ExperimentRunner& runner) {
        runner.set_design(Eigen::Map<const Eigen::MatrixXcd>(d.X.data(), d.X.rows(), d.X.cols()),
                          Eigen::Map<const Eigen::VectorXcd>(d.y.data(), d.y.size()),
                          std::vector<ct::MatrixXcd>(2, D));
    };

    SolverProbeRunner runner(/*K=*/2, d.X.cols());
    EXPECT_EQ(runner.get_max_outer_threads(), 1);
    EXPECT_EQ(runner.get_max_inner_threads(), 1);
    set_design(runner);
    EXPECT_EQ(runner.make_solver(0)->get_num_threads(), 1);

    runner.set_thread_options(/*max_outer_threads=*/2, /*max_inner_threads=*/3);
    const std::string who = "CT-Rex selector (experiment runner): ";
    EXPECT_EQ(refusal_of([&] { runner.set_thread_options(0, 5); }), who + "max_outer_threads must be >= 1. Got: 0");
    EXPECT_EQ(refusal_of([&] { runner.set_thread_options(5, -1); }), who + "max_inner_threads must be >= 1. Got: -1");
    EXPECT_EQ(runner.get_max_outer_threads(), 2);
    EXPECT_EQ(runner.get_max_inner_threads(), 3);
    for (const auto type : {disp::CTSolverType::CTLARS, disp::CTSolverType::CTOMP,
                            disp::CTSolverType::CTENET_AUG}) {
        runner.set_solver(type);
        set_design(runner);
        EXPECT_EQ(runner.make_solver(1)->get_num_threads(), 3) << disp::solver_type_name(type);
    }
}

/** @brief Every column pass of the normalizer runs on one thread by default, also where the OpenMP runtime
 *  would give a team. Under a budget at the work threshold it forms a team, also where the runtime would
 *  give none, and writes the same bits. One row less lies below the threshold and stays serial. */
TEST(CTRexThreadBudget, TheNormalizerPassesFollowTheirBudget) {
    const ct::MatrixXcd& raw = large_design().X;
    ASSERT_EQ(static_cast<double>(raw.size()), omp_utils::parallel_work_threshold);

    ct::MatrixXcd serial = raw;
    dn::NormalizationParams serial_params;
    ct::MatrixXcd serial_normalized;
    ct::MatrixXcd serial_block = raw;
    ct::MatrixXcd serial_shrunk = raw;
    {
        const RuntimeTeamScope runtime(2);
        EXPECT_EQ(largest_team_during([&] { (void)dn::validate_X(serial, /*center=*/true); }), 1);
        EXPECT_EQ(largest_team_during([&] { dn::normalize_X(serial, serial_params, /*center=*/true); }), 1);
        serial_normalized = serial;
        EXPECT_EQ(largest_team_during([&] { dn::denormalize_X(serial, serial_params); }), 1);
        EXPECT_EQ(largest_team_during([&] { dn::normalize_matrix(serial_block, /*center=*/true); }), 1);
        EXPECT_EQ(largest_team_during([&] { (void)dn::relative_column_means(raw); }), 1);
        EXPECT_EQ(largest_team_during([&] { dn::shrink_column_means(serial_shrunk, 0.25); }), 1);
    }

    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const RuntimeTeamScope runtime(1);
    const auto mode = dn::ScalingMode::L2;
    ct::MatrixXcd team = raw;
    dn::NormalizationParams team_params;
    EXPECT_EQ(largest_team_during([&] { (void)dn::validate_X(team, /*center=*/true, mode, 2); }), 2);
    EXPECT_EQ(largest_team_during([&] { dn::normalize_X(team, team_params, /*center=*/true, mode, 2); }), 2);
    EXPECT_TRUE(same_bits(team, serial_normalized));
    EXPECT_TRUE(same_bits(team_params.X_means, serial_params.X_means));
    EXPECT_TRUE(same_bits(team_params.X_scales, serial_params.X_scales));
    EXPECT_EQ(largest_team_during([&] { dn::denormalize_X(team, team_params, 2); }), 2);
    EXPECT_TRUE(same_bits(team, serial));
    ct::MatrixXcd team_block = raw;
    EXPECT_EQ(largest_team_during([&] {
                  dn::normalize_matrix(team_block, /*center=*/true, mode, 2);
              }), 2);
    EXPECT_TRUE(same_bits(team_block, serial_block));
    ct::VectorXcd team_means;
    EXPECT_EQ(largest_team_during([&] { team_means = dn::relative_column_means(raw, 2); }), 2);
    EXPECT_TRUE(same_bits(team_means, dn::relative_column_means(raw)));
    ct::MatrixXcd team_shrunk = raw;
    EXPECT_EQ(largest_team_during([&] { dn::shrink_column_means(team_shrunk, 0.25, 2); }), 2);
    EXPECT_TRUE(same_bits(team_shrunk, serial_shrunk));

    ct::MatrixXcd below = raw.topRows(raw.rows() - 1);
    dn::NormalizationParams below_params;
    EXPECT_EQ(largest_team_during([&] { dn::normalize_X(below, below_params, /*center=*/true, mode, 2); }), 1);
}

/** @brief A default selection stays on one thread, also where the OpenMP runtime would give a team. Under
 *  an inner budget of two the construction, the design, the run and the giving back of X each form a team,
 *  also where the runtime would give none, and the result holds the same bits. */
TEST(CTRexThreadBudget, ASelectionFollowsTheInnerBudget) {
    /** @brief The largest team of each part of a selection, and its result. */
    struct Run {
        int construction = 0, design = 0, selection = 0, restore = 0;
        tc::CTRexResult result;
    };
    const auto run_with = [](int max_inner_threads) {
        Run run;
        ct::MatrixXcd X = large_design().X;
        ct::VectorXcd y = large_design().y;
        MatMap Xm(X.data(), X.rows(), X.cols());
        const VecMap ym(y.data(), y.size());
        auto control = short_run();
        control.max_inner_threads = max_inner_threads;
        {
            std::unique_ptr<RunnerThreadProbe> selector;
            run.construction = largest_team_during([&] {
                selector = std::make_unique<RunnerThreadProbe>(Xm, ym, 0.2, control);
            });
            run.design = largest_team_during([&] { selector->prepare_dummies_for_L_step(X.cols(), /*L_iter=*/1); });
            run.restore = largest_team_during([&] { selector->restore(); });
        }
        run.selection = largest_team_during([&] {
            tc::CTRexSelector selector(Xm, ym, 0.2, control);
            run.result = selector.select();
        });
        return run;
    };

    Run serial;
    {
        const RuntimeTeamScope runtime(2);
        serial = run_with(1);
    }
    EXPECT_EQ(serial.construction, 1);
    EXPECT_EQ(serial.design, 1);
    EXPECT_EQ(serial.restore, 1);
    EXPECT_EQ(serial.selection, 1);
    EXPECT_GE(serial.result.T_stop, 1u);

    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const RuntimeTeamScope runtime(1);
    const Run team = run_with(2);
    EXPECT_EQ(team.construction, 2);
    EXPECT_EQ(team.design, 2);
    EXPECT_EQ(team.restore, 2);
    EXPECT_EQ(team.selection, 2);
    EXPECT_TRUE(same_result(team.result, serial.result));
}

/** @brief Under parallel experiments the K-loop runs on max_outer_threads, also where the OpenMP runtime
 *  would give no team. Without them it runs in sequence, whatever the outer count and the runtime say. The
 *  design is small, so no pass of a kernel forms a team of its own. */
TEST(CTRexThreadBudget, ParallelExperimentsRunOnTheOuterTeam) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const auto team_of = [](int runtime_team, bool parallel, int max_outer_threads, tc::CTRexResult& result) {
        const RuntimeTeamScope runtime(runtime_team);
        Design d(40, 10);
        MatMap Xm(d.X.data(), d.X.rows(), d.X.cols());
        const VecMap ym(d.y.data(), d.y.size());
        auto control = short_run();
        control.K = 4;
        control.parallel_rnd_experiments = parallel;
        control.max_outer_threads = max_outer_threads;
        return largest_team_during([&] {
            tc::CTRexSelector selector(Xm, ym, 0.2, control);
            result = selector.select();
        });
    };

    tc::CTRexResult in_sequence, ignored_count, on_a_team;
    EXPECT_EQ(team_of(2, false, 1, in_sequence), 1);
    EXPECT_EQ(team_of(2, false, 2, ignored_count), 1);
    EXPECT_EQ(team_of(1, true, 2, on_a_team), 2);
    EXPECT_TRUE(same_result(ignored_count, in_sequence));
    EXPECT_TRUE(same_result(on_a_team, in_sequence));
}

/** @brief The neighbor scan of T-Rex+DA takes the inner budget once p * p reaches the work threshold, and
 *  finds the same neighbors on a team. 20 rows keep every other pass below the threshold. */
TEST(CTRexThreadBudget, TheNeighborScanOfTRexDAFollowsTheInnerBudget) {
    const auto scan_with = [](int runtime_team, int max_inner_threads, int& largest_team) {
        const RuntimeTeamScope runtime(runtime_team);
        Design d(20, 1000);
        MatMap Xm(d.X.data(), d.X.rows(), d.X.cols());
        const VecMap ym(d.y.data(), d.y.size());
        auto control = fx::quiet_control<da::CTRexDAControl>(3);
        control.da_method = da::DAMethod::NN;
        control.max_inner_threads = max_inner_threads;
        NeighborScanProbe selector(Xm, ym, 0.2, control);
        largest_team = largest_team_during([&] { selector.on_select_begin(); });
        return selector.gr_j_list_;
    };

    int serial_team = 0;
    const auto serial = scan_with(2, 1, serial_team);
    EXPECT_EQ(serial_team, 1);
    ASSERT_EQ(serial.size(), 1000u);

    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    int team = 0;
    const auto with_team = scan_with(1, 2, team);
    EXPECT_EQ(team, 2);
    EXPECT_TRUE(with_team == serial);
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_thread_budget */
