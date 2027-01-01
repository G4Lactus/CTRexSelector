#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>

#include "../../support/quiet_control.hpp"
#include "../../support/scripted_path.hpp"

namespace er = ctrex::ctrex_selector_methods::ad::utils::experiment_runner;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace ct = ctrex::utils::types;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace fdp = ctrex::ctrex_selector_methods::ad::utils::fdp;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_experiment_runner {

namespace {

/** Column-standardized complex Gaussian test matrix (unit L2 columns). */
ct::MatrixXcd standardized_matrix(Eigen::Index n, Eigen::Index p,
                                 std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n),
                         static_cast<std::size_t>(p), seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        M.col(j).array() -= M.col(j).mean();
        M.col(j) /= M.col(j).norm();
    }
    return M;
}

/** Runner probe whose solver factory throws for one chosen experiment. */
class ThrowingRunner : public er::ExperimentRunner {
public:
    ThrowingRunner(int K, Eigen::Index p_original)
        : er::ExperimentRunner(K, p_original), solvers_built(static_cast<std::size_t>(K), 0) {}

    int throw_at = 1;

    /** The number of solvers built for each experiment, which only the thread of that experiment writes. */
    std::vector<int> solvers_built;

protected:
    std::unique_ptr<ctrex::ctsolvers::ad::CTSolverBase> make_solver(int k) override {
        if (k == throw_at) {
            throw std::invalid_argument("probe: injected solver failure");
        }
        ++solvers_built[static_cast<std::size_t>(k)];
        return er::ExperimentRunner::make_solver(k);
    }
};

/** Runner probe with scripted votes: experiment k votes for variable j at
 *  T = 1 iff k < votes[j] (one step on which the first dummy enters). */
class VotingRunner : public er::ExperimentRunner {
public:
    VotingRunner(int K, std::vector<int> votes)
        : er::ExperimentRunner(K, static_cast<Eigen::Index>(votes.size())),
          K_(K), votes_(std::move(votes)) {}

    /** Runs T = 1 on a zero design (the scripted solvers never read it). */
    er::ExperimentResults run_votes() {
        const auto p = static_cast<Eigen::Index>(votes_.size());
        const Eigen::Index n = 4;
        design_ = ct::MatrixXcd::Zero(n, p);
        response_ = ct::VectorXcd::Zero(n);
        set_design(Eigen::Map<const Eigen::MatrixXcd>(design_.data(), n, p),
                  Eigen::Map<const Eigen::VectorXcd>(response_.data(), n),
                  std::vector<ct::MatrixXcd>(static_cast<std::size_t>(K_),
                                             ct::MatrixXcd::Zero(n, 1)));
        return run(1);
    }

protected:
    std::unique_ptr<ctrex::ctsolvers::ad::CTSolverBase> make_solver(int k) override {
        const std::size_t p = votes_.size();
        ctrex::ctsolvers::ad::SparseBetaPath path;
        path.p_total = p + 1;
        path.steps.resize(2);  // step 0: the empty start
        auto& step = path.steps[1];
        for (std::size_t j = 0; j < p; ++j) {
            if (k < votes_[j]) {
                step.idx.push_back(j);
                step.val.emplace_back(1.0, 0.0);
            }
        }
        step.idx.push_back(p);  // the first dummy enters
        step.val.emplace_back(1.0, 0.0);
        return std::make_unique<fx::ScriptedSolver>(std::move(path));
    }

private:
    int K_;
    std::vector<int> votes_;
    ct::MatrixXcd design_;
    ct::VectorXcd response_;
};

/** Runner probe that hands out the solver of an experiment. */
class SolverProbeRunner : public er::ExperimentRunner {
public:
    using er::ExperimentRunner::ExperimentRunner;
    using er::ExperimentRunner::make_solver;
};

/** Selector probe that reads what the selector states to its runner. */
class RunnerStateProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    bool runner_is_precentered() const { return experiment_runner_->get_precentered(); }
    long long runner_tie_seed_base() const { return experiment_runner_->get_tie_seed_base(); }
};

/** Probe exposing the selector's voting grid. */
class VotingGridProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    ct::VectorXd voting_grid() const { return create_voting_grid(); }
};

/** Selector probe that fails inside the experiment loop: a ThrowingRunner in
 *  the first run (L-loop), or a throw from the evaluation of a T-loop step. */
class FailingSelector : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;

    /** Replaces the runner by one whose solver factory throws for experiment k. */
    void fail_in_the_first_run(int k) {
        auto runner = std::make_unique<ThrowingRunner>(static_cast<int>(ctrex_control_.K), p_);
        runner->set_thread_options(experiment_runner_->get_max_outer_threads(),
                                   experiment_runner_->get_max_inner_threads());
        runner->throw_at = k;
        experiment_runner_ = std::move(runner);
    }

    /** The first T at which the evaluation throws (0: never). */
    Eigen::Index fail_at_T = 0;

protected:
    tc::StepView evaluate_step(const er::ExperimentResults& exp_results,
                                          Eigen::Index T_stop,
                                          Eigen::Index num_dummies,
                                          const ct::VectorXd& voting_grid) override {
        if (fail_at_T > 0 && T_stop >= fail_at_T) {
            throw std::runtime_error("probe: injected T-loop failure");
        }
        return tc::CTRexSelector::evaluate_step(exp_results, T_stop, num_dummies, voting_grid);
    }
};

/** Selector probe whose own constructor throws after the base constructor
 *  has normalized X (as a derived selector's checks do). */
class ThrowingDerivedSelector : public tc::CTRexSelector {
public:
    ThrowingDerivedSelector(Eigen::Map<Eigen::MatrixXcd>& X, const Eigen::Map<Eigen::VectorXcd>& y,
                            double tFDR, const tc::CTRexControl& ctrl)
        : tc::CTRexSelector(X, y, tFDR, ctrl) {
        throw std::invalid_argument("probe: derived check failed");
    }
};

} /* anonymous namespace */

class ExperimentRunnerTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 30;
    static constexpr Eigen::Index p_ = 5;
    static constexpr Eigen::Index nd_ = 8;
    static constexpr int K_ = 4;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;

    void SetUp() override {
        X_ = standardized_matrix(n_, p_, 42);
        // Response correlated with the design so paths make progress
        ct::MatrixXcd noise = standardized_matrix(n_, 1, 43);
        y_ = X_ * ct::VectorXcd::Ones(p_) + 0.5 * noise.col(0);
        y_.array() -= y_.mean();
    }

    std::vector<ct::MatrixXcd> dummy_blocks() const {
        std::vector<ct::MatrixXcd> blocks;
        blocks.reserve(K_);
        for (int k = 0; k < K_; ++k) {
            blocks.push_back(standardized_matrix(
                n_, nd_, 1000u + static_cast<std::uint64_t>(k)));
        }
        return blocks;
    }

    template <typename Runner>
    void set_design(Runner& runner) const {
        Eigen::Map<const Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<const Eigen::VectorXcd> ym(y_.data(), n_);
        runner.set_design(Xm, ym, dummy_blocks());
    }
};

TEST_F(ExperimentRunnerTest, TheRunnerSpeaksAsAPartOfASelector) {
    const std::string who = "CT-Rex selector (experiment runner): ";
    er::ExperimentRunner runner(K_, p_);
    try {
        (void)runner.run(1);
        FAIL() << "expected std::logic_error";
    } catch (const std::logic_error& e) {
        EXPECT_EQ(std::string(e.what()), who + "run() called before set_design().");
    }
    try {
        er::ExperimentRunner none(0, p_);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()), who + "K must be >= 1. Got: 0");
    }
}

TEST_F(ExperimentRunnerTest, ACenteredDesignMakesTheSolversCountTheIntercept) {
    // The runner hands its statement on to every solver it builds
    for (const bool precentered : {false, true}) {
        SolverProbeRunner runner(K_, p_);
        runner.set_precentered(precentered);
        set_design(runner);
        const auto solver = runner.make_solver(0);
        EXPECT_EQ(solver->get_dof().front(), precentered ? 1u : 0u) << "precentered = " << precentered;
    }

    // The selector states its own centering: X and y are centered under center, and the dummy blocks then too
    for (const bool center : {false, true}) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = K_;
        ctrl.center = center;
        const RunnerStateProbe selector(Xm, ym, 0.2, ctrl);
        EXPECT_EQ(selector.runner_is_precentered(), center) << "center = " << center;
    }
}

TEST_F(ExperimentRunnerTest, TheTieSeedOfASolverFollowsTheSeedOfTheSelector) {
    // With a base, the solver of experiment k holds the engine of the seed mix_seed64(base, k)
    SolverProbeRunner seeded(K_, p_);
    seeded.set_tie_seed_base(1234);
    set_design(seeded);
    for (int k = 0; k < K_; ++k) {
        const std::uint64_t mixed = dummygen::mix_seed64(1234u, static_cast<std::uint64_t>(k)) & 0x7FFFFFFFULL;
        EXPECT_TRUE(seeded.make_solver(k)->get_rng() == std::mt19937(static_cast<std::uint32_t>(mixed)))
            << "experiment " << k;
    }

    // Without a base, by default and after -1, every solver seeds its engine from std::random_device
    SolverProbeRunner untouched(K_, p_);
    SolverProbeRunner unseeded(K_, p_);
    unseeded.set_tie_seed_base(-1);
    for (SolverProbeRunner* runner : {&untouched, &unseeded}) {
        set_design(*runner);
        const auto first = runner->make_solver(0);
        const auto second = runner->make_solver(0);
        EXPECT_FALSE(first->get_rng() == second->get_rng());  // equal with probability 2^-32
    }

    // The selector hands its seed to the runner as the base, and -1 where it has none
    for (const std::int64_t seed : {std::int64_t{7}, std::int64_t{-1}}) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(seed);
        ctrl.K = K_;
        const RunnerStateProbe selector(Xm, ym, 0.2, ctrl);
        EXPECT_EQ(selector.runner_tie_seed_base(), seed) << "seed = " << seed;
    }
}

TEST_F(ExperimentRunnerTest, ThrowInLoopPropagatesParallel) {
    // Regression: an exception thrown inside the OpenMP experiment loop used
    // to escape the structured block and std::terminate() the process. It
    // must surface as the original exception at the call site.
    ThrowingRunner runner(K_, p_);
    runner.set_thread_options(/*max_outer_threads=*/2, /*max_inner_threads=*/1);
    set_design(runner);
    try {
        runner.run(1);
        FAIL() << "run() must propagate the injected exception.";
    } catch (const std::invalid_argument& e) {
        EXPECT_TRUE(std::strstr(e.what(), "injected solver failure") != nullptr)
            << "unexpected message: " << e.what();
    }
}

TEST_F(ExperimentRunnerTest, ThrowInLoopPropagatesSerial) {
    // The serial path still executes inside an (inactive) OpenMP region —
    // if(false) creates the region on a single thread, so an unguarded throw
    // terminates there too. Both paths must behave identically.
    ThrowingRunner runner(K_, p_);
    set_design(runner);
    EXPECT_THROW(runner.run(1), std::invalid_argument);
}

TEST_F(ExperimentRunnerTest, UsableErrorFreeExperimentsAfterThrow) {
    // After a propagated failure the error-free experiments remain warm: a
    // probe that stops throwing builds the solvers that are missing and no
    // other one, and the votes are those of a run without a failure.
    ThrowingRunner undisturbed(K_, p_);
    undisturbed.throw_at = -1;
    undisturbed.set_tie_seed_base(3);
    set_design(undisturbed);
    const auto expected = undisturbed.run(2);

    ThrowingRunner runner(K_, p_);
    runner.set_tie_seed_base(3);
    runner.set_thread_options(/*max_outer_threads=*/2, /*max_inner_threads=*/1);
    set_design(runner);
    EXPECT_THROW(runner.run(1), std::invalid_argument);
    EXPECT_EQ(runner.solvers_built[1], 0);
    runner.throw_at = -1;
    runner.run(1);
    const auto results = runner.run(2);
    EXPECT_EQ(runner.solvers_built, std::vector<int>(static_cast<std::size_t>(K_), 1));
    EXPECT_TRUE(results.phi_T_mat == expected.phi_T_mat);
}

TEST_F(ExperimentRunnerTest, VoteSharesAreTheCorrectlyRoundedMultiplesOfOneOverK) {
    // The runner counts the votes exactly and divides by K once: a variable
    // voted by m of K experiments has Phi == m / K bit for bit. Adding 1/K
    // m times sits one ulp off for many m (K = 40: 20 votes gave 0.5 + 1 ulp).
    for (const int K : {40, 50, 100}) {
        std::vector<int> votes(static_cast<std::size_t>(K) + 1);
        for (std::size_t m = 0; m < votes.size(); ++m) { votes[m] = static_cast<int>(m); }
        VotingRunner runner(K, votes);
        const er::ExperimentResults results = runner.run_votes();
        ASSERT_EQ(results.Phi.size(), K + 1);
        for (int m = 0; m <= K; ++m) {
            EXPECT_EQ(results.Phi(m), static_cast<double>(m) / static_cast<double>(K))
                << "K = " << K << ", m = " << m;
        }
        EXPECT_TRUE(results.phi_T_mat.col(0) == results.Phi);
    }
}

TEST_F(ExperimentRunnerTest, AShareOnAVotingLevelIsNotSelectedAtThatLevel) {
    // Variable i is voted by K/2 + i of K experiments, so its share is
    // exactly grid point i of the selector. The strict Phi > v excludes the
    // tie: at level i exactly the variables i + 1, i + 2, ... are counted.
    for (const int K : {40, 50, 100}) {
        ct::VectorXd grid;
        {
            ct::MatrixXcd X = X_;
            ct::VectorXcd y = y_;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
            auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
            ctrl.K = K;
            const VotingGridProbe probe(Xm, ym, 0.2, ctrl);
            grid = probe.voting_grid();
        }
        const Eigen::Index levels = grid.size();
        ASSERT_EQ(levels, K / 2);

        std::vector<int> votes(static_cast<std::size_t>(levels));
        for (Eigen::Index i = 0; i < levels; ++i) {
            votes[static_cast<std::size_t>(i)] = K / 2 + static_cast<int>(i);
        }
        VotingRunner runner(K, votes);
        const er::ExperimentResults results = runner.run_votes();

        for (Eigen::Index i = 0; i < levels; ++i) {
            EXPECT_EQ(results.Phi(i), grid(i)) << "K = " << K << ", level " << i;
            EXPECT_FALSE(results.Phi(i) > grid(i)) << "K = " << K << ", level " << i;
        }

        const ct::MatrixXd fdp_zero = ct::MatrixXd::Zero(1, levels);
        const ct::MatrixXd phi_row = results.Phi.transpose();
        const auto sel = fdp::selected_variables(levels, /*tFDR=*/0.1, /*T_stop=*/1, fdp_zero, phi_row, grid);
        for (Eigen::Index i = 0; i < levels; ++i) {
            EXPECT_EQ(sel.R_mat(0, i), static_cast<double>(levels - 1 - i))
                << "K = " << K << ", level " << i;
        }
    }
}

TEST_F(ExperimentRunnerTest, TLoopStopsByTheFdpRuleAtTheTopLevel) {
    // Every experiment: no original variable at T = 1, variable 0 with the
    // second dummy (T = 2). There Phi(0) = 1 > the top level 1 - 1/K and
    // Phi'(0) = 0, so FDP_hat at the top level is 1 and the T-loop stops at
    // T = 2, below its bound of 10. A grid with a closing point >= the share
    // K/K (as the running sum gave for K = 14, 24, 28) ran to the bound.
    const Eigen::Index n = 30;
    const Eigen::Index p = 10;
    const auto path = fx::path_of(static_cast<std::size_t>(p), {{}, {0}});

    for (const int K : {14, 24, 28}) {
        ct::MatrixXcd X = standardized_matrix(n, p, 77);
        ct::VectorXcd y = standardized_matrix(n, 1, 78).col(0);
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, p);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = K;
        ctrl.max_dummy_multiplier = 1;  // one L step: num_dummies = p
        fx::ScriptedPathSelector selector(Xm, ym, 0.2, ctrl);
        selector.replay({path});
        const tc::CTRexResult result = selector.select();

        const Eigen::Index top = result.voting_grid.size() - 1;
        const auto bound = static_cast<std::size_t>(std::min<Eigen::Index>(p, (n + 1) / 2));
        ASSERT_GT(bound, 2U);
        EXPECT_EQ(result.T_stop, 2U) << "K = " << K << ", T bound " << bound;
        EXPECT_EQ(result.FDP_hat_mat.rows(), 2) << "K = " << K;
        if (result.FDP_hat_mat.rows() < 2) { continue; }
        EXPECT_EQ(result.FDP_hat_mat(0, top), 0.0) << "K = " << K;
        EXPECT_EQ(result.FDP_hat_mat(1, top), 1.0) << "K = " << K;
        EXPECT_EQ(result.Phi_mat(1, 0), 1.0) << "K = " << K;
    }
}

/** @brief Ten of 20 variables are active at every T, so the estimated FDP stays at 0.025 and the T-loop runs to
 *  its bound: ceil(n / 2) = 10 steps under use_max_T_stop, and the 40 dummies without it. */
TEST_F(ExperimentRunnerTest, UseMaxTStopSetsTheBoundOfTheTLoop) {
    const Eigen::Index n = 20;
    const Eigen::Index p = 20;
    std::vector<std::size_t> ten(10);
    std::iota(ten.begin(), ten.end(), std::size_t{0});
    const auto path = fx::path_of(static_cast<std::size_t>(p), std::vector<std::vector<std::size_t>>(40, ten));
    for (const bool use_max_T_stop : {true, false}) {
        ct::MatrixXcd X = standardized_matrix(n, p, 77);
        ct::VectorXcd y = standardized_matrix(n, 1, 78).col(0);
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, p);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
        ctrl.max_dummy_multiplier = 2;
        ctrl.tloop_stagnation_stop = false;
        ctrl.use_max_T_stop = use_max_T_stop;
        fx::ScriptedPathSelector selector(Xm, ym, 0.2, ctrl);
        selector.replay({path});
        EXPECT_EQ(selector.select().T_stop, use_max_T_stop ? 10u : 40u) << "use_max_T_stop = " << use_max_T_stop;
    }
}

/** @brief The L-loop compares the target with the estimated FDP at the level opt_thresh. All of 20 experiments vote
 *  for variable 0 and 11 of them for variable 1. With 10 L dummies the estimate is 0.545 / L at 0.75, where
 *  variable 0 is alone, so three rounds meet 0.2. At 0.5 the second variable keeps it above 0.26. */
TEST_F(ExperimentRunnerTest, TheLLoopReadsTheLevelOfOptThresh) {
    const Eigen::Index n = 20;
    const Eigen::Index p = 10;
    std::vector<ctrex::ctsolvers::ad::SparseBetaPath> paths(20, fx::path_of(static_cast<std::size_t>(p), {{0}}));
    std::fill_n(paths.begin(), 11, fx::path_of(static_cast<std::size_t>(p), {{0, 1}}));
    for (const double opt_thresh : {0.75, 0.5}) {
        ct::MatrixXcd X = standardized_matrix(n, p, 77);
        ct::VectorXcd y = standardized_matrix(n, 1, 78).col(0);
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, p);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 10;
        ctrl.opt_thresh = opt_thresh;
        fx::ScriptedPathSelector selector(Xm, ym, 0.2, ctrl);
        selector.replay(paths);
        EXPECT_EQ(selector.select().dummy_multiplier_L, opt_thresh == 0.75 ? 3u : 10u) << "opt_thresh = " << opt_thresh;
    }
}

// ---------------------------------------------------------------------------
// A select() that ends with an error gives X back at once and retires the
// selector; X is compared within the rounding of normalize / denormalize.
// ---------------------------------------------------------------------------

TEST_F(ExperimentRunnerTest, SelectEndingWithAnErrorInTheExperimentsGivesXBack) {
    for (const bool parallel : {true, false}) {
        ct::MatrixXcd X = 2.5 * X_;
        X.array() += ct::Scalar(1.0, -0.5);
        const ct::MatrixXcd X0 = X;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = K_;
        ctrl.center = true;
        ctrl.parallel_rnd_experiments = parallel;
        ctrl.max_outer_threads = 2;

        FailingSelector selector(Xm, ym, 0.2, ctrl);
        ASSERT_FALSE(X.isApprox(X0, 1e-12)) << "normalized in place";
        selector.fail_in_the_first_run(1);
        EXPECT_TRUE(selector.can_select());
        EXPECT_THROW(selector.select(), std::invalid_argument);
        EXPECT_FALSE(selector.can_select()) << "a run that ended with an exception retires the selector";
        EXPECT_EQ(selector.get_T_stop(), 0u) << "no result is stored";

        // Given back while the selector is alive, and the claim is released
        EXPECT_TRUE(X.isApprox(X0, 1e-12)) << "parallel " << parallel;
        EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, ctrl)) << "parallel " << parallel;

        // Retired: a later select() is refused as a second call is
        EXPECT_THROW(selector.select(), std::logic_error) << "parallel " << parallel;
        EXPECT_TRUE(X.isApprox(X0, 1e-12));
    }
}

TEST_F(ExperimentRunnerTest, SelectEndingWithAnErrorInTheTLoopGivesXBack) {
    // tFDR = 1 keeps every T-loop step feasible, so the T-loop reaches T = 2.
    ct::MatrixXcd X = 2.5 * X_;
    X.array() += ct::Scalar(-0.5, 2.0);
    const ct::MatrixXcd X0 = X;
    ct::VectorXcd y = y_;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.K = K_;
    ctrl.center = true;

    FailingSelector selector(Xm, ym, 1.0, ctrl);
    ASSERT_FALSE(X.isApprox(X0, 1e-12));
    selector.fail_at_T = 2;
    EXPECT_THROW(selector.select(), std::runtime_error);
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 1.0, ctrl));
    EXPECT_THROW(selector.select(), std::logic_error);
}

TEST_F(ExperimentRunnerTest, ConstructorThatThrowsAfterTheNormalizationGivesXBack) {
    ct::MatrixXcd X = 2.5 * X_;
    X.array() += ct::Scalar(1.0, 1.0);
    const ct::MatrixXcd X0 = X;
    ct::VectorXcd y = y_;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.K = K_;
    ctrl.center = true;

    EXPECT_THROW(ThrowingDerivedSelector(Xm, ym, 0.2, ctrl), std::invalid_argument);
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, ctrl)) << "the claim was released";
}

/** @brief A dummy that is tied with another column joins in a step of length 0 and has the coefficient 0 at the
 *  stop. The experiment keeps its vote, because the runner counts the active columns of the solver. Orthonormal
 *  columns: x1 with |x^H y| = 3, then x2 and two dummies with 2, then x3 with 1. x2 joins in the tie before the
 *  first dummy and is counted, x3 is not active at the stop. */
TEST(ExperimentRunnerTies, ATiedDummyKeepsTheVoteOfItsExperiment) {
    using SolverType = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch::CTSolverType;
    const ct::MatrixXcd identity = ct::MatrixXcd::Identity(12, 12);
    const ct::MatrixXcd X = identity.leftCols(4);
    const ct::MatrixXcd D = identity.middleCols(4, 4);
    ct::VectorXcd y = ct::VectorXcd::Zero(12);
    y(0) = 3.0;
    y(1) = 2.0;
    y(2) = 1.0;
    y(4) = 2.0;
    y(5) = ct::Scalar(0.0, 2.0);
    y(9) = 0.5;

    for (const SolverType type : {SolverType::CTLARS, SolverType::CTENET}) {
        for (const std::size_t T_stop : {std::size_t{1}, std::size_t{2}}) {
            SCOPED_TRACE(::testing::Message() << "solver " << static_cast<int>(type) << ", T_stop " << T_stop);
            er::ExperimentRunner runner(/*K=*/1, /*p_original=*/4);
            runner.set_tie_seed_base(1);
            runner.set_solver(type);
            runner.set_design(Eigen::Map<const Eigen::MatrixXcd>(X.data(), 12, 4),
                              Eigen::Map<const Eigen::VectorXcd>(y.data(), 12), {D});
            const auto results = runner.run(T_stop);
            for (Eigen::Index t = 0; t < static_cast<Eigen::Index>(T_stop); ++t) {
                EXPECT_EQ(results.phi_T_mat(0, t), 1.0) << "x1 at t = " << t + 1;
                EXPECT_EQ(results.phi_T_mat(1, t), 1.0) << "x2 at t = " << t + 1;
                EXPECT_EQ(results.phi_T_mat(2, t), 0.0) << "x3 at t = " << t + 1;
                EXPECT_EQ(results.phi_T_mat(3, t), 0.0) << "x4 at t = " << t + 1;
            }
        }
    }
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_experiment_runner */
