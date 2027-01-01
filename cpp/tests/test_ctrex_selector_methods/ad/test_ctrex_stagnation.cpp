#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"
#include "../../support/scripted_path.hpp"

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace disp = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_stagnation {

/**
 * @brief Fixture of the resolution of tloop_stagnation_stop: a small design of noise.
 *
 * NOTE: the selector stores a pointer to the passed Map, so every
 * construction keeps its Map (and the underlying matrix) alive in the
 * same scope as the selector.
 */
class StagnationTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 60;
    static constexpr Eigen::Index p_ = 12;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;

    void SetUp() override {
        std::mt19937_64 rng(20260815u);
        rnd::Normal gauss;
        X_.resize(n_, p_);
        y_.resize(n_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            for (Eigen::Index j = 0; j < p_; ++j) {
                X_(i, j) = fx::draw_complex(gauss, rng) / std::sqrt(2.0);
            }
            y_(i) = fx::draw_complex(gauss, rng) / std::sqrt(2.0);
        }
    }

    /** @brief Resolved stagnation flag for a control struct (selector
     *  constructed and destroyed inside; X copy scoped alongside). */
    bool resolved_stagnation(tc::CTRexControl ctrl) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());
        tc::CTRexSelector sel(Xm, ym, 0.2, ctrl);
        return sel.get_tloop_stagnation_stop();
    }
};

TEST_F(StagnationTest, AutoResolvesBySolverFamily) {
    {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(1234);  // AUTO + default CTLARS
        EXPECT_FALSE(resolved_stagnation(ctrl))
            << "AUTO must resolve OFF for the LARS family";
    }
    {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(1234);
        ctrl.solver_type = disp::CTSolverType::CTOMP;
        EXPECT_TRUE(resolved_stagnation(ctrl))
            << "AUTO must resolve ON for greedy solvers";
    }
    {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(1234);
        ctrl.solver_type = disp::CTSolverType::CTOMP;
        ctrl.tloop_stagnation_stop = false;  // explicit override
        EXPECT_FALSE(resolved_stagnation(ctrl));
    }
    {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(1234);
        ctrl.tloop_stagnation_stop = true;  // explicit ON for CTLARS
        EXPECT_TRUE(resolved_stagnation(ctrl));
    }
}

/** @brief The stop ends the T-loop after tloop_max_stagnant_steps steps in a row without a larger count, and never
 *  while the count grows. Every experiment replays one path, so the count at T is the number of its active
 *  variables, and the estimated FDP stays below 0.1. Without the stop the loop runs to its bound of 10. */
TEST(StagnationCount, TheLoopEndsWhereTheCountStaysAndGoesOnWhileItGrows) {
    constexpr Eigen::Index n = 20;
    constexpr Eigen::Index p = 20;
    constexpr std::size_t bound = 10;

    struct Case {
        const char* name;
        std::vector<std::size_t> first_counts;  // the counts at T = 1, 2, ..., the last one stays
        std::size_t stop_after_1, stop_after_2, stop_after_3;  // T_stop for that many stagnant steps
    };
    const Case cases[] = {
        {"the count stays from T = 1 on", {3}, 2, 3, 4},
        {"it grows up to T = 3", {3, 4, 5}, 4, 5, 6},
        {"it pauses at T = 2, grows at T = 3 and stays", {3, 3, 4}, 2, 5, 6},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        std::vector<std::vector<std::size_t>> active(bound);
        for (std::size_t t = 0; t < bound; ++t) {
            active[t].resize(c.first_counts[std::min(t, c.first_counts.size() - 1)]);
            std::iota(active[t].begin(), active[t].end(), std::size_t{0});
        }
        const auto run = [&](std::optional<std::size_t> stagnant_steps) {
            std::mt19937_64 rng(20260815u);
            rnd::Normal gauss;
            ct::MatrixXcd X(n, p);
            ct::VectorXcd y(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                for (Eigen::Index j = 0; j < p; ++j) { X(i, j) = fx::draw_complex(gauss, rng); }
                y(i) = fx::draw_complex(gauss, rng);
            }
            Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
            Eigen::Map<ct::VectorXcd> ym(y.data(), n);
            auto ctrl = fx::quiet_control<tc::CTRexControl>(1234);
            ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
            ctrl.max_dummy_multiplier = 5;
            ctrl.tloop_stagnation_stop = stagnant_steps.has_value();
            if (stagnant_steps) { ctrl.tloop_max_stagnant_steps = *stagnant_steps; }
            fx::ScriptedPathSelector selector(Xm, ym, 0.2, ctrl);
            selector.replay({fx::path_of(static_cast<std::size_t>(p), active)});
            return selector.select();
        };
        EXPECT_EQ(run(std::nullopt).T_stop, bound);
        EXPECT_EQ(run(1).T_stop, c.stop_after_1);
        EXPECT_EQ(run(2).T_stop, c.stop_after_2);
        const tc::CTRexResult last = run(3);
        EXPECT_EQ(last.T_stop, c.stop_after_3);

        // Row alignment survives the early break
        EXPECT_EQ(static_cast<std::size_t>(last.Phi_mat.rows()), last.T_stop);
        EXPECT_EQ(static_cast<std::size_t>(last.FDP_hat_mat.rows()), last.T_stop);
    }
}

/** @brief The greedy noise trap: once the 12 true variables are in, CT-OMP admits noise and the estimated FDP
 *  stays below the target, so without the stop the T-loop goes on to its bound of 30 in most data sets. The
 *  stop, which AUTO turns on for CT-OMP, ends it after a few steps. */
TEST(StagnationTrap, TheStopEndsTheGreedyNoiseTrap) {
    const ctrex::utils::logging::ScopedWarningsOff quiet(true);  // the selector warns when the stop is off
    constexpr Eigen::Index n = 60;
    constexpr Eigen::Index p = 40;
    constexpr Eigen::Index active = 12;
    std::size_t with_stop = 0;
    std::size_t without_stop = 0;
    for (std::uint64_t data_set = 1; data_set <= 5; ++data_set) {
        std::mt19937_64 rng(500 + data_set);
        rnd::Normal gauss;
        ct::MatrixXcd X(n, p);
        ct::VectorXcd y(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = 0; j < p; ++j) { X(i, j) = fx::draw_complex(gauss, rng) / std::sqrt(2.0); }
        }
        for (Eigen::Index i = 0; i < n; ++i) { y(i) = fx::draw_complex(gauss, rng) / std::sqrt(2.0); }
        for (Eigen::Index a = 0; a < active; ++a) { y += X.col(a * (p / active)); }

        for (const bool stop : {true, false}) {
            ct::MatrixXcd X_copy = X;
            Eigen::Map<ct::MatrixXcd> Xm(X_copy.data(), n, p);
            Eigen::Map<ct::VectorXcd> ym(y.data(), n);
            auto ctrl = fx::quiet_control<tc::CTRexControl>(static_cast<std::int64_t>(data_set));
            ctrl.max_dummy_multiplier = 5;
            ctrl.solver_type = disp::CTSolverType::CTOMP;
            ctrl.tloop_max_stagnant_steps = 1;
            if (!stop) { ctrl.tloop_stagnation_stop = false; }
            tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
            (stop ? with_stop : without_stop) += selector.select().T_stop;
        }
    }
    EXPECT_GT(without_stop, 3 * with_stop);
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_stagnation */
