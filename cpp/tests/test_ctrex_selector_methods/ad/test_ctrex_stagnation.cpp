#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <random>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace core = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
namespace ct = ctrex::cutils::types;
namespace rnd = ctrex::cutils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::selector_methods {

/**
 * @brief Stagnation-stop fixture: a pure-noise response (no true signal)
 * is the greedy noise trap — CT-OMP keeps admitting variables, so without
 * the guard the T-loop runs to max_T.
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
    bool resolved_stagnation(core::CTRexControl ctrl) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        core::CTRexSelector sel(Xm, ym, ctrl);
        return sel.get_tloop_stagnation_stop();
    }

    /** @brief Full select() run for a control struct. */
    core::CTRexResult run_select(core::CTRexControl ctrl) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        core::CTRexSelector sel(Xm, ym, ctrl);
        return sel.select();
    }
};

TEST_F(StagnationTest, AutoResolvesBySolverFamily) {
    {
        auto ctrl = fx::quiet_control<core::CTRexControl>(0.2, 1234);  // AUTO + default CTLARS
        EXPECT_FALSE(resolved_stagnation(ctrl))
            << "AUTO must resolve OFF for the LARS family";
    }
    {
        auto ctrl = fx::quiet_control<core::CTRexControl>(0.2, 1234);
        ctrl.solver_type = sd::CTSolverType::CTOMP;
        EXPECT_TRUE(resolved_stagnation(ctrl))
            << "AUTO must resolve ON for greedy solvers";
    }
    {
        auto ctrl = fx::quiet_control<core::CTRexControl>(0.2, 1234);
        ctrl.solver_type = sd::CTSolverType::CTOMP;
        ctrl.tloop_stagnation_stop = false;  // explicit override
        EXPECT_FALSE(resolved_stagnation(ctrl));
    }
    {
        auto ctrl = fx::quiet_control<core::CTRexControl>(0.2, 1234);
        ctrl.tloop_stagnation_stop = true;  // explicit ON for CTLARS
        EXPECT_TRUE(resolved_stagnation(ctrl));
    }
}

TEST_F(StagnationTest, GreedyNoiseTrapTerminatesEarly) {
    // With the guard: the pure-noise CTOMP run breaks well before max_T.
    auto ctrl = fx::quiet_control<core::CTRexControl>(0.2, 1234);
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.solver_type = sd::CTSolverType::CTOMP;
    ctrl.tloop_max_stagnant_steps = 3;

    auto res = run_select(ctrl);

    const std::size_t max_T = static_cast<std::size_t>(
        std::min<Eigen::Index>(static_cast<Eigen::Index>(res.num_dummies),
                               static_cast<Eigen::Index>(std::ceil(
                                   static_cast<double>(n_) / 2.0))));
    EXPECT_LT(res.T_stop, max_T)
        << "stagnation guard must terminate the noise trap before max_T";

    // Row alignment survives the early break
    EXPECT_EQ(static_cast<std::size_t>(res.Phi_mat.rows()), res.T_stop);
    EXPECT_EQ(static_cast<std::size_t>(res.FDP_hat_mat.rows()), res.T_stop);
}

TEST_F(StagnationTest, WithoutGuardRunsLonger) {
    // Same fixture with the guard explicitly disabled: the T-loop runs at
    // least as long (typically to max_T — the trap in action).
    auto ctrl = fx::quiet_control<core::CTRexControl>(0.2, 1234);
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.solver_type = sd::CTSolverType::CTOMP;
    ctrl.tloop_max_stagnant_steps = 3;

    auto guarded = run_select(ctrl);

    ctrl.tloop_stagnation_stop = false;
    auto unguarded = run_select(ctrl);

    EXPECT_GE(unguarded.T_stop, guarded.T_stop);
}

} /* End of namespace ctrex::test::selector_methods */
