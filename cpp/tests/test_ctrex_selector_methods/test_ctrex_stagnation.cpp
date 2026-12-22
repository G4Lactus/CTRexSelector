#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <random>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

#include "../support/complex_draws.hpp"

namespace core = ctrex::ctrex_selector_methods::ctrex_core;
namespace sd = ctrex::ctrex_selector_methods::ctrex_utils::solver_dispatch;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;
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
                X_(i, j) = fx::drawComplex(gauss, rng) / std::sqrt(2.0);
            }
            y_(i) = fx::drawComplex(gauss, rng) / std::sqrt(2.0);
        }
    }

    /** @brief Resolved stagnation flag for a control struct (selector
     *  constructed and destroyed inside; X copy scoped alongside). */
    bool resolvedStagnation(core::CTRexControlParameter ctrl) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        core::CTRexSelector sel(Xm, ym, /*tFDR=*/0.2, ctrl,
                                /*seed=*/1234, /*verbose=*/false);
        return sel.getStagnationCheck();
    }

    /** @brief Full select() run for a control struct. */
    core::SelectionResult runSelect(core::CTRexControlParameter ctrl) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        core::CTRexSelector sel(Xm, ym, /*tFDR=*/0.2, ctrl,
                                /*seed=*/1234, /*verbose=*/false);
        return sel.select();
    }
};

TEST_F(StagnationTest, AutoResolvesBySolverFamily) {
    {
        core::CTRexControlParameter ctrl;  // AUTO + default CTLARS
        EXPECT_FALSE(resolvedStagnation(ctrl))
            << "AUTO must resolve OFF for the LARS family";
    }
    {
        core::CTRexControlParameter ctrl;
        ctrl.solver_type = sd::SolverTypeForCTRex::CTOMP;
        EXPECT_TRUE(resolvedStagnation(ctrl))
            << "AUTO must resolve ON for greedy solvers";
    }
    {
        core::CTRexControlParameter ctrl;
        ctrl.solver_type = sd::SolverTypeForCTRex::CTOMP;
        ctrl.tloop_stagnation_stop = false;  // explicit override
        EXPECT_FALSE(resolvedStagnation(ctrl));
    }
    {
        core::CTRexControlParameter ctrl;
        ctrl.tloop_stagnation_stop = true;  // explicit ON for CTLARS
        EXPECT_TRUE(resolvedStagnation(ctrl));
    }
}

TEST_F(StagnationTest, GreedyNoiseTrapTerminatesEarly) {
    // With the guard: the pure-noise CTOMP run breaks well before max_T.
    core::CTRexControlParameter ctrl;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.solver_type = sd::SolverTypeForCTRex::CTOMP;
    ctrl.tloop_max_stagnant_steps = 3;

    auto res = runSelect(ctrl);

    const std::size_t max_T = static_cast<std::size_t>(
        std::min<Eigen::Index>(res.num_dummies,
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
    core::CTRexControlParameter ctrl;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.solver_type = sd::SolverTypeForCTRex::CTOMP;
    ctrl.tloop_max_stagnant_steps = 3;

    auto guarded = runSelect(ctrl);

    ctrl.tloop_stagnation_stop = false;
    auto unguarded = runSelect(ctrl);

    EXPECT_GE(unguarded.T_stop, guarded.T_stop);
}

} /* End of namespace ctrex::test::selector_methods */
