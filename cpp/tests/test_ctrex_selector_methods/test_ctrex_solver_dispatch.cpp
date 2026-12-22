#include <gtest/gtest.h>

#include <complex>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_selector_methods/ctrex_utils/ctrex_solver_dispatch.hpp>
#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>
#include <ctrex_utils/datageneration/utils_datagen.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

#include "../support/complex_draws.hpp"

namespace sd = ctrex::ctrex_selector_methods::ctrex_utils::solver_dispatch;
namespace core = ctrex::ctrex_selector_methods::ctrex_core;
namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace omp_ns = ctrex::ctsolvers::linear_model::omp_based;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace datagen = ctrex::ctrex_utils::datageneration::datagen;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::selector_methods {

/**
 * @brief Fixture: standardized data for direct dispatch probes plus an
 * unstandardized copy for end-to-end selector runs.
 */
class SolverDispatchTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 20;
    static constexpr Eigen::Index num_dummies_ = 20;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    std::vector<std::size_t> support_;

    void SetUp() override {
        datagen::SyntheticCCGConfig config;
        config.beta_cardinality = 3;
        config.snr_linear = 10.0;
        auto data = datagen::generate_ccg_data(n_, p_, 42, config);
        X_ = data.X;
        y_ = data.y;
        support_ = data.support;

        D_.resize(n_, num_dummies_);
        std::mt19937_64 rng(4711u);
        rnd::Normal gauss;
        for (Eigen::Index i = 0; i < n_; ++i) {
            for (Eigen::Index j = 0; j < num_dummies_; ++j) {
                D_(i, j) = fx::drawComplex(gauss, rng) / std::sqrt(2.0);
            }
        }

        scaler::scaleXInPlace(X_);
        scaler::scaleXInPlace(D_);
        scaler::centerYInPlace(y_);
    }

    sd::SolverConfig makeConfig(sd::SolverHyperparameters hp = {},
                                long long tie_seed = -1) {
        // Maps are reseated per call via static thread-locals to keep the
        // reference members of SolverConfig valid for the test scope.
        static thread_local Eigen::Map<Eigen::MatrixXcd> Xm{nullptr, 0, 0};
        static thread_local Eigen::Map<Eigen::MatrixXcd> Dm{nullptr, 0, 0};
        static thread_local Eigen::Map<Eigen::VectorXcd> ym{nullptr, 0};
        new (&Xm) Eigen::Map<Eigen::MatrixXcd>(X_.data(), X_.rows(), X_.cols());
        new (&Dm) Eigen::Map<Eigen::MatrixXcd>(D_.data(), D_.rows(), D_.cols());
        new (&ym) Eigen::Map<Eigen::VectorXcd>(y_.data(), y_.size());
        return sd::SolverConfig{Xm, Dm, ym,
                                /*normalize=*/false, /*intercept=*/false,
                                /*verbose=*/false,
                                ctrex::ctsolvers::ScalingMode::L2,
                                std::move(hp), tie_seed};
    }
};

TEST_F(SolverDispatchTest, EachTypeConstructsTheRightDynamicType) {
    {
        auto s = sd::makeSolverByType(sd::SolverTypeForCTRex::CTLARS,
                                      makeConfig());
        EXPECT_NE(dynamic_cast<lars::CTLARS_Solver*>(s.get()), nullptr);
        EXPECT_EQ(dynamic_cast<lars::CTLASSO_Solver*>(s.get()), nullptr);
    }
    {
        auto s = sd::makeSolverByType(sd::SolverTypeForCTRex::CTLASSO,
                                      makeConfig());
        EXPECT_NE(dynamic_cast<lars::CTLASSO_Solver*>(s.get()), nullptr);
    }
    {
        sd::SolverHyperparameters hp; hp.lambda2 = 0.5;
        auto s = sd::makeSolverByType(sd::SolverTypeForCTRex::CTENET,
                                      makeConfig(hp));
        EXPECT_NE(dynamic_cast<lars::CTENET_Solver*>(s.get()), nullptr);
    }
    {
        sd::SolverHyperparameters hp; hp.lambda2 = 0.5;
        auto s = sd::makeSolverByType(sd::SolverTypeForCTRex::CTENET_AUG,
                                      makeConfig(hp));
        EXPECT_NE(dynamic_cast<lars::CTENETAug_Solver*>(s.get()), nullptr);
    }
    {
        sd::SolverHyperparameters hp;
        hp.lambda2 = 0.5;
        hp.groups.resize(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            hp.groups(j) = static_cast<int>(j / 5);
        }
        auto s1 = sd::makeSolverByType(sd::SolverTypeForCTRex::CTIENET,
                                       makeConfig(hp));
        EXPECT_NE(dynamic_cast<lars::CTIENET_Solver*>(s1.get()), nullptr);
        auto s2 = sd::makeSolverByType(sd::SolverTypeForCTRex::CTIENET_AUG,
                                       makeConfig(hp));
        EXPECT_NE(dynamic_cast<lars::CTIENETAug_Solver*>(s2.get()), nullptr);
    }
    {
        auto s = sd::makeSolverByType(sd::SolverTypeForCTRex::CTOMP,
                                      makeConfig());
        EXPECT_NE(dynamic_cast<omp_ns::CTOMP_Solver*>(s.get()), nullptr);
    }
}

TEST_F(SolverDispatchTest, IENWithoutGroupsThrows) {
    EXPECT_THROW(sd::makeSolverByType(sd::SolverTypeForCTRex::CTIENET,
                                      makeConfig()),
                 std::invalid_argument);
    EXPECT_THROW(sd::makeSolverByType(sd::SolverTypeForCTRex::CTIENET_AUG,
                                      makeConfig()),
                 std::invalid_argument);
}

TEST_F(SolverDispatchTest, DispatchedSolverMatchesDirectConstruction) {
    auto dispatched = sd::makeSolverByType(sd::SolverTypeForCTRex::CTLASSO,
                                           makeConfig());
    dispatched->executeStep(/*T_stop=*/3, /*early_stop=*/true);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    lars::CTLASSO_Solver direct(Xm, Dm, ym, false, false, false);
    direct.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(dispatched->getActives(), direct.getActives());
    EXPECT_TRUE(dispatched->getBetaPathSparse().dense().isApprox(
        direct.getBetaPathSparse().dense(), 1e-12));
}

/**
 * @brief End-to-end: the selector runs with each core-dispatchable solver
 * type and recovers the strong support.
 */
class SelectorSolverTypeTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 20;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;
    std::vector<std::size_t> support_;

    void SetUp() override {
        datagen::SyntheticCCGConfig config;
        config.beta_cardinality = 3;
        config.snr_linear = 10.0;
        auto data = datagen::generate_ccg_data(n_, p_, 42, config);
        X_ = data.X;
        y_ = data.y;
        support_ = data.support;
    }

    core::SelectionResult runSelector(sd::SolverTypeForCTRex type,
                                      sd::SolverHyperparameters hp = {}) {
        ct::MatrixXcd X = X_;  // selector normalizes in place
        ct::VectorXcd y = y_;
        core::CTRexControlParameter ctrl;
        ctrl.K = 10;
        ctrl.solver_type = type;
        ctrl.solver_params = std::move(hp);
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        core::CTRexSelector selector(Xm, ym, /*tFDR=*/0.2, ctrl,
                                     /*seed=*/1234, /*verbose=*/false);
        return selector.select();
    }

    void expectSupportRecovered(const core::SelectionResult& res,
                                const char* label) {
        for (auto idx : support_) {
            EXPECT_EQ(res.selected_var(static_cast<Eigen::Index>(idx)), 1)
                << label << ": true support index " << idx << " missing";
        }
    }
};

TEST_F(SelectorSolverTypeTest, SelectsWithCTLASSO) {
    auto res = runSelector(sd::SolverTypeForCTRex::CTLASSO);
    expectSupportRecovered(res, "CTLASSO");
}

TEST_F(SelectorSolverTypeTest, SelectsWithCTENET) {
    sd::SolverHyperparameters hp;
    hp.lambda2 = 0.1;
    auto res = runSelector(sd::SolverTypeForCTRex::CTENET, hp);
    expectSupportRecovered(res, "CTENET");
}

TEST_F(SelectorSolverTypeTest, SelectsWithCTOMP) {
    sd::SolverHyperparameters hp;
    hp.exch_tie_alpha = 0.25;
    auto res = runSelector(sd::SolverTypeForCTRex::CTOMP, hp);
    expectSupportRecovered(res, "CTOMP");
}

TEST_F(SelectorSolverTypeTest, DefaultTypeMatchesLegacyCTLARS) {
    // Default control (CTLARS) must select identically to an explicit
    // CTLARS request — and both go through the dispatch layer now.
    auto res_default = runSelector(sd::SolverTypeForCTRex::CTLARS);

    core::CTRexControlParameter ctrl;  // untouched default
    ctrl.K = 10;
    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
    core::CTRexSelector selector(Xm, ym, 0.2, ctrl, 1234, false);
    auto res_legacy = selector.select();

    EXPECT_TRUE((res_default.selected_var.array() ==
                 res_legacy.selected_var.array()).all());
}

} /* End of namespace ctrex::test::selector_methods */
