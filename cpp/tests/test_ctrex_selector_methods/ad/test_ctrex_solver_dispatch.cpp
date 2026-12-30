#include <gtest/gtest.h>

#include <complex>
#include <random>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_solver_dispatch.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
namespace core = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace omp_ns = ctrex::ctsolvers::ad::linear_model::omp_based;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace datagen = ctrex::cutils::datageneration::datagen;
namespace ct = ctrex::cutils::types;
namespace rnd = ctrex::cutils::random;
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
                D_(i, j) = fx::draw_complex(gauss, rng) / std::sqrt(2.0);
            }
        }

        scaler::scale_X_in_place(X_);
        scaler::scale_X_in_place(D_);
        scaler::center_y_in_place(y_);
    }

    sd::SolverConfig make_config(sd::CTSolverParams hp = {},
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
                                /*normalize=*/false, /*intercept=*/false, /*precentered=*/false,
                                /*verbose=*/false,
                                ctrex::ctsolvers::ad::CTSolverScalingMode::L2,
                                std::move(hp), tie_seed};
    }
};

TEST_F(SolverDispatchTest, EachTypeConstructsTheRightDynamicType) {
    {
        auto s = sd::make_solver_by_type(sd::CTSolverType::CTLARS,
                                      make_config());
        EXPECT_NE(dynamic_cast<lars::CTSolverLARS*>(s.get()), nullptr);
        EXPECT_EQ(dynamic_cast<lars::CTSolverENET*>(s.get()), nullptr);
    }
    {
        sd::CTSolverParams hp; hp.lambda2 = 0.5;
        auto s = sd::make_solver_by_type(sd::CTSolverType::CTENET,
                                      make_config(hp));
        EXPECT_NE(dynamic_cast<lars::CTSolverENET*>(s.get()), nullptr);
    }
    {
        sd::CTSolverParams hp; hp.lambda2 = 0.5;
        auto s = sd::make_solver_by_type(sd::CTSolverType::CTENET_AUG,
                                      make_config(hp));
        EXPECT_NE(dynamic_cast<lars::CTSolverENETAug*>(s.get()), nullptr);
    }
    {
        sd::CTSolverParams hp;
        hp.lambda2 = 0.5;
        sd::SolverConfig config = make_config(hp);
        config.groups.resize(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            config.groups(j) = static_cast<int>(j / 5);
        }
        auto s1 = sd::make_solver_by_type(sd::CTSolverType::CTIENET, config);
        EXPECT_NE(dynamic_cast<lars::CTSolverIENET*>(s1.get()), nullptr);
        auto s2 = sd::make_solver_by_type(sd::CTSolverType::CTIENET_AUG, config);
        EXPECT_NE(dynamic_cast<lars::CTSolverIENETAug*>(s2.get()), nullptr);
    }
    {
        auto s = sd::make_solver_by_type(sd::CTSolverType::CTOMP,
                                      make_config());
        EXPECT_NE(dynamic_cast<omp_ns::CTSolverOMP*>(s.get()), nullptr);
    }
}

/** @brief Every field of the config reaches the options of the solver. No value is the default of its option. */
TEST_F(SolverDispatchTest, TheOptionsCarryEveryFieldOfTheConfig) {
    namespace ad = ctrex::ctsolvers::ad;
    sd::CTSolverParams hp;
    hp.lambda2 = 0.7;
    hp.tol = 1e-9;
    hp.exch_tie_alpha = 0.25;
    hp.exch_tie_floor = 0.8;
    sd::SolverConfig config = make_config(hp, /*tie_seed=*/99);
    config.n_threads = 3;
    const ad::CTSolverOptions options = sd::detail::options_of(config);
    EXPECT_EQ(options.lambda2, 0.7);
    EXPECT_EQ(options.tol, 1e-9);
    EXPECT_EQ(options.exch_tie_alpha, 0.25);
    EXPECT_EQ(options.exch_tie_floor, 0.8);
    EXPECT_EQ(options.tie_seed, 99);
    EXPECT_EQ(options.n_threads, 3);

    for (const auto mode : {ad::CTSolverScalingMode::L2, ad::CTSolverScalingMode::ZSCORE}) {
        config.scaling_mode = mode;
        EXPECT_EQ(sd::detail::options_of(config).scaling_mode, mode);
    }

    // One flag at a time, so that no flag stands for another one
    for (int on = 0; on < 4; ++on) {
        config.normalize = on == 0;
        config.intercept = on == 1;
        config.precentered = on == 2;
        config.verbose = on == 3;
        const ad::CTSolverOptions flags = sd::detail::options_of(config);
        EXPECT_EQ(flags.normalize, on == 0) << "flag " << on;
        EXPECT_EQ(flags.intercept, on == 1) << "flag " << on;
        EXPECT_EQ(flags.precentered, on == 2) << "flag " << on;
        EXPECT_EQ(flags.verbose, on == 3) << "flag " << on;
    }
}

TEST_F(SolverDispatchTest, IENWithoutGroupsThrows) {
    // An internal branch: a selector that cannot run these solvers refuses them at construction
    EXPECT_THROW(sd::make_solver_by_type(sd::CTSolverType::CTIENET,
                                      make_config()),
                 std::logic_error);
    EXPECT_THROW(sd::make_solver_by_type(sd::CTSolverType::CTIENET_AUG,
                                      make_config()),
                 std::logic_error);

    // The text names the dispatch as an internal part of a selector and the selector to use
    for (const auto& [type, name] : {std::pair{sd::CTSolverType::CTIENET, std::string("CTIENET")},
                                    std::pair{sd::CTSolverType::CTIENET_AUG, std::string("CTIENET_AUG")}}) {
        try {
            sd::make_solver_by_type(type, make_config());
            FAIL() << "expected std::logic_error";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(typeid(e), typeid(std::logic_error)) << "the class itself, not one that derives from it";
            EXPECT_EQ(std::string(e.what()),
                      "CT-Rex selector (solver dispatch): solver_type = " + name +
                      " needs a group assignment. Use CTRexGVSSelector with gvs_type = IEN.");
        }
    }
}

TEST_F(SolverDispatchTest, DispatchedSolverMatchesDirectConstruction) {
    auto dispatched = sd::make_solver_by_type(sd::CTSolverType::CTLARS,
                                           make_config());
    dispatched->execute_step(/*T_stop=*/3, /*early_stop=*/true);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    lars::CTSolverLARS direct(Xm, Dm, ym, {.normalize = false, .intercept = false});
    direct.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(dispatched->get_actives(), direct.get_actives());
    EXPECT_TRUE(dispatched->get_beta_path().dense().isApprox(
        direct.get_beta_path().dense(), 1e-12));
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

    core::CTRexResult run_selector(sd::CTSolverType type,
                                      sd::CTSolverParams hp = {}) {
        ct::MatrixXcd X = X_;  // selector normalizes in place
        ct::VectorXcd y = y_;
        auto ctrl = fx::quiet_control<core::CTRexControl>(1234);
        ctrl.K = 10;
        ctrl.solver_type = type;
        ctrl.solver_params = std::move(hp);
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        core::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        return selector.select();
    }

    void expect_support_recovered(const core::CTRexResult& res,
                                const char* label) {
        for (auto idx : support_) {
            EXPECT_EQ(res.selected_var(static_cast<Eigen::Index>(idx)), 1)
                << label << ": true support index " << idx << " missing";
        }
    }
};

TEST_F(SelectorSolverTypeTest, SelectsWithCTENET) {
    sd::CTSolverParams hp;
    hp.lambda2 = 0.1;
    auto res = run_selector(sd::CTSolverType::CTENET, hp);
    expect_support_recovered(res, "CTENET");
}

TEST_F(SelectorSolverTypeTest, SelectsWithCTOMP) {
    sd::CTSolverParams hp;
    hp.exch_tie_alpha = 0.25;
    auto res = run_selector(sd::CTSolverType::CTOMP, hp);
    expect_support_recovered(res, "CTOMP");
}

TEST_F(SelectorSolverTypeTest, TheDefaultSolverIsCTLARS) {
    EXPECT_EQ(core::CTRexControl{}.solver_type, sd::CTSolverType::CTLARS);
}

} /* End of namespace ctrex::test::selector_methods */
