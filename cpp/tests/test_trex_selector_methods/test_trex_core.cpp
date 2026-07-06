#include <gtest/gtest.h>

#include <vector>

#include <utils/datageneration/utils_datagen.hpp>
#include <utils/eval_metrics/utils_eval_rates.hpp>
#include <trex_selector_methods/trex_core/trex.hpp>

namespace tc = ctrex::trex_selector_methods::trex_core;
namespace datagen = ctrex::utils::datageneration::datagen;
namespace rates = ctrex::utils::eval::rates;
namespace ct = ctrex::utils::types;

namespace ctrex::test::trex_selector_methods {

class CTRexCoreTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 150;
    static constexpr Eigen::Index p_ = 100;

    datagen::SyntheticCCGData data_;

    void SetUp() override {
        datagen::SyntheticCCGConfig config;
        config.beta_cardinality = 5;
        config.snr_linear = 5.0;
        data_ = datagen::generate_ccg_data(n_, p_, 1234, config);
    }

    tc::SelectionResult runSelector(tc::LLoopStrategy strategy,
                                    double tFDR = 0.2,
                                    long seed = 7) {
        tc::CTRexControlParameter ctrl;
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 5;
        ctrl.lloop_strategy = strategy;

        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, tFDR, ctrl, seed,
                                   /*verbose=*/false);
        return selector.select();
    }

    std::vector<std::size_t> selectedIndices(const tc::SelectionResult& result) const {
        std::vector<std::size_t> selected;
        for (Eigen::Index j = 0; j < result.selected_var.size(); ++j) {
            if (result.selected_var(j) == 1) {
                selected.push_back(static_cast<std::size_t>(j));
            }
        }
        return selected;
    }
};

TEST_F(CTRexCoreTest, RecoversSupportWithFdrControlStandard) {
    const auto result = runSelector(tc::LLoopStrategy::STANDARD);
    const auto selected = selectedIndices(result);

    // At SNR 5 the true support should be essentially fully recovered
    const double tpp = rates::compute_tpp(selected, data_.support);
    const double fdp = rates::compute_fdp(selected, data_.support);
    EXPECT_GE(tpp, 0.8) << "true positive proportion too low";
    EXPECT_LE(fdp, 0.4) << "false discovery proportion implausibly high";

    // Structural sanity of the result object
    EXPECT_EQ(result.selected_var.size(), p_);
    EXPECT_GE(result.T_stop, 1u);
    EXPECT_EQ(result.num_dummies % p_, 0);
    EXPECT_EQ(result.dummy_factor_L,
              static_cast<int>(result.num_dummies / p_));
    EXPECT_EQ(result.Phi_mat.rows(),
              static_cast<Eigen::Index>(result.T_stop));
    EXPECT_EQ(result.FDP_hat_mat.rows(),
              static_cast<Eigen::Index>(result.T_stop));
    EXPECT_EQ(result.FDP_hat_mat.cols(), result.voting_grid.size());

    // Voting grid: starts at 0.5, step 1/K
    EXPECT_DOUBLE_EQ(result.voting_grid(0), 0.5);
    EXPECT_NEAR(result.voting_grid(1) - result.voting_grid(0), 1.0 / 20.0,
                1e-12);
    // Threshold is a grid value
    bool on_grid = false;
    for (Eigen::Index i = 0; i < result.voting_grid.size(); ++i) {
        if (result.voting_grid(i) == result.v_thresh) { on_grid = true; }
    }
    EXPECT_TRUE(on_grid);

    // Occurrences are valid probabilities
    EXPECT_GE(result.Phi_mat.minCoeff(), 0.0);
    EXPECT_LE(result.Phi_mat.maxCoeff(), 1.0 + 1e-12);
    EXPECT_GE(result.FDP_hat_mat.minCoeff(), 0.0);
    EXPECT_LE(result.FDP_hat_mat.maxCoeff(), 1.0 + 1e-12);
}

TEST_F(CTRexCoreTest, AllStrategiesRecoverTheSupport) {
    for (auto strategy : {tc::LLoopStrategy::SKIPL, tc::LLoopStrategy::STANDARD,
                          tc::LLoopStrategy::HCONCAT}) {
        const auto result = runSelector(strategy);
        const auto selected = selectedIndices(result);
        EXPECT_GE(rates::compute_tpp(selected, data_.support), 0.8)
            << "strategy " << static_cast<int>(strategy);
    }
}

TEST_F(CTRexCoreTest, SkipLUsesMaximumDummies) {
    const auto result = runSelector(tc::LLoopStrategy::SKIPL);
    EXPECT_EQ(result.dummy_factor_L, 5);
    EXPECT_EQ(result.num_dummies, 5 * p_);
}

TEST_F(CTRexCoreTest, ReproducibleWithSeed) {
    const auto a = runSelector(tc::LLoopStrategy::STANDARD, 0.2, 99);
    const auto b = runSelector(tc::LLoopStrategy::STANDARD, 0.2, 99);
    EXPECT_TRUE((a.selected_var.array() == b.selected_var.array()).all());
    EXPECT_EQ(a.T_stop, b.T_stop);
    EXPECT_EQ(a.num_dummies, b.num_dummies);
    EXPECT_TRUE(a.Phi_mat.isApprox(b.Phi_mat));
}

TEST_F(CTRexCoreTest, PureNoiseSelectsLittle) {
    // Null model: response independent of X
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = 0;
    config.set_snr = false;
    config.noise_power = 1.0;
    auto null_data = datagen::generate_ccg_data(n_, p_, 777, config);

    tc::CTRexControlParameter ctrl;
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 5;

    Eigen::Map<Eigen::MatrixXcd> Xm(null_data.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(null_data.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, /*tFDR=*/0.1, ctrl, 5,
                               /*verbose=*/false);
    const auto result = selector.select();

    // Under the null, the selector should return (almost) nothing
    EXPECT_LE(result.selected_var.sum(), 2);
}

TEST_F(CTRexCoreTest, InvalidArgumentsThrow) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

    EXPECT_THROW(tc::CTRexSelector(Xm, ym, /*tFDR=*/0.0),
                 std::invalid_argument);
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, /*tFDR=*/1.5),
                 std::invalid_argument);

    tc::CTRexControlParameter bad_ctrl;
    bad_ctrl.K = 1;
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, 0.1, bad_ctrl),
                 std::invalid_argument);
}

} /* End of namespace ctrex::test::trex_selector_methods */
