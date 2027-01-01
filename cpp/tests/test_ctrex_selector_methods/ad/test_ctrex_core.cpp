#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cmetrics/metrics.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>

#include "../../support/quiet_control.hpp"

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace fdp = ctrex::ctrex_selector_methods::ad::utils::fdp;
namespace datagen = ctrex::utils::datageneration::datagen;
namespace metrics = ctrex::metrics;
namespace ct = ctrex::utils::types;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_core {

class CTRexCoreTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 150;
    static constexpr Eigen::Index p_ = 100;

    datagen::SyntheticData data_;

    void SetUp() override {
        datagen::SyntheticDataConfig config;
        config.n_actives = 5;
        config.snr = 5.0;
        data_ = datagen::generate_data(n_, p_, 1234, config);
    }

    tc::CTRexResult run_selector(tc::LLoopStrategy strategy,
                                    double tFDR = 0.2,
                                    std::int64_t seed = 7) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(seed);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 5;
        ctrl.lloop_strategy = strategy;

        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, tFDR, ctrl);
        return selector.select();
    }

    std::vector<std::size_t> selected_indices(const tc::CTRexResult& result) const {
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
    const auto result = run_selector(tc::LLoopStrategy::STANDARD);
    const auto selected = selected_indices(result);

    // At SNR 5 the true support should be essentially fully recovered
    const double tpp = metrics::tpp(selected, data_.support);
    const double fdp = metrics::fdp(selected, data_.support);
    EXPECT_GE(tpp, 0.8) << "true positive proportion too low";
    EXPECT_LE(fdp, 0.4) << "false discovery proportion implausibly high";

    // Structural sanity of the result object
    EXPECT_EQ(result.selected_var.size(), p_);
    EXPECT_GE(result.T_stop, 1u);
    EXPECT_EQ(result.num_dummies % static_cast<std::size_t>(p_), 0u);
    EXPECT_EQ(result.dummy_multiplier_L, result.num_dummies / static_cast<std::size_t>(p_));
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
        const auto result = run_selector(strategy);
        const auto selected = selected_indices(result);
        EXPECT_GE(metrics::tpp(selected, data_.support), 0.8)
            << "strategy " << static_cast<int>(strategy);
    }
}

TEST_F(CTRexCoreTest, SkipLUsesMaximumDummies) {
    const auto result = run_selector(tc::LLoopStrategy::SKIPL);
    EXPECT_EQ(result.dummy_multiplier_L, 5u);
    EXPECT_EQ(result.num_dummies, 5u * static_cast<std::size_t>(p_));
}

TEST_F(CTRexCoreTest, ReproducibleWithSeed) {
    const auto a = run_selector(tc::LLoopStrategy::STANDARD, 0.2, 99);
    const auto b = run_selector(tc::LLoopStrategy::STANDARD, 0.2, 99);
    EXPECT_TRUE((a.selected_var.array() == b.selected_var.array()).all());
    EXPECT_EQ(a.T_stop, b.T_stop);
    EXPECT_EQ(a.num_dummies, b.num_dummies);
    EXPECT_TRUE(a.Phi_mat.isApprox(b.Phi_mat));
}

TEST_F(CTRexCoreTest, SeedsBeyond32BitsDoNotAlias) {
    // All 64 bits of the seed count: the occurrence statistics of two seeds
    // that differ by 2^32 must differ (the selection itself may coincide on
    // easy data). The seed is a std::int64_t, because long holds 32 bits on
    // Windows.
    const auto a = run_selector(tc::LLoopStrategy::SKIPL, 0.2, 99);
    const auto b = run_selector(tc::LLoopStrategy::SKIPL, 0.2,
                               std::int64_t{99} + (std::int64_t{1} << 32));
    const bool identical_runs = (a.Phi_mat.rows() == b.Phi_mat.rows()) &&
                                a.Phi_mat.isApprox(b.Phi_mat);
    EXPECT_FALSE(identical_runs);
}

TEST_F(CTRexCoreTest, PureNoiseSelectsLittle) {
    // Null model: response independent of X
    datagen::SyntheticDataConfig config;
    config.n_actives = 0;
    config.noise_power = 1.0;
    auto null_data = datagen::generate_data(n_, p_, 777, config);

    auto ctrl = fx::quiet_control<tc::CTRexControl>(5);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 5;

    Eigen::Map<Eigen::MatrixXcd> Xm(null_data.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(null_data.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, 0.1, ctrl);
    const auto result = selector.select();

    // Under the null, the selector should return (almost) nothing
    EXPECT_LE(result.selected_var.sum(), 2);
}

// ---------------------------------------------------------------------------
// In-place Map semantics: normalize at construction, restore on select() end
// or destruction, buffer-claim registry, single-select contract.
// ---------------------------------------------------------------------------

TEST_F(CTRexCoreTest, XRestoredAfterSelect) {
    const ct::MatrixXcd X_before = data_.X;
    run_selector(tc::LLoopStrategy::SKIPL);
    EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
        << "select() must restore the caller's X buffer.";
}

TEST_F(CTRexCoreTest, XNormalizedDuringLifetimeRestoredOnDestruction) {
    const ct::MatrixXcd X_before = data_.X;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, fx::quiet_control(7));

        // While the selector lives (select() not yet run), X holds the
        // normalized data: unit-L2 columns, NOT centered (centering is a
        // model statement and off by default), visibly different from
        // before.
        for (Eigen::Index j = 0; j < p_; ++j) {
            EXPECT_NEAR(data_.X.col(j).norm(), 1.0, 1e-10);
            const double scale = X_before.col(j).norm();
            EXPECT_LT(std::abs(data_.X.col(j).mean() -
                               X_before.col(j).mean() / scale), 1e-10)
                << "default preprocessing must NOT center column " << j;
        }
        EXPECT_FALSE(data_.X.isApprox(X_before, 1e-12));
    }
    // Destructor restored the buffer without select() having run.
    EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
        << "the destructor must restore X if select() never ran.";
}

TEST_F(CTRexCoreTest, CenterOptInCentersColumnsAndRestoresExactly) {
    // ctrl.center = true is the complex-intercept statement: columns (and
    // the internal y copy) are mean-centered before scaling, and the
    // restore round-trip stays exact.
    const ct::MatrixXcd X_before = data_.X;
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.center = true;
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        for (Eigen::Index j = 0; j < p_; ++j) {
            EXPECT_LT(std::abs(data_.X.col(j).mean()), 1e-10)
                << "ctrl.center = true must center column " << j;
        }
        selector.select();
    }
    EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
        << "select() must restore the centered X buffer exactly.";
}

TEST_F(CTRexCoreTest, ScalingModeNoneLeavesBufferUntouched) {
    // NONE + no centering: the working matrix IS the caller's matrix; the
    // identity round-trip must hold bit-for-bit.
    const ct::MatrixXcd X_before = data_.X;
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        EXPECT_TRUE(data_.X.isApprox(X_before, 0.0))
            << "ScalingMode::NONE must leave the buffer untouched.";
        selector.select();
    }
    EXPECT_TRUE(data_.X.isApprox(X_before, 0.0));
}

TEST_F(CTRexCoreTest, NoneModeOnUnitL2DesignMatchesL2Exactly) {
    // ScalingMode::NONE contract: the dummy blocks follow the unit-L2
    // standard, so running NONE on a pre-unit-L2-normalized design must be
    // bit-identical to running the default L2 mode on the raw design (same
    // seed => same dummy draws => same paths).
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;

    tc::CTRexResult res_l2;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        res_l2 = selector.select();
    }

    ct::MatrixXcd X_unit = data_.X;
    for (Eigen::Index j = 0; j < p_; ++j) {
        X_unit.col(j) /= X_unit.col(j).norm();
    }
    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
    tc::CTRexResult res_none;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_unit.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        res_none = selector.select();
    }

    EXPECT_TRUE((res_l2.selected_var.array() ==
                 res_none.selected_var.array()).all());
    EXPECT_EQ(res_l2.T_stop, res_none.T_stop);
    EXPECT_EQ(res_l2.num_dummies, res_none.num_dummies);
    EXPECT_TRUE(res_l2.Phi_mat.isApprox(res_none.Phi_mat, 0.0))
        << "NONE on a unit-L2 design must reproduce L2 bit-for-bit.";
}

namespace {
// Probe exposing prepare_dummies_for_L_step and the runner's dummy blocks: pins the
// white-dummy standardization convention.
class DummyConventionProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    using tc::CTRexSelector::prepare_dummies_for_L_step;
    const std::vector<ct::MatrixXcd>& dummy_blocks() const {
        return experiment_runner_->get_dummy_blocks();
    }
};
}  // namespace

namespace {
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace rnd = ctrex::utils::random;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lg = ctrex::utils::logging;

/** @brief Draws a proper complex Gaussian value with unit variance. */
ct::Scalar draw_proper(rnd::Normal& normal, std::mt19937_64& gen) {
    const double re = normal(gen);
    const double im = normal(gen);
    return ct::Scalar(re, im) / std::sqrt(2.0);
}

/** @brief Returns X with the mean of each column removed up to the fraction keep of it. */
ct::MatrixXcd with_column_means_removed(ct::MatrixXcd X, double keep) {
    for (Eigen::Index j = 0; j < X.cols(); ++j) { X.col(j).array() -= (1.0 - keep) * X.col(j).mean(); }
    return X;
}
}  // namespace

/** @brief The relative mean of a column is n mean / norm. Its modulus is 1 in root mean square for a random
 *  column, 0 up to rounding for a centered one, sqrt(n) for a constant one, 0 for a zero column, and the
 *  same on every scale. */
TEST(CTRexNormalizerTest, TheRelativeMeanMeasuresTheMeanAgainstARandomColumn) {
    constexpr Eigen::Index n = 64, p = 400;
    std::mt19937_64 gen(11);
    rnd::Normal normal;
    ct::MatrixXcd X(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) { X(i, j) = draw_proper(normal, gen); }
    }
    const ct::VectorXcd means = tc::dn::relative_column_means(X);
    ASSERT_EQ(means.size(), p);
    EXPECT_NEAR(std::sqrt(means.squaredNorm() / static_cast<double>(p)), 1.0, 0.1);
    for (Eigen::Index j = 0; j < p; ++j) {
        const ct::Scalar expected = static_cast<double>(n) * X.col(j).mean() / X.col(j).norm();
        EXPECT_LT(std::abs(means(j) - expected), 1e-12) << "column " << j;
    }

    ct::MatrixXcd scaled = X;
    scaled.col(0) *= 1e100;
    scaled.col(1) *= 1e-100;
    const ct::VectorXcd scaled_means = tc::dn::relative_column_means(scaled);
    EXPECT_LT(std::abs(scaled_means(0) - means(0)), 1e-12);
    EXPECT_LT(std::abs(scaled_means(1) - means(1)), 1e-12);

    const ct::MatrixXcd centered = with_column_means_removed(X, 0.0);
    EXPECT_LT(tc::dn::relative_column_means(centered).cwiseAbs().maxCoeff(), 1e-12);

    ct::MatrixXcd special = ct::MatrixXcd::Zero(n, 2);
    special.col(0).setConstant(ct::Scalar(0.3, -2.0));
    const ct::VectorXcd special_means = tc::dn::relative_column_means(special);
    EXPECT_NEAR(std::abs(special_means(0)), std::sqrt(static_cast<double>(n)), 1e-12);
    EXPECT_EQ(special_means(1), ct::Scalar(0.0, 0.0));
}

/** @brief A column keeps the given share of its mean and nothing else changes: the share 0 centers it, the
 *  share 1 leaves every bit. */
TEST(CTRexNormalizerTest, ShrinkingLeavesTheShareOfTheMean) {
    constexpr Eigen::Index n = 30, p = 6;
    std::mt19937_64 gen(12);
    rnd::Normal normal;
    ct::MatrixXcd M(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) { M(i, j) = draw_proper(normal, gen) + ct::Scalar(0.5, -1.0); }
    }
    for (const double share : {0.0, 0.3, 1.0}) {
        ct::MatrixXcd shrunk = M;
        tc::dn::shrink_column_means(shrunk, share);
        for (Eigen::Index j = 0; j < p; ++j) {
            const ct::Scalar mean = M.col(j).mean();
            EXPECT_LT(std::abs(shrunk.col(j).mean() - share * mean), 1e-14) << "share " << share;
            const ct::VectorXcd moved = shrunk.col(j).array() + (1.0 - share) * mean;
            EXPECT_LT((moved - M.col(j)).cwiseAbs().maxCoeff(), 1e-14) << "share " << share;
        }
        if (share == 1.0) { EXPECT_TRUE((shrunk.array() == M.array()).all()); }
    }
}

/** @brief The white dummies follow the working columns of X: scaled as X in every case, with the share
 *  min(1, largest relative column mean of X) of the mean of their draw. The share is 1 for random columns,
 *  0 for centered ones, by the selector or by the caller, and lies in between for small means. Every L-loop
 *  strategy, scaling mode and dummy distribution follows, and so do the columns that HCONCAT appends. A
 *  matched dummy reads the centered columns of X, so an offset changes its share and not its draw. */
TEST_F(CTRexCoreTest, WhiteDummiesKeepTheShareOfTheirMeanThatTheColumnsHave) {
    struct Design {
        const char* name;
        ct::MatrixXcd X;
        double low, high;  // range of the share that this design is meant to have
    };
    ct::MatrixXcd four_decimals = with_column_means_removed(data_.X, 0.0);
    for (Eigen::Index j = 0; j < p_; ++j) {
        four_decimals.col(j) *= std::sqrt(static_cast<double>(n_ - 1)) / four_decimals.col(j).norm();
        for (Eigen::Index i = 0; i < n_; ++i) {
            const ct::Scalar value = four_decimals(i, j);
            four_decimals(i, j) = {std::round(value.real() * 1e4) / 1e4, std::round(value.imag() * 1e4) / 1e4};
        }
    }
    ct::MatrixXcd last_with_a_mean = with_column_means_removed(data_.X, 0.0);
    const double last_rms = last_with_a_mean.col(p_ - 1).norm() / std::sqrt(static_cast<double>(n_));
    last_with_a_mean.col(p_ - 1).array() += 0.05 * last_rms;
    const std::vector<Design> designs = {
        {"centered by the caller", with_column_means_removed(data_.X, 0.0), 0.0, 1e-12},
        {"centered by the caller, four decimals", four_decimals, 1e-6, 1e-3},
        {"a tenth of each mean left", with_column_means_removed(data_.X, 0.1), 0.05, 0.5},
        {"the last column alone has a small mean", last_with_a_mean, 0.05, 0.9},
    };
    using DummyType = dummygen::DummyDistribution::Type;
    const lg::ScopedWarningsOff quiet(true);  // the warnings have their own test

    // The blocks of a probe on a copy of X, after two L iterations
    const auto blocks_of = [&](ct::MatrixXcd X, bool center, tc::dn::ScalingMode mode, tc::LLoopStrategy strategy,
                               DummyType distribution) {
        ct::VectorXcd y = data_.y;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = 2;
        ctrl.center = center;
        ctrl.scaling_mode = mode;
        ctrl.lloop_strategy = strategy;
        ctrl.dummy_distribution = dummygen::DummyDistribution(distribution);
        DummyConventionProbe probe(Xm, ym, 0.2, ctrl);
        probe.prepare_dummies_for_L_step(/*num_dummies=*/p_, /*L_iter=*/1);
        probe.prepare_dummies_for_L_step(2 * p_, 2);
        return probe.dummy_blocks();
    };

    // X with an offset of three root mean squares on the first column, which gives the share 1
    const auto with_an_offset = [&](ct::MatrixXcd X) {
        X.col(0).array() += 3.0 * X.col(0).norm() / std::sqrt(static_cast<double>(n_));
        return X;
    };

    for (const auto mode : {tc::dn::ScalingMode::L2, tc::dn::ScalingMode::ZSCORE, tc::dn::ScalingMode::NONE}) {
        const double norm = mode == tc::dn::ScalingMode::ZSCORE ? std::sqrt(static_cast<double>(n_ - 1)) : 1.0;
        for (const auto strategy :
             {tc::LLoopStrategy::STANDARD, tc::LLoopStrategy::SKIPL, tc::LLoopStrategy::HCONCAT}) {
            for (const auto distribution : {DummyType::COMPLEX_GAUSSIAN, DummyType::MATCHED}) {
                const std::string setting = ", mode " + std::to_string(static_cast<int>(mode)) + ", strategy " +
                    std::to_string(static_cast<int>(strategy)) + ", distribution " +
                    std::to_string(static_cast<int>(distribution));

                // Random columns: the draw keeps its mean, the relative mean is 1 in root mean square.
                // Under HCONCAT the last p columns are the appended ones.
                const auto drawn = blocks_of(data_.X, false, mode, strategy, distribution);
                for (const auto& block : drawn) {
                    ASSERT_EQ(block.cols(), 2 * p_) << setting;
                    for (const Eigen::Index first : {Eigen::Index{0}, p_}) {
                        const ct::VectorXcd means = tc::dn::relative_column_means(block.middleCols(first, p_));
                        EXPECT_NEAR(std::sqrt(means.squaredNorm() / static_cast<double>(p_)), 1.0, 0.25)
                            << setting << ", from column " << first;
                    }
                }

                // The draws of the same X at the share 1, with the share s: the part 1 - s of the mean removed,
                // then scaled again
                const auto expect_the_share = [&](const std::vector<ct::MatrixXcd>& blocks, const ct::MatrixXcd& X,
                                                  double s, const std::string& where) {
                    const auto in_full = blocks_of(with_an_offset(X), false, mode, strategy, distribution);
                    ASSERT_EQ(blocks.size(), in_full.size()) << where;
                    for (std::size_t k = 0; k < blocks.size(); ++k) {
                        ct::MatrixXcd expected = with_column_means_removed(in_full[k], s);
                        for (Eigen::Index j = 0; j < expected.cols(); ++j) {
                            expected.col(j) *= norm / expected.col(j).norm();
                        }
                        ASSERT_EQ(blocks[k].cols(), expected.cols()) << where;
                        EXPECT_LT((blocks[k] - expected).cwiseAbs().maxCoeff(), 1e-12 * norm) << where;
                    }
                };
                for (const Design& design : designs) {
                    double s = 0.0;
                    for (Eigen::Index j = 0; j < p_; ++j) {
                        s = std::max(s, std::abs(design.X.col(j).sum()) / design.X.col(j).norm());
                    }
                    ASSERT_GE(s, design.low) << design.name;
                    ASSERT_LE(s, design.high) << design.name;
                    expect_the_share(blocks_of(design.X, false, mode, strategy, distribution), design.X, s,
                                     design.name + setting);
                }
                expect_the_share(blocks_of(data_.X, /*center=*/true, mode, strategy, distribution), data_.X, 0.0,
                                 "center = true" + setting);
            }
        }
    }
}

/** @brief The reason for the rule, at the solver: X and y are not centered and y carries a constant offset
 *  of one noise standard deviation. A centered dummy cannot correlate with the offset, so the null
 *  variables enter far ahead of the dummies. Dummies that are not centered enter on equal terms, where the
 *  number of null variables before the first dummy has the mean p / (L + 1). */
TEST(CTRexDummyCentering, ACenteredDummyLosesAgainstUncenteredNullVariables) {
    constexpr Eigen::Index n = 100, p = 40, L = 40;
    constexpr int data_sets = 300;
    const auto mean_nulls_before_the_first_dummy = [&](const bool centered_dummies) {
        double sum = 0.0;
        for (int k = 0; k < data_sets; ++k) {
            std::mt19937_64 gen(static_cast<std::uint64_t>(2000 + k));
            rnd::Normal normal;
            ct::MatrixXcd X(n, p), D(n, L);
            ct::VectorXcd y(n);
            for (Eigen::Index j = 0; j < p; ++j) {
                for (Eigen::Index i = 0; i < n; ++i) { X(i, j) = draw_proper(normal, gen); }
                X.col(j) /= X.col(j).norm();
            }
            for (Eigen::Index i = 0; i < n; ++i) { y(i) = draw_proper(normal, gen) + 1.0; }
            for (Eigen::Index j = 0; j < L; ++j) {
                for (Eigen::Index i = 0; i < n; ++i) { D(i, j) = draw_proper(normal, gen); }
                if (centered_dummies) { D.col(j).array() -= D.col(j).mean(); }
                D.col(j) /= D.col(j).norm();
            }
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, p), Dm(D.data(), n, L);
            Eigen::Map<Eigen::VectorXcd> ym(y.data(), n);
            lars::CTSolverLARS solver(Xm, Dm, ym, {.normalize = false, .intercept = false});
            solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
            for (const std::size_t j : solver.get_actives()) {
                if (j < static_cast<std::size_t>(p)) { sum += 1.0; }
            }
        }
        return sum / data_sets;
    };
    const double expected = static_cast<double>(p) / static_cast<double>(L + 1);
    EXPECT_NEAR(mean_nulls_before_the_first_dummy(/*centered_dummies=*/false), expected, 0.25);
    EXPECT_GT(mean_nulls_before_the_first_dummy(/*centered_dummies=*/true), 3.0);
}

namespace {
/** @brief The columns of X in the offset tests: random, random and centered by the caller, or the steering
 *  vectors of a linear array at 20 to 70 degrees, whose means are small and not zero. */
enum class OffsetDesign { RANDOM, CENTERED_BY_THE_CALLER, STEERING };

/** @brief Mean FDP and TPP of the plain selector over data sets with five true variables among 40 columns
 *  and a constant offset in y, given in noise standard deviations. */
struct OffsetRates {
    double fdp = 0.0;
    double tpp = 0.0;
};
OffsetRates rates_with_an_offset(bool center, OffsetDesign design, double offset, double tFDR) {
    constexpr Eigen::Index n = 100, p = 40;
    constexpr double pi = 3.14159265358979323846;
    constexpr std::array<Eigen::Index, 5> active = {2, 10, 18, 26, 34};
    constexpr int data_sets = 40;
    constexpr double sigma = 0.25;
    OffsetRates mean;
    for (int k = 0; k < data_sets; ++k) {
        std::mt19937_64 gen(static_cast<std::uint64_t>(3000 + k));
        rnd::Normal normal;
        ct::MatrixXcd X(n, p);
        ct::VectorXcd y = ct::VectorXcd::Zero(n);
        for (Eigen::Index j = 0; j < p; ++j) {
            const double angle = (20.0 + 50.0 * static_cast<double>(j) / static_cast<double>(p - 1)) * pi / 180.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                X(i, j) = design == OffsetDesign::STEERING
                    ? std::polar(1.0, pi * static_cast<double>(i) * std::sin(angle)) : draw_proper(normal, gen);
            }
            if (design == OffsetDesign::CENTERED_BY_THE_CALLER) { X.col(j).array() -= X.col(j).mean(); }
            X.col(j) /= X.col(j).norm();
        }
        for (const Eigen::Index j : active) { y += X.col(j); }
        for (Eigen::Index i = 0; i < n; ++i) { y(i) += sigma * draw_proper(normal, gen) + offset * sigma; }

        auto ctrl = fx::quiet_control(k + 1);
        ctrl.K = 10;
        ctrl.center = center;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, p);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n);
        tc::CTRexSelector selector(Xm, ym, tFDR, ctrl);
        const tc::CTRexResult result = selector.select();
        double selected = 0.0, hits = 0.0;
        for (Eigen::Index j = 0; j < p; ++j) {
            if (result.selected_var(j) == 1) {
                selected += 1.0;
                if (std::find(active.begin(), active.end(), j) != active.end()) { hits += 1.0; }
            }
        }
        mean.fdp += (selected > 0.0 ? (selected - hits) / selected : 0.0) / data_sets;
        mean.tpp += hits / static_cast<double>(active.size()) / data_sets;
    }
    return mean;
}
}  // namespace

/** @brief A constant offset in y of one noise standard deviation leaves the selection calibrated, with and
 *  without centering: the mean FDP stays below the target and most true variables are found. Without
 *  centering the offset stays in the data and costs some power. Dummies that are centered on such
 *  columns lie far above the target. */
TEST(CTRexDummyCentering, AnOffsetInYLeavesTheSelectionCalibrated) {
    constexpr double tFDR = 0.2;
    for (const bool center : {false, true}) {
        const OffsetRates rates = rates_with_an_offset(center, OffsetDesign::RANDOM, /*offset=*/1.0, tFDR);
        EXPECT_LT(rates.fdp, tFDR) << "center = " << center;
        EXPECT_GT(rates.tpp, center ? 0.8 : 0.5) << "center = " << center;
    }
}

/** @brief Columns without a mean cannot correlate with an offset in y, and columns with small means hardly
 *  can. With dummies that keep the same share an offset of three noise standard deviations costs no power,
 *  on columns that the caller centered and on a steering dictionary. Dummies as drawn would enter first. */
TEST(CTRexDummyCentering, AnOffsetInYCostsNoPowerWhenTheColumnsHaveNoOrSmallMeans) {
    constexpr double tFDR = 0.2;
    for (const auto design : {OffsetDesign::CENTERED_BY_THE_CALLER, OffsetDesign::STEERING}) {
        const OffsetRates rates = rates_with_an_offset(/*center=*/false, design, /*offset=*/3.0, tFDR);
        EXPECT_LT(rates.fdp, tFDR) << "design " << static_cast<int>(design);
        EXPECT_GT(rates.tpp, 0.8) << "design " << static_cast<int>(design);
    }
}

TEST_F(CTRexCoreTest, ZScoreScalingUnitSd) {
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
    for (Eigen::Index j = 0; j < p_; ++j) {
        const double sd = std::sqrt(data_.X.col(j).squaredNorm() /
                                    static_cast<double>(n_ - 1));
        EXPECT_NEAR(sd, 1.0, 1e-10)
            << "ScalingMode::ZSCORE must produce unit-SD columns";
    }
}

TEST_F(CTRexCoreTest, XRestoredAfterSelectZScore) {
    // The restore round-trip must also be exact under ZSCORE, where the
    // stored divisor is the sample SD rather than the column norm.
    const ct::MatrixXcd X_before = data_.X;
    auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;
    ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
            << "select() must restore the ZSCORE-normalized X buffer.";
    }

    // Destructor path (select() never run)
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
        EXPECT_FALSE(data_.X.isApprox(X_before, 1e-12));
    }
    EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
        << "the destructor must restore the ZSCORE-normalized X buffer.";
}

TEST_F(CTRexCoreTest, L2AndZScoreSelectIdentically) {
    // Uniform column rescaling (unit L2 vs unit SD differ by the constant
    // factor sqrt(n-1)) leaves the LARS path order — and hence the selection
    // — invariant for the plain CTRex.
    auto ctrl_l2 = fx::quiet_control<tc::CTRexControl>(7);
    ctrl_l2.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl_l2.max_dummy_multiplier = 3;
    tc::CTRexControl ctrl_z = ctrl_l2;
    ctrl_z.scaling_mode = tc::dn::ScalingMode::ZSCORE;

    // Each run on its own copy of the data: the restore of X is exact only up
    // to rounding, so a later run must not see the buffer of an earlier one.
    auto run = [&](const tc::CTRexControl& ctrl) {
        ct::MatrixXcd X = data_.X;
        ct::VectorXcd y = data_.y;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tc::CTRexSelector s(Xm, ym, 0.2, ctrl);
        return s.select();
    };
    const tc::CTRexResult res_l2 = run(ctrl_l2);
    const tc::CTRexResult res_z = run(ctrl_z);

    EXPECT_GT(res_l2.T_stop, 1u);
    EXPECT_GT(res_l2.selected_var.sum(), 0);
    EXPECT_TRUE(
        (res_l2.selected_var.array() == res_z.selected_var.array()).all());
    EXPECT_EQ(res_l2.T_stop, res_z.T_stop);
}

/** @brief lambda2 is stated for columns of norm 1, so the elastic nets select alike under L2 and under ZSCORE with the
 *  same value: the selector converts it. CT-LARS and CT-OMP read no lambda2. */
TEST_F(CTRexCoreTest, TheSameLambda2SelectsAlikeUnderL2AndZScore) {
    using Solver = tc::disp::CTSolverType;
    const auto run = [&](Solver solver, tc::dn::ScalingMode mode, double lambda2) {
        ct::MatrixXcd X = data_.X;
        ct::VectorXcd y = data_.y;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.solver_type = solver;
        ctrl.solver_params.lambda2 = lambda2;
        ctrl.scaling_mode = mode;
        return tc::CTRexSelector(Xm, ym, 0.2, ctrl).select();
    };
    constexpr double lambda2 = 1.0;
    for (const Solver solver : {Solver::CTLARS, Solver::CTOMP, Solver::CTENET, Solver::CTENET_AUG}) {
        SCOPED_TRACE(tc::disp::solver_type_name(solver));
        const tc::CTRexResult l2 = run(solver, tc::dn::ScalingMode::L2, lambda2);
        const tc::CTRexResult zscore = run(solver, tc::dn::ScalingMode::ZSCORE, lambda2);
        EXPECT_GT(l2.selected_indices.size(), 0u);
        EXPECT_EQ(l2.selected_indices, zscore.selected_indices);
        EXPECT_EQ(l2.T_stop, zscore.T_stop);
        EXPECT_EQ(l2.Phi_prime, zscore.Phi_prime);
    }
}

TEST_F(CTRexCoreTest, SecondSelectorOnSameBufferThrows) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

    tc::CTRexSelector first(Xm, ym, 0.2, fx::quiet_control(7));
    // A second live selector on the SAME buffer would corrupt both.
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, 0.2, fx::quiet_control(8)),
                 std::logic_error);

    // After the first restores (select() end), the buffer is free again.
    first.select();
    EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, fx::quiet_control(8)));
}

// ---------------------------------------------------------------------------
// Voting grid: the grid of the T-Rex paper, one division per point.
// ---------------------------------------------------------------------------

namespace {
/** Probe exposing the selector's voting grid and the L-loop's reference level. */
class VotingGridProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    ct::VectorXd voting_grid() const { return create_voting_grid(); }
    Eigen::Index opt_point() const { return optimization_point_index(create_voting_grid()); }
};
}  // namespace

TEST_F(CTRexCoreTest, VotingGridIsOneDivisionPerPointAndEndsBelowOne) {
    // Point i is (K + 2i) / (2K) as ONE division, for i = 0, 1, ... while
    // below 1: floor((K - 1) / 2) + 1 points, ending at 1 - 1/K (even K) or
    // 1 - 1/(2K) (odd K). A running sum of 1/K drifts off this lattice (K = 40,
    // 50, 100) or adds a point just below 1 (K = 14, 24).
    for (const int K : {2, 3, 10, 14, 20, 24, 40, 50, 100}) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = K;
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        const VotingGridProbe probe(Xm, ym, 0.2, ctrl);
        const ct::VectorXd grid = probe.voting_grid();

        const auto length = static_cast<Eigen::Index>((K - 1) / 2 + 1);
        EXPECT_EQ(grid.size(), length) << "K = " << K;
        if (grid.size() != length) { continue; }
        for (Eigen::Index i = 0; i < grid.size(); ++i) {
            const double expected = static_cast<double>(K + 2 * static_cast<int>(i)) /
                                    static_cast<double>(2 * K);
            EXPECT_EQ(grid(i), expected) << "K = " << K << ", point " << i;
        }
        const double last = (K % 2 == 0) ? 1.0 - 1.0 / K : 1.0 - 1.0 / (2.0 * K);
        EXPECT_DOUBLE_EQ(grid(grid.size() - 1), last) << "K = " << K;
        EXPECT_LT(grid(grid.size() - 1), 1.0) << "K = " << K;
    }
}

TEST_F(CTRexCoreTest, LLoopReferenceLevelIsTheLastGridPointAtOrBelowTheThreshold) {
    // The L-loop reads FDP_hat at the last grid point <= opt_thresh. For K
    // divisible by 4 that is 0.75 itself, bitwise (a running-sum grid held
    // 0.7500000000000002 at K = 20, 40, 48, 100, and the L-loop read 0.70).
    auto reference_level = [&](int K, double thresh) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = K;
        ctrl.opt_thresh = thresh;
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        const VotingGridProbe probe(Xm, ym, 0.2, ctrl);
        return std::make_pair(probe.voting_grid(), probe.opt_point());
    };

    for (const int K : {20, 40, 48, 100}) {
        const auto [grid, index] = reference_level(K, 0.75);
        EXPECT_EQ(grid(index), 0.75) << "K = " << K;
    }
    {
        const auto [grid, index] = reference_level(10, 0.75);
        EXPECT_EQ(grid(index), 0.7) << "K = 10: no 0.75 on the grid, the point below";
    }
    {
        const auto [grid, index] = reference_level(20, 0.3);
        EXPECT_EQ(index, 0) << "a threshold below the grid reads its first point";
        EXPECT_EQ(grid(index), 0.5);
    }
    {
        const auto [grid, index] = reference_level(20, 1.0);
        EXPECT_EQ(index, grid.size() - 1) << "the threshold 1 reads the last point";
    }
    // A threshold above 1 is no level of a voting grid and is refused at construction
    EXPECT_THROW(reference_level(20, 2.0), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// FDP estimate: Phi' keeps negative values, is capped at 1; FDP_hat in [0, 1].
// ---------------------------------------------------------------------------

TEST(CTRexFdpTest, PhiPrimeKeepsNegativeValues) {
    // p x T occurrences: variables 0-2 in every experiment from T = 1,
    // variable 3 joins at T = 2 in 60 % of the experiments, variables 4-9 in
    // 10 %. The variables above Phi = 0.5 gain less mass at T = 2 than the
    // expected null inflow, so the scale of T = 2 and Phi'(3) are negative.
    ct::MatrixXd phi_T = ct::MatrixXd::Zero(10, 2);
    phi_T.topRows(3).setOnes();
    phi_T(3, 1) = 0.6;
    phi_T.block(4, 1, 6, 1).setConstant(0.1);
    const ct::VectorXd Phi = phi_T.col(1);

    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(/*p=*/10, /*T_stop=*/2, /*num_dummies=*/10, phi_T, Phi);

    // scale_t = 1 - ((p - sum Phi_t) / (num_dummies - (t - 1))) / delta_t
    const double scale1 = 1.0 - ((10.0 - 3.0) / 10.0) / 3.0;
    const double scale2 = 1.0 - ((10.0 - 4.2) / 9.0) / 0.6;
    EXPECT_NEAR(phi_prime(0), scale1, 1e-12);
    EXPECT_NEAR(phi_prime(3), 0.6 * scale2, 1e-12);
    EXPECT_LT(phi_prime(3), 0.0);

    // At v = 0.5 variables 0-3 are selected, and variable 3 counts 1 - Phi' > 1
    ct::VectorXd grid(1);
    grid << 0.5;
    const double expected = (3.0 * (1.0 - scale1) + (1.0 - 0.6 * scale2)) / 4.0;
    EXPECT_NEAR(fdp::compute_FDP_hat(grid, Phi, phi_prime)(0), expected, 1e-12);
}

TEST(CTRexFdpTest, ALostVoteIsNoEvidenceForTheVariable) {
    // Variable 0 drops from 1.0 to 0.6 at T = 2, as a variable does whose paths
    // end, while variable 1 rises to 0.55: the mass above Phi = 0.5 grows by
    // only 0.15 against a larger expected null inflow, so the scale of T = 2 is
    // negative. The product of the two negatives would lift Phi'(0) above 1.
    ct::MatrixXd phi_T = ct::MatrixXd::Zero(4, 2);
    phi_T(0, 0) = 1.0;
    phi_T(0, 1) = 0.6;
    phi_T(1, 1) = 0.55;
    phi_T(2, 0) = 1.0;
    phi_T(2, 1) = 1.0;
    const ct::VectorXd Phi = phi_T.col(1);

    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(/*p=*/4, /*T_stop=*/2, /*num_dummies=*/4, phi_T, Phi);

    const double scale1 = 1.0 - ((4.0 - 2.0) / 4.0) / 2.0;
    const double scale2 = 1.0 - ((4.0 - 2.15) / 3.0) / 0.15;
    ASSERT_LT(scale2, 0.0);
    const double uncapped0 = 1.0 * scale1 + (0.6 - 1.0) * scale2;
    ASSERT_GT(uncapped0, 1.0);
    EXPECT_NEAR(phi_prime(0), scale1, 1e-12) << "the lost votes count as zero";
    EXPECT_NEAR(phi_prime(1), 0.55 * scale2, 1e-12) << "Phi' below 0 stays";
    EXPECT_NEAR(phi_prime(2), scale1, 1e-12);

    // At v = 0.575 variables 0 and 2 are selected, and both count 1 - scale1
    ct::VectorXd grid(1);
    grid << 0.575;
    EXPECT_NEAR(fdp::compute_FDP_hat(grid, Phi, phi_prime)(0), 1.0 - scale1, 1e-12);
}

TEST(CTRexFdpTest, PhiPrimeIsCappedAtOneAndTheEstimateStaysNonNegative) {
    // The share of variable 0 falls from 1.0 to 0.6 at T = 2, where the scale is
    // negative, and rises to 1.0 again at T = 3, where it is positive. The votes
    // that come back count a second time and lift Phi'(0) above 1 before the cap.
    ct::MatrixXd phi_T(4, 3);
    phi_T << 1.0, 0.60, 1.00,
             0.0, 0.42, 0.55,
             1.0, 1.00, 1.00,
             0.0, 0.00, 0.00;
    const ct::VectorXd Phi = phi_T.col(2);

    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(/*p=*/4, /*T_stop=*/3, /*num_dummies=*/40, phi_T, Phi);

    const double scale1 = 1.0 - ((4.0 - 2.0) / 40.0) / 2.0;
    const double scale2 = 1.0 - ((4.0 - 2.02) / 39.0) / 0.02;
    const double scale3 = 1.0 - ((4.0 - 2.55) / 38.0) / 0.53;
    ASSERT_LT(scale2, 0.0);
    ASSERT_GT(1.0 * scale1 + 0.4 * scale3, 1.0);
    EXPECT_EQ(phi_prime(0), 1.0) << "Phi' above 1 is capped at 1";
    EXPECT_NEAR(phi_prime(1), 0.42 * scale2 + 0.13 * scale3, 1e-10);
    EXPECT_NEAR(phi_prime(2), scale1, 1e-12);

    // At v = 0.8 variables 0 and 2 are selected, and variable 0 counts 0
    ct::VectorXd grid(1);
    grid << 0.8;
    EXPECT_NEAR(fdp::compute_FDP_hat(grid, Phi, phi_prime)(0), (1.0 - scale1) / 2.0, 1e-12);
}

// Shares of a table of vote counts as the experiment runner writes them: count / K, one division each
ct::MatrixXd shares_of(const Eigen::MatrixXi& votes, int K) {
    return votes.cast<double>() / static_cast<double>(K);
}

TEST(CTRexFdpTest, AVoteThatMovesBetweenTwoVariablesIsNoIncrement) {
    // K = 20. From T = 1 to T = 2 variable 0 gains a vote and variable 2 loses one, so the mass above
    // Phi = 0.5 keeps its 36 votes. Its two floating-point sums differ by two units of machine epsilon.
    Eigen::MatrixXi votes(6, 2);
    votes << 10, 11,
             13, 13,
             13, 12,
              2,  2,
              1,  3,
              0,  1;
    const ct::MatrixXd phi_T = shares_of(votes, 20);
    const ct::VectorXd Phi = phi_T.col(1);

    double before = 0.0;
    double after = 0.0;
    for (Eigen::Index j = 0; j < 3; ++j) {
        before += phi_T(j, 0);
        after += phi_T(j, 1);
    }
    ASSERT_GT(after - before, ct::epsilon) << "the table has no residue above machine epsilon";

    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(/*p=*/6, /*T_stop=*/2, /*num_dummies=*/6, phi_T, Phi);

    // The step T = 2 has the scale zero, so Phi' is the share at T = 1 times the scale of T = 1
    const double scale1 = 1.0 - ((6.0 - 39.0 / 20.0) / 6.0) / (36.0 / 20.0);
    for (Eigen::Index j = 0; j < 6; ++j) {
        EXPECT_NEAR(phi_prime(j), phi_T(j, 0) * scale1, 1e-12) << "variable " << j;
    }
}

TEST(CTRexFdpTest, AVoteThatMovesIsNoIncrementOfDeflatedShares) {
    // The shares of T-Rex+DA: every row divided by its penalty, here 1.75 for the three variables above 0.5.
    // Variable 0 gains a vote and variable 1 loses one, and the two sums differ by a rounding residue.
    Eigen::MatrixXi votes(5, 2);
    votes << 17, 18,
             19, 18,
             18, 18,
              2,  4,
              1,  1;
    ct::MatrixXd phi_T = shares_of(votes, 20);
    phi_T.topRows(3) /= 1.75;
    phi_T.bottomRows(2) /= 2.0;
    const ct::VectorXd Phi = phi_T.col(1);
    ASSERT_GT(Phi(0), 0.5);

    double before = 0.0;
    double after = 0.0;
    for (Eigen::Index j = 0; j < 3; ++j) {
        before += phi_T(j, 0);
        after += phi_T(j, 1);
    }
    ASSERT_GT(after - before, ct::epsilon) << "the table has no residue above machine epsilon";

    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(/*p=*/5, /*T_stop=*/2, /*num_dummies=*/8, phi_T, Phi);

    const double scale1 = 1.0 - ((5.0 - phi_T.col(0).sum()) / 8.0) / before;
    for (Eigen::Index j = 0; j < 5; ++j) {
        EXPECT_NEAR(phi_prime(j), phi_T(j, 0) * scale1, 1e-12) << "variable " << j;
    }
}

TEST(CTRexFdpTest, ASmallIncrementAboveTheRoundingBoundCounts) {
    // Deflated shares whose penalties differ in the tenth digit: a vote moves from variable 1 to variable 0,
    // and the mass above 0.5 grows by about 3e-11. That is a true increment, far above the rounding bound of
    // about 1e-15, so the step T = 2 has a scale.
    Eigen::MatrixXi votes(5, 2);
    votes << 17, 18,
             19, 18,
             18, 18,
              2,  4,
              1,  1;
    ct::MatrixXd phi_T = shares_of(votes, 20);
    phi_T.row(0) /= 1.75;
    phi_T.row(1) /= 1.75 * (1.0 + 1e-9);
    phi_T.row(2) /= 1.75;
    phi_T.bottomRows(2) /= 2.0;
    const ct::VectorXd Phi = phi_T.col(1);

    double before = 0.0;
    double after = 0.0;
    for (Eigen::Index j = 0; j < 3; ++j) {
        before += phi_T(j, 0);
        after += phi_T(j, 1);
    }
    const double increment = after - before;
    ASSERT_GT(increment, 1e-11);
    ASSERT_LT(increment, 1e-10);

    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(/*p=*/5, /*T_stop=*/2, /*num_dummies=*/8, phi_T, Phi);

    const double scale1 = 1.0 - ((5.0 - phi_T.col(0).sum()) / 8.0) / before;
    const double scale2 = 1.0 - ((5.0 - phi_T.col(1).sum()) / 7.0) / increment;
    ASSERT_LT(scale2, -1e9);
    for (Eigen::Index j = 0; j < 5; ++j) {
        // The lost vote of variable 1 counts as zero under the negative scale
        const double gained = std::max(0.0, phi_T(j, 1) - phi_T(j, 0));
        const double expected = std::min(1.0, phi_T(j, 0) * scale1 + gained * scale2);
        EXPECT_NEAR(phi_prime(j), expected, 1e-9 * (1.0 + std::abs(expected))) << "variable " << j;
    }
    EXPECT_LT(phi_prime(3), -1e8) << "the step T = 2 has a scale";
}

TEST(CTRexFdpTest, TheRoundingBoundCountsTheTermsOfItsSums) {
    // Hundreds of variables above 0.5, between which votes move without a change of their count. The residue
    // of the two sums grows with the number of terms, above machine epsilon times the sums in part of the
    // tables, and the step still has no scale.
    std::mt19937_64 engine(20261231);
    int above_the_plain_bound = 0;   // residues above epsilon times the two sums
    for (int table = 0; table < 400; ++table) {
        const int K = table % 2 == 0 ? 20 : 50;
        const auto p = static_cast<Eigen::Index>(200 + rnd::uniform_index(engine, 401));
        Eigen::MatrixXi votes(p, 2);
        for (Eigen::Index j = 0; j < p; ++j) {
            votes(j, 0) = K / 2 + 2 + static_cast<int>(rnd::uniform_index(engine, static_cast<std::size_t>(K / 2 - 2)));
        }
        votes.col(1) = votes.col(0);
        const std::size_t moves = 1 + rnd::uniform_index(engine, 40);
        for (std::size_t m = 0; m < moves; ++m) {
            const auto gains = static_cast<Eigen::Index>(rnd::uniform_index(engine, static_cast<std::size_t>(p)));
            const auto loses = static_cast<Eigen::Index>(rnd::uniform_index(engine, static_cast<std::size_t>(p)));
            if (gains != loses && votes(gains, 1) < K && votes(loses, 1) > K / 2 + 1) {
                ++votes(gains, 1);
                --votes(loses, 1);
            }
        }
        ASSERT_EQ(votes.col(0).sum(), votes.col(1).sum());
        const ct::MatrixXd phi_T = shares_of(votes, K);
        const ct::VectorXd Phi = phi_T.col(1);

        double before = 0.0;
        double after = 0.0;
        for (Eigen::Index j = 0; j < p; ++j) {
            before += phi_T(j, 0);
            after += phi_T(j, 1);
        }
        above_the_plain_bound += after - before > ct::epsilon * (after + before) ? 1 : 0;

        const ct::VectorXd phi_prime = fdp::compute_Phi_prime(p, /*T_stop=*/2, /*num_dummies=*/p, phi_T, Phi);
        const double scale1 = 1.0 - ((static_cast<double>(p) - before) / static_cast<double>(p)) / before;
        for (Eigen::Index j = 0; j < p; ++j) {
            ASSERT_NEAR(phi_prime(j), phi_T(j, 0) * scale1, 1e-9) << "table " << table << ", variable " << j;
        }
    }
    // 31 of the 400 tables have such a residue
    EXPECT_GE(above_the_plain_bound, 15);
}

TEST(CTRexFdpTest, PhiPrimeAgreesWithTheEstimateFromTheVoteCounts) {
    // Random tables of vote counts in which votes come and go. The estimate is formed a second time from the
    // counts, where an increment is an integer and its zero test is exact.
    std::mt19937_64 engine(20261230);
    const std::array<int, 3> experiments = {10, 20, 50};
    const std::array<int, 5> moves = {-1, 0, 0, 1, 2};
    int moved_without_increment = 0;   // steps where votes moved and the mass above 0.5 kept its count
    int with_residue = 0;              // of these, the steps whose two sums differ by more than epsilon
    int lost_under_a_negative_scale = 0;   // lost votes that count as zero
    int lost_under_a_positive_scale = 0;   // lost votes that count as they are
    for (int table = 0; table < 2000; ++table) {
        const int K = experiments[rnd::uniform_index(engine, 3)];
        const auto p = static_cast<Eigen::Index>(5 + rnd::uniform_index(engine, 26));
        const auto T = static_cast<Eigen::Index>(1 + rnd::uniform_index(engine, 8));
        const auto num_dummies = T + static_cast<Eigen::Index>(rnd::uniform_index(engine, 20));
        Eigen::MatrixXi votes(p, T);
        for (Eigen::Index j = 0; j < p; ++j) {
            votes(j, 0) = static_cast<int>(rnd::uniform_index(engine, static_cast<std::size_t>(K) + 1));
            for (Eigen::Index t = 1; t < T; ++t) {
                votes(j, t) = std::clamp(votes(j, t - 1) + moves[rnd::uniform_index(engine, 5)], 0, K);
            }
        }
        const ct::MatrixXd phi_T = shares_of(votes, K);
        const ct::VectorXd Phi = phi_T.col(T - 1);
        const ct::VectorXd phi_prime = fdp::compute_Phi_prime(p, T, num_dummies, phi_T, Phi);

        ct::VectorXd expected = ct::VectorXd::Zero(p);
        for (Eigen::Index t = 0; t < T; ++t) {
            long increment = 0;
            bool moved = false;
            double before = 0.0;
            double after = 0.0;
            for (Eigen::Index j = 0; j < p; ++j) {
                if (2 * votes(j, T - 1) <= K) { continue; }
                const int last = t > 0 ? votes(j, t - 1) : 0;
                increment += votes(j, t) - last;
                moved = moved || votes(j, t) != last;
                before += t > 0 ? phi_T(j, t - 1) : 0.0;
                after += phi_T(j, t);
            }
            if (increment == 0 && moved) {
                ++moved_without_increment;
                with_residue += after - before > ct::epsilon ? 1 : 0;
            }
            double scale = 0.0;
            if (increment > 0) {
                const double all = static_cast<double>(votes.col(t).sum()) / K;
                scale = 1.0 - ((static_cast<double>(p) - all) / static_cast<double>(num_dummies - t)) /
                                  (static_cast<double>(increment) / K);
            }
            for (Eigen::Index j = 0; j < p; ++j) {
                const int change = votes(j, t) - (t > 0 ? votes(j, t - 1) : 0);
                lost_under_a_negative_scale += scale < 0.0 && change < 0 ? 1 : 0;
                lost_under_a_positive_scale += scale > 0.0 && change < 0 ? 1 : 0;
                if (scale < 0.0 && change < 0) { continue; }   // a lost vote is no evidence
                expected(j) += static_cast<double>(change) / K * scale;
            }
        }
        expected = expected.cwiseMin(1.0).eval();
        for (Eigen::Index j = 0; j < p; ++j) {
            ASSERT_NEAR(phi_prime(j), expected(j), 1e-9 * (1.0 + std::abs(expected(j))))
                << "table " << table << ", variable " << j << ", K = " << K;
        }
    }
    // The tables hold the case of the rule: 467 such steps, 88 of them with a residue
    EXPECT_GE(moved_without_increment, 200);
    EXPECT_GE(with_residue, 40);
    // Both sides of the rule for a lost vote are in the tables: 16,328 lost votes under a negative scale, which
    // count as zero, and 1,992 under a positive one, which count as they are
    EXPECT_GE(lost_under_a_negative_scale, 8000);
    EXPECT_GE(lost_under_a_positive_scale, 1000);
}

TEST(CTRexFdpTest, FdpHatIsClampedToTheUnitInterval) {
    // compute_FDP_hat() is public: a Phi' that a caller supplies above 1 (or far below
    // 0) yields an estimate in [0, 1].
    ct::VectorXd grid(1);
    grid << 0.5;
    ct::VectorXd Phi(2);
    Phi << 0.9, 0.8;
    ct::VectorXd above(2);
    above << 1.5, 1.2;
    EXPECT_EQ(fdp::compute_FDP_hat(grid, Phi, above)(0), 0.0);
    ct::VectorXd below(2);
    below << -3.0, -2.0;
    EXPECT_EQ(fdp::compute_FDP_hat(grid, Phi, below)(0), 1.0);
}

TEST(CTRexFdpTest, FdpHatCountsOnlySharesStrictlyAboveTheLevel) {
    // K = 4: grid (4 + 2i) / 8 = 0.5, 0.75; shares m / 4. Variable 1 sits on
    // the level 0.5 and variable 0 on the level 0.75: neither is counted at
    // its own level. With ties counted the estimates would be 5/12 and 3/8.
    ct::VectorXd grid(2);
    grid << 4.0 / 8.0, 6.0 / 8.0;
    ct::VectorXd Phi(3);
    Phi << 3.0 / 4.0, 2.0 / 4.0, 4.0 / 4.0;
    ct::VectorXd phi_prime(3);
    phi_prime << 0.25, 0.5, 1.0;

    const ct::VectorXd fdp_hat = fdp::compute_FDP_hat(grid, Phi, phi_prime);
    EXPECT_EQ(fdp_hat(0), 0.375) << "level 0.5 counts variables 0 and 2";
    EXPECT_EQ(fdp_hat(1), 0.0) << "level 0.75 counts variable 2 only";
}

// ---------------------------------------------------------------------------
// Selection rule: the largest count among the FEASIBLE cells.
// ---------------------------------------------------------------------------

namespace {
/** The indices of the variables a 0/1 indicator selects. */
std::vector<Eigen::Index> support_of(const ct::VectorXi& selected_var) {
    std::vector<Eigen::Index> support;
    for (Eigen::Index j = 0; j < selected_var.size(); ++j) {
        if (selected_var(j) == 1) { support.push_back(j); }
    }
    return support;
}
}  // namespace

TEST(CTRexSelectionRuleTest, AnInfeasibleCellWithTheSameCountNeverWins) {
    // Rows T = 1 and T = 2 both count 2 at v = 0.5, but only T = 1 meets the
    // target. A match over the whole grid takes the later, infeasible row ({0, 2});
    // the rule takes the feasible one ({0, 1}). Row T = 3 is dropped.
    ct::VectorXd grid(1);
    grid << 0.5;
    ct::MatrixXd Phi(3, 3);
    Phi << 1.0, 1.0, 0.0,
           1.0, 0.0, 0.6,
           1.0, 1.0, 1.0;
    ct::MatrixXd FDP(3, 1);
    FDP << 0.05, 0.30, 0.00;

    const auto sel = fdp::selected_variables(/*p=*/3, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_EQ(sel.R_mat(0, 0), 2.0);
    EXPECT_EQ(sel.R_mat(1, 0), 2.0);
    EXPECT_EQ(sel.v_thresh, 0.5);
    EXPECT_EQ(sel.T_star, 1u) << "the stopping time of the winning cell";
    EXPECT_EQ(support_of(sel.selected_var), (std::vector<Eigen::Index>{0, 1}));
}

TEST(CTRexSelectionRuleTest, NoFeasibleCellSelectsNothingAtLevelOne) {
    ct::VectorXd grid(3);
    grid << 0.5, 0.75, 0.9;
    ct::MatrixXd Phi(3, 4);
    Phi << 1.0, 1.0, 0.6, 0.0,
           1.0, 1.0, 0.8, 0.6,
           1.0, 1.0, 1.0, 1.0;
    const ct::MatrixXd FDP = ct::MatrixXd::Constant(3, 3, 0.5);

    const auto sel = fdp::selected_variables(/*p=*/4, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_TRUE(support_of(sel.selected_var).empty());
    EXPECT_EQ(sel.v_thresh, 1.0) << "no feasible cell: v_thresh is exactly 1";
    EXPECT_EQ(sel.T_star, 0u) << "no feasible cell: no stopping time";
    EXPECT_EQ(sel.R_mat.rows(), 2);
}

TEST(CTRexSelectionRuleTest, TheLargestFeasibleCountWinsTiesToTheHighestLevel) {
    // Counts per row at 0.5, 0.75, 0.9: (3, 2, 2), (4, 3, 2), (5, 4, 3), and
    // row T = 4 is dropped. The feasible cells with the largest count 3 are
    // (T = 1, 0.5), (T = 2, 0.75) and (T = 3, 0.9): the highest level wins.
    ct::VectorXd grid(3);
    grid << 0.5, 0.75, 0.9;
    ct::MatrixXd Phi(4, 6);
    Phi << 1.0, 1.0, 0.6, 0.2, 0.0, 0.0,
           1.0, 1.0, 0.8, 0.6, 0.2, 0.0,
           1.0, 1.0, 1.0, 0.8, 0.6, 0.2,
           1.0, 1.0, 1.0, 1.0, 1.0, 1.0;
    ct::MatrixXd FDP(4, 3);
    FDP << 0.05, 0.00, 0.00,
           0.20, 0.05, 0.00,
           0.30, 0.20, 0.05,
           0.00, 0.00, 0.00;

    const auto sel = fdp::selected_variables(/*p=*/6, /*tFDR=*/0.1, /*T_stop=*/4, FDP, Phi, grid);
    EXPECT_EQ(sel.v_thresh, 0.9);
    EXPECT_EQ(sel.T_star, 3u);
    EXPECT_EQ(support_of(sel.selected_var), (std::vector<Eigen::Index>{0, 1, 2}));

    // Counts per row: (3, 3, 3), (4, 3, 3), (5, 4, 3). At the highest level
    // 0.9 the count 3 occurs at T = 1 ({0, 1, 2}) and T = 2 ({0, 1, 3}), both
    // feasible, and at T = 3 ({0, 1, 2}), which is not feasible: the latest
    // FEASIBLE stopping time wins, T = 2.
    ct::MatrixXd Phi_tie(4, 6);
    Phi_tie << 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
               1.0, 1.0, 0.0, 1.0, 0.6, 0.0,
               1.0, 1.0, 1.0, 0.8, 0.6, 0.0,
               1.0, 1.0, 1.0, 1.0, 1.0, 1.0;
    ct::MatrixXd FDP_tie(4, 3);
    FDP_tie << 0.00, 0.00, 0.00,
               0.20, 0.00, 0.00,
               0.30, 0.20, 0.20,
               0.00, 0.00, 0.00;
    const auto by_time = fdp::selected_variables(6, 0.1, 4, FDP_tie, Phi_tie, grid);
    EXPECT_EQ(by_time.R_mat(2, 2), 3.0) << "T = 3 ties at the highest level";
    EXPECT_EQ(by_time.v_thresh, 0.9);
    EXPECT_EQ(by_time.T_star, 2u);
    EXPECT_EQ(support_of(by_time.selected_var), (std::vector<Eigen::Index>{0, 1, 3}));
}

TEST(CTRexSelectionRuleTest, ANaNCellIsInfeasible) {
    // Row T = 2 counts 4 at both levels, more than any other cell: at 0.5 its
    // estimate is NaN, at 0.75 above the target. Neither cell is feasible,
    // and the count 3 of T = 1 at 0.5 wins.
    ct::VectorXd grid(2);
    grid << 0.5, 0.75;
    ct::MatrixXd Phi(3, 4);
    Phi << 1.0, 1.0, 0.6, 0.0,
           1.0, 1.0, 1.0, 0.8,
           1.0, 1.0, 1.0, 1.0;
    ct::MatrixXd FDP(3, 2);
    FDP << 0.05, 0.05,
           std::numeric_limits<double>::quiet_NaN(), 0.50,
           0.00, 0.00;

    const auto sel = fdp::selected_variables(/*p=*/4, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_EQ(sel.R_mat(1, 0), 4.0);
    EXPECT_EQ(sel.v_thresh, 0.5);
    EXPECT_EQ(support_of(sel.selected_var), (std::vector<Eigen::Index>{0, 1, 2}));
}

TEST(CTRexSelectionRuleTest, AnAllNaNEstimateSelectsNothingAtLevelOne) {
    ct::VectorXd grid(2);
    grid << 0.5, 0.75;
    const ct::MatrixXd Phi = ct::MatrixXd::Ones(3, 4);
    const ct::MatrixXd FDP = ct::MatrixXd::Constant(3, 2, std::numeric_limits<double>::quiet_NaN());

    const auto sel = fdp::selected_variables(/*p=*/4, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_TRUE(support_of(sel.selected_var).empty());
    EXPECT_EQ(sel.v_thresh, 1.0) << "no feasible cell: v_thresh is exactly 1";
}

TEST(CTRexSelectionRuleTest, FeasibleCellsWithCountZeroSelectNothingAtTheLastLevel) {
    // Every cell is feasible and counts 0 (a share of 0.5 is not above the
    // level 0.5). Unlike the no-feasible-cell case, feasible cells exist, so
    // the rule returns a real cell: the last one in column-major order, whose
    // level is the last grid point. Its threshold selects nothing; v_thresh =
    // 1 is kept for "no feasible cell at all".
    ct::VectorXd grid(2);
    grid << 0.5, 0.75;
    ct::MatrixXd Phi(3, 3);
    Phi << 0.5, 0.25, 0.0,
           0.5, 0.5, 0.25,
           1.0, 1.0, 1.0;
    const ct::MatrixXd FDP = ct::MatrixXd::Zero(3, 2);

    const auto sel = fdp::selected_variables(/*p=*/3, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_TRUE((sel.R_mat.array() == 0.0).all());
    EXPECT_TRUE(support_of(sel.selected_var).empty());
    EXPECT_EQ(sel.v_thresh, 0.75);
}

TEST(CTRexSelectionRuleTest, TargetZeroAndOneAreTheEdgesOfTheRule) {
    // Counts per row at 0.5, 0.75: (3, 2) with FDP (0, 0), (4, 3) with FDP
    // (1, 0.3). tFDR = 1: every cell is feasible, the count 4 wins. tFDR = 0:
    // only the cells with FDP_hat exactly 0 are feasible, the count 3 of T = 1
    // at 0.5 wins (T = 2 ties at 0.75 but is not feasible there).
    ct::VectorXd grid(2);
    grid << 0.5, 0.75;
    ct::MatrixXd Phi(3, 4);
    Phi << 1.0, 1.0, 0.6, 0.0,
           1.0, 1.0, 1.0, 0.6,
           1.0, 1.0, 1.0, 1.0;
    ct::MatrixXd FDP(3, 2);
    FDP << 0.0, 0.0,
           1.0, 0.3,
           0.0, 0.0;

    const auto at_one = fdp::selected_variables(/*p=*/4, /*tFDR=*/1.0, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_EQ(at_one.v_thresh, 0.5);
    EXPECT_EQ(support_of(at_one.selected_var), (std::vector<Eigen::Index>{0, 1, 2, 3}));

    const auto at_zero = fdp::selected_variables(/*p=*/4, /*tFDR=*/0.0, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_EQ(at_zero.v_thresh, 0.5);
    EXPECT_EQ(support_of(at_zero.selected_var), (std::vector<Eigen::Index>{0, 1, 2}));
}

// ---------------------------------------------------------------------------
// Input validation: refused before anything is written, X keeps its bits.
// ---------------------------------------------------------------------------

namespace {
/** True when two complex matrices hold the same bytes (NaN-safe). */
bool same_bits(const ct::MatrixXcd& a, const ct::MatrixXcd& b) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           std::memcmp(a.data(), b.data(),
                       static_cast<std::size_t>(a.size()) * sizeof(ct::Scalar)) == 0;
}

/** Returns the text of the std::invalid_argument that f throws, or "" when f
 *  throws nothing (another exception class propagates). */
template <typename F>
std::string invalid_argument_text(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

const tc::dn::ScalingMode all_scaling_modes[] = {
    tc::dn::ScalingMode::L2, tc::dn::ScalingMode::ZSCORE, tc::dn::ScalingMode::NONE};
}  // namespace

TEST_F(CTRexCoreTest, NonFiniteEntryInXIsRefusedInEveryModeAndXKeepsItsBits) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const ct::Scalar bad_entries[] = {
        ct::Scalar(nan, 0.5), ct::Scalar(0.5, nan), ct::Scalar(inf, 0.0), ct::Scalar(0.0, -inf)};

    for (const auto mode : all_scaling_modes) {
        for (const bool center : {false, true}) {
            for (const ct::Scalar bad : bad_entries) {
                ct::MatrixXcd X = data_.X;
                X(3, 5) = bad;
                const ct::MatrixXcd X_before = X;
                auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
                ctrl.scaling_mode = mode;
                ctrl.center = center;
                Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
                Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

                const std::string what = invalid_argument_text(
                    [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
                EXPECT_NE(what.find("X(3, 5)"), std::string::npos) << what;
                EXPECT_NE(what.find("0-based"), std::string::npos) << what;
                EXPECT_TRUE(same_bits(X, X_before))
                    << "mode " << static_cast<int>(mode) << ", center " << center;

                // The refused constructor released its buffer claim.
                X(3, 5) = ct::Scalar(0.25, -0.25);
                EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, ctrl));
            }
        }
    }
}

TEST_F(CTRexCoreTest, NonFiniteEntryInYIsRefusedInEveryModeAndXKeepsItsBits) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const ct::Scalar bad_entries[] = {
        ct::Scalar(nan, 0.0), ct::Scalar(0.0, nan), ct::Scalar(-inf, 1.0), ct::Scalar(1.0, inf)};

    for (const auto mode : all_scaling_modes) {
        for (const ct::Scalar bad : bad_entries) {
            ct::MatrixXcd X = data_.X;
            ct::VectorXcd y = data_.y;
            y(2) = bad;
            const ct::MatrixXcd X_before = X;
            auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
            ctrl.scaling_mode = mode;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);

            const std::string what = invalid_argument_text(
                [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
            EXPECT_NE(what.find("y(2)"), std::string::npos) << what;
            EXPECT_NE(what.find("0-based"), std::string::npos) << what;
            EXPECT_TRUE(same_bits(X, X_before)) << "mode " << static_cast<int>(mode);
        }
    }
}

TEST_F(CTRexCoreTest, ConstantColumnIsRefusedUnderCentering) {
    // Centering annihilates a constant column: refused in every mode,
    // naming the column, and X keeps its bits.
    for (const auto mode : all_scaling_modes) {
        ct::MatrixXcd X = data_.X;
        X.col(4).setConstant(ct::Scalar(0.125, -0.5));
        const ct::MatrixXcd X_before = X;
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.center = true;
        ctrl.scaling_mode = mode;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

        const std::string what = invalid_argument_text(
            [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
        EXPECT_NE(what.find("column 4 (0-based)"), std::string::npos) << what;
        EXPECT_NE(what.find("centering"), std::string::npos) << what;
        EXPECT_TRUE(same_bits(X, X_before)) << "mode " << static_cast<int>(mode);
    }
}

TEST_F(CTRexCoreTest, AllZeroColumnIsRefusedWithoutCentering) {
    for (const auto mode : all_scaling_modes) {
        ct::MatrixXcd X = data_.X;
        X.col(4).setZero();
        const ct::MatrixXcd X_before = X;
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.center = false;
        ctrl.scaling_mode = mode;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

        const std::string what = invalid_argument_text(
            [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
        EXPECT_NE(what.find("column 4 (0-based)"), std::string::npos) << what;
        EXPECT_TRUE(same_bits(X, X_before)) << "mode " << static_cast<int>(mode);
    }
}

TEST_F(CTRexCoreTest, ConstantNonzeroColumnIsAcceptedWithoutCentering) {
    // A constant atom (e.g. the broadside steering vector) is a legitimate
    // column of an intercept-free dictionary: accepted in every mode when
    // centering is off (under NONE with the unit-L2 norm of the contract).
    for (const auto mode : all_scaling_modes) {
        ct::MatrixXcd X = data_.X;
        X.col(4).setConstant(ct::Scalar(1.0, 0.0) / std::sqrt(static_cast<double>(n_)));
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.center = false;
        ctrl.scaling_mode = mode;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, ctrl))
            << "mode " << static_cast<int>(mode);
    }
}

TEST_F(CTRexCoreTest, EmptyDesignAndShortResponseAreRefused) {
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    Eigen::Map<Eigen::MatrixXcd> no_columns(data_.X.data(), n_, 0);
    EXPECT_THROW(tc::CTRexSelector(no_columns, ym, 0.2, fx::quiet_control(7)), std::invalid_argument);

    Eigen::Map<Eigen::VectorXcd> no_rows_y(data_.y.data(), 0);
    Eigen::Map<Eigen::MatrixXcd> no_rows(data_.X.data(), 0, p_);
    EXPECT_THROW(tc::CTRexSelector(no_rows, no_rows_y, 0.2, fx::quiet_control(7)), std::invalid_argument);

    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> short_y(data_.y.data(), n_ - 1);
    const std::string what = invalid_argument_text(
        [&] { tc::CTRexSelector selector(Xm, short_y, 0.2, fx::quiet_control(7)); });
    EXPECT_NE(what.find("one entry per row"), std::string::npos) << what;
}

TEST_F(CTRexCoreTest, TargetFdrIsInTheClosedUnitIntervalAndNotNaN) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    for (const double refused : {std::numeric_limits<double>::quiet_NaN(), -0.1, 1.1}) {
        const std::string what = invalid_argument_text(
            [&] { tc::CTRexSelector selector(Xm, ym, refused, fx::quiet_control(7)); });
        EXPECT_NE(what.find("tFDR must be in [0, 1]"), std::string::npos)
            << "tFDR = " << refused << ": " << what;
    }
    for (const double accepted : {0.0, 1.0}) {
        EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, accepted, fx::quiet_control(7))) << "tFDR = " << accepted;
    }
}

TEST_F(CTRexCoreTest, CountsOfTheControlAreRefusedOutOfRange) {
    const ct::MatrixXcd X_before = data_.X;
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    const auto refusal = [&](std::size_t K, std::size_t max_dummy_multiplier) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.K = K;
        ctrl.max_dummy_multiplier = max_dummy_multiplier;
        return invalid_argument_text([&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
    };
    // A negative value assigned to an unsigned count wraps to the largest value
    const auto wrapped = static_cast<std::size_t>(-1);

    EXPECT_NE(refusal(0, 10).find("K must be >= 2. Got: 0"), std::string::npos);
    EXPECT_NE(refusal(1, 10).find("K must be >= 2. Got: 1"), std::string::npos);
    EXPECT_NE(refusal(wrapped, 10).find("K must be <= 2147483647. Got: "), std::string::npos);
    EXPECT_NE(refusal(20, 0).find("max_dummy_multiplier must be >= 1. Got: 0"), std::string::npos);
    EXPECT_NE(refusal(20, wrapped).find("max_dummy_multiplier * p must be <= "), std::string::npos);
    EXPECT_TRUE(same_bits(data_.X, X_before)) << "a refused count leaves X untouched";
    EXPECT_EQ(refusal(2, 1), "") << "K = 2 and max_dummy_multiplier = 1 are the smallest counts";
}

// ---------------------------------------------------------------------------
// Dead-column test, relative: a constant column under centering whatever its
// value and units; without centering only a zero norm; under- and overflow.
// ---------------------------------------------------------------------------

TEST(CTRexDeadColumnTest, ConstantColumnOfAnyValueIsRefusedUnderCentering) {
    // These columns center to rounding residue (1e-16 .. 1e-13 times their
    // norm), not to exact zero, so an absolute test at machine epsilon passed
    // most of them; the relative bound sqrt(machine epsilon) refuses all.
    datagen::SyntheticDataConfig config;
    config.n_actives = 3;
    const ct::Scalar values[] = {ct::Scalar(0.1, 0.0), ct::Scalar(0.3, 0.7), 1e-9 * ct::Scalar(0.3, 0.7)};
    for (const Eigen::Index n : {60, 150, 1000}) {
        auto data = datagen::generate_data(n, 8, 4321, config);
        for (const ct::Scalar value : values) {
            for (const auto mode : all_scaling_modes) {
                ct::MatrixXcd X = data.X;
                X.col(3).setConstant(value);
                const ct::MatrixXcd X_before = X;
                auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
                ctrl.center = true;
                ctrl.scaling_mode = mode;
                Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, 8);
                Eigen::Map<Eigen::VectorXcd> ym(data.y.data(), n);

                const std::string what = invalid_argument_text(
                    [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
                const std::string where = "n = " + std::to_string(n) + ", value (" +
                                          std::to_string(value.real()) + ", " + std::to_string(value.imag()) +
                                          "), mode " + std::to_string(static_cast<int>(mode));
                EXPECT_FALSE(what.empty()) << "accepted: " << where;
                EXPECT_NE(what.find("column 3 (0-based)"), std::string::npos) << where << ": " << what;
                EXPECT_NE(what.find("centering"), std::string::npos) << where << ": " << what;
                EXPECT_NE(what.find("centered norm / raw norm"), std::string::npos) << where << ": " << what;
                EXPECT_TRUE(same_bits(X, X_before)) << where;
            }
        }
    }
}

TEST_F(CTRexCoreTest, NearlyConstantColumnIsJudgedByItsRelativeVariation) {
    // Column c (1 + r (-1)^i): centered norm / raw norm = r. r = 1e-6 is a
    // valid column, r = 1e-10 is below sqrt(machine epsilon) and refused.
    const ct::Scalar c(0.3, 0.7);
    for (const double r : {1e-6, 1e-10}) {
        for (const auto mode : all_scaling_modes) {
            ct::MatrixXcd X = data_.X;
            for (Eigen::Index i = 0; i < n_; ++i) {
                X(i, 6) = c * (1.0 + ((i % 2 == 0) ? r : -r));
            }
            const ct::MatrixXcd X_before = X;
            auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
            ctrl.center = true;
            ctrl.scaling_mode = mode;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

            const std::string what = invalid_argument_text(
                [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
            if (r > 1e-8) {
                EXPECT_TRUE(what.empty()) << "r = " << r << ", mode " << static_cast<int>(mode) << ": " << what;
            } else {
                EXPECT_NE(what.find("column 6 (0-based)"), std::string::npos)
                    << "r = " << r << ", mode " << static_cast<int>(mode) << ": " << what;
                EXPECT_TRUE(same_bits(X, X_before));
            }
        }
    }
}

TEST_F(CTRexCoreTest, SelectionDoesNotDependOnTheUnitsOfTheData) {
    // The fixture design times 1e-20, 1e-9 and 1e9 is accepted with and
    // without centering, and a seeded run selects what the unscaled run does.
    // With y scaled alike that holds at 1e9; at 1e-9 the CT solvers' absolute
    // tolerance (machine epsilon in step-length terms that scale with y)
    // changes the paths, so that case runs with a vanishing solver tolerance.
    for (const bool center : {false, true}) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
        ctrl.center = center;
        ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
        ctrl.max_dummy_multiplier = 3;

        auto run = [&](double scale_X, double scale_y) {
            ct::MatrixXcd X = scale_X * data_.X;
            ct::VectorXcd y = scale_y * data_.y;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
            tc::CTRexSelector selector(Xm, ym, 0.2, ctrl);
            return selector.select();
        };
        auto expect_same_selection = [&](const tc::CTRexResult& a, const tc::CTRexResult& b,
                                       const std::string& where) {
            EXPECT_TRUE((a.selected_var.array() == b.selected_var.array()).all()) << where;
            EXPECT_EQ(a.T_stop, b.T_stop) << where;
        };

        const tc::CTRexResult unscaled = run(1.0, 1.0);
        // The comparison has teeth: the T-loop runs and the selection is not empty.
        EXPECT_GT(unscaled.T_stop, 1u) << "center " << center;
        EXPECT_GT(unscaled.selected_var.sum(), 0) << "center " << center;
        for (const double scale : {1e-20, 1e-9, 1e9}) {
            std::ostringstream where_stream;
            where_stream << "center " << center << ", X scaled by " << scale;
            const std::string where = where_stream.str();
            tc::CTRexResult scaled;
            ASSERT_NO_THROW(scaled = run(scale, 1.0)) << where;
            expect_same_selection(scaled, unscaled, where);
        }
        expect_same_selection(run(1e9, 1e9), unscaled,
                            "center " + std::to_string(center) + ", X and y scaled by 1e9");

        ctrl.solver_params.tol = 1e-300;
        const tc::CTRexResult unscaled_tol = run(1.0, 1.0);
        EXPECT_GT(unscaled_tol.T_stop, 1u) << "center " << center;
        EXPECT_GT(unscaled_tol.selected_var.sum(), 0) << "center " << center;
        expect_same_selection(run(1e-9, 1e-9), unscaled_tol,
                            "center " + std::to_string(center) + ", X and y scaled by 1e-9");
    }
}

TEST_F(CTRexCoreTest, TinyNonzeroColumnIsAcceptedInEveryMode) {
    // Scaling is what the normalization is for: a column of norm 1e-100 is
    // valid (centered or not), as is a constant nonzero column without
    // centering (ConstantNonzeroColumnIsAcceptedWithoutCentering).
    for (const auto mode : all_scaling_modes) {
        for (const bool center : {false, true}) {
            ct::MatrixXcd X = data_.X;
            X.col(4) *= 1e-100 / X.col(4).norm();
            auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
            ctrl.center = center;
            ctrl.scaling_mode = mode;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
            EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, ctrl))
                << "mode " << static_cast<int>(mode) << ", center " << center;
        }
    }
}

TEST_F(CTRexCoreTest, ColumnNormThatUnderflowsOrOverflowsIsRefused) {
    // Entries of 1e-170 square to below the smallest subnormal (the squared
    // norm rounds to 0), entries of 1e200 square to infinity: the divisor
    // cannot be formed, and the text names the cure (rescale the data).
    const std::pair<double, const char*> cases[] = {{1e-170, "underflows"}, {1e200, "overflows"}};
    for (const auto& [factor, word] : cases) {
        for (const auto mode : all_scaling_modes) {
            for (const bool center : {false, true}) {
                ct::MatrixXcd X = data_.X;
                X.col(2) *= factor;
                const ct::MatrixXcd X_before = X;
                auto ctrl = fx::quiet_control<tc::CTRexControl>(7);
                ctrl.center = center;
                ctrl.scaling_mode = mode;
                Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
                Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

                const std::string what = invalid_argument_text(
                    [&] { tc::CTRexSelector selector(Xm, ym, 0.2, ctrl); });
                EXPECT_NE(what.find("column 2 (0-based)"), std::string::npos) << word << ": " << what;
                EXPECT_NE(what.find(word), std::string::npos) << what;
                EXPECT_NE(what.find("Rescale"), std::string::npos) << what;
                EXPECT_TRUE(same_bits(X, X_before)) << word << ", mode " << static_cast<int>(mode)
                                                   << ", center " << center;
            }
        }
    }
}

TEST(CTRexNormalizerTest, NormalizeXRefusesBeforeWritingAndTheDummyHelperStillPins) {
    // The normalizer's own entry point validates first: X keeps its bits.
    ct::MatrixXcd X = ct::MatrixXcd::Constant(6, 3, ct::Scalar(1.0, 2.0));
    X.col(1) << ct::Scalar(1, 0), ct::Scalar(0, 1), ct::Scalar(-1, 0),
                ct::Scalar(0, -1), ct::Scalar(2, 0), ct::Scalar(0, 2);
    X(4, 2) = ct::Scalar(0.0, std::numeric_limits<double>::quiet_NaN());
    const ct::MatrixXcd X_before = X;
    tc::dn::NormalizationParams params;
    EXPECT_THROW(tc::dn::normalize_X(X, params, /*center=*/false), std::invalid_argument);
    EXPECT_TRUE(same_bits(X, X_before));

    // The dummy helper keeps warn-and-pin: an all-zero column stays zero, and one warning counts such columns
    ct::MatrixXcd D = ct::MatrixXcd::Zero(6, 3);
    D.col(1) = X_before.col(1);
    std::vector<std::string> said;
    {
        lg::ScopedWarningCollector collector;
        EXPECT_NO_THROW(tc::dn::normalize_matrix(D, /*center=*/true));
        said = collector.take();
    }
    EXPECT_EQ(said, (std::vector<std::string>{"normalize_matrix: 2 of 3 columns have the norm zero and are not "
                                              "scaled. The first is column 0 (0-based)."}));
    EXPECT_TRUE(D.col(0).isZero(0.0));
    EXPECT_TRUE(D.col(2).isZero(0.0));
    EXPECT_NEAR(D.col(1).norm(), 1.0, 1e-12);

    // A block whose columns all have a norm says nothing, and a norm far below machine epsilon is a norm
    ct::MatrixXcd E = X_before.leftCols(2);
    E.col(1) *= 1e-20;
    {
        lg::ScopedWarningCollector collector;
        tc::dn::normalize_matrix(E, /*center=*/false);
        EXPECT_TRUE(collector.take().empty());
    }
    EXPECT_NEAR(E.col(0).norm(), 1.0, 1e-12);
    EXPECT_NEAR(E.col(1).norm(), 1.0, 1e-12);
}

namespace {

/** @brief Seeded complex Gaussian variables and the response of @p active of them, spread over the columns,
 *  plus noise of the given standard deviation. */
struct DataOfSomeVariables {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Eigen::Index step;

    DataOfSomeVariables(Eigen::Index n, Eigen::Index p, Eigen::Index active, double noise)
        : X(n, p), y(n), step(p / active) {
        dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 501);
        ct::MatrixXcd e(n, 1);
        dummygen::generate_dummies(e, static_cast<std::size_t>(n), 1, 502);
        y = noise * e.col(0);
        for (Eigen::Index j = 0; j < active; ++j) { y += X.col(j * step); }
    }
};

/** @brief The selection, the last T and the warnings of one run of the plain selector. */
struct RunOfTheSelector {
    Eigen::VectorXi selected;
    std::size_t T_stop = 0;
    Eigen::Index rows_of_Phi = 0;
    std::vector<std::string> warnings;
};

/** @brief Runs the plain selector on a copy of the data, with CT-OMP where @p greedy says so. */
RunOfTheSelector run_of_the_selector(DataOfSomeVariables d, bool greedy = false, bool center = false,
                                     std::int64_t seed = 7) {
    namespace disp = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch;
    Eigen::Map<Eigen::MatrixXcd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXcd> ym(d.y.data(), d.y.size());
    auto control = fx::quiet_control(seed);
    control.center = center;
    if (greedy) { control.solver_type = disp::CTSolverType::CTOMP; }
    ctrex::utils::logging::ScopedWarningCollector collector;
    tc::CTRexSelector selector(Xm, ym, 0.2, control);
    const tc::CTRexResult result = selector.select();
    return {result.selected_var, result.T_stop, result.Phi_mat.rows(), collector.take()};
}

/** @brief The second sentence of the warning about experiments without a dummy. */
const std::string why_a_path_ends = " A path ends before a dummy joins where the active variables fit the response "
                                    "without a residual, or where a large tolerance of the solver ends it.";

}  // namespace

/** @brief A response of six variables without noise is fitted before a dummy joins a path. No experiment has a
 *  vote then: nothing is selected, the selector says so in one warning, and the T-loop does not start. With
 *  CT-LARS as with CT-OMP. */
TEST(CTRexWithoutNoise, NoDummyJoinsSoNothingIsSelectedAndTheSelectorSaysSo) {
    const std::string text = "CTRexSelector: no dummy joined the path in 20 of the 20 random experiments, so these "
                             "experiments have no vote. Nothing is selected." + why_a_path_ends;
    for (const bool greedy : {false, true}) {
        SCOPED_TRACE(greedy ? "CT-OMP" : "CT-LARS");
        const RunOfTheSelector run = run_of_the_selector(DataOfSomeVariables(60, 30, 6, 0.0), greedy);
        EXPECT_EQ(run.selected.sum(), 0);
        ASSERT_EQ(run.warnings.size(), 1u);
        EXPECT_EQ(run.warnings.front(), text);
        EXPECT_EQ(run.T_stop, 1u);
        EXPECT_EQ(run.rows_of_Phi, 1);
    }
}

/** @brief With noise the dummies join, the six variables are selected, and no warning comes. */
TEST(CTRexWithoutNoise, WithNoiseTheSelectorSelectsAndIsSilent) {
    for (const bool greedy : {false, true}) {
        SCOPED_TRACE(greedy ? "CT-OMP" : "CT-LARS");
        const RunOfTheSelector run = run_of_the_selector(DataOfSomeVariables(60, 30, 6, 0.5), greedy);
        for (Eigen::Index j = 0; j < 30; j += 5) { EXPECT_EQ(run.selected(j), 1) << "variable " << j; }
        EXPECT_TRUE(run.warnings.empty());
        EXPECT_GT(run.T_stop, 1u);
    }
}

/** @brief With 20 active variables of 150 and no noise a dummy joins before the fit in some experiments and
 *  not in others (here in 13 of 20). The warning names how many are left without a vote, it does not say
 *  that nothing is selected, and the T-loop ends at the first T without a vote, far below its bound of 50. */
TEST(CTRexWithoutNoise, TheWarningCountsTheExperimentsWithoutADummy) {
    const RunOfTheSelector run =
        run_of_the_selector(DataOfSomeVariables(100, 150, 20, 0.0), /*greedy=*/false, /*center=*/false, /*seed=*/9);
    ASSERT_EQ(run.warnings.size(), 1u);
    const std::string& text = run.warnings.front();
    const std::string head = "CTRexSelector: no dummy joined the path in ";
    const std::string tail = " of the 20 random experiments, so these experiments have no vote." + why_a_path_ends;
    ASSERT_EQ(text.compare(0, head.size(), head), 0) << text;
    ASSERT_GT(text.size(), head.size() + tail.size());
    EXPECT_EQ(text.substr(text.size() - tail.size()), tail) << text;
    const int without = std::stoi(text.substr(head.size()));
    EXPECT_GT(without, 0);
    EXPECT_LT(without, 20);
    EXPECT_LT(run.T_stop, 25u);
    EXPECT_EQ(run.rows_of_Phi, static_cast<Eigen::Index>(run.T_stop));
}

/** @brief Under centering a constant response has no variation: it counts as zero, the constructor says so,
 *  nothing is selected, and the warning of the run follows. Without centering it is a response. */
TEST(CTRexWithoutNoise, AConstantResponseUnderCenteringCountsAsZero) {
    DataOfSomeVariables d(60, 30, 6, 0.5);
    d.y.setConstant(ct::Scalar(1.3, -0.7));
    const RunOfTheSelector run = run_of_the_selector(d, /*greedy=*/false, /*center=*/true);
    EXPECT_EQ(run.selected.sum(), 0);
    ASSERT_EQ(run.warnings.size(), 2u);
    EXPECT_EQ(run.warnings.front(),
              "CTRexSelector: center = true, and y has no variation. It counts as zero, and nothing is selected.");
    EXPECT_EQ(run.warnings.back(), "CTRexSelector: no dummy joined the path in 20 of the 20 random experiments, so "
                                   "these experiments have no vote. Nothing is selected." + why_a_path_ends);
}

/** @brief center_y() sets a constant response to exact zeros and reports it. A response with an offset of 1e9
 *  and a variation of 1 keeps its variation, and without centering nothing is tested or written. */
TEST(CTRexWithoutNoise, CenterYSetsAResponseWithoutVariationToZero) {
    tc::dn::NormalizationParams params;
    ct::VectorXcd constant = ct::VectorXcd::Constant(100, ct::Scalar(1.3, -0.7));
    EXPECT_FALSE(tc::dn::center_y(constant, params, /*center=*/true));
    EXPECT_EQ(constant.cwiseAbs().maxCoeff(), 0.0);
    EXPECT_NEAR(std::abs(params.y_mean - ct::Scalar(1.3, -0.7)), 0.0, 1e-14);

    const DataOfSomeVariables d(100, 30, 6, 1.0);
    ct::VectorXcd offset = d.y.array() + ct::Scalar(1e9, -2e9);
    EXPECT_TRUE(tc::dn::center_y(offset, params, /*center=*/true));
    EXPECT_GT(offset.norm(), 1.0);

    ct::VectorXcd untouched = ct::VectorXcd::Constant(100, ct::Scalar(1.3, -0.7));
    EXPECT_TRUE(tc::dn::center_y(untouched, params, /*center=*/false));
    EXPECT_EQ(untouched(7), ct::Scalar(1.3, -0.7));
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_core */
