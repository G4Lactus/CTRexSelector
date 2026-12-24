#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cmetrics/metrics.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>

#include "../../support/quiet_control.hpp"

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace fdp = ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp;
namespace datagen = ctrex::cutils::datageneration::datagen;
namespace rates = ctrex::cmetrics;
namespace ct = ctrex::cutils::types;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods {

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

    tc::CTRexResult run_selector(tc::LLoopStrategy strategy,
                                    double tFDR = 0.2,
                                    std::int64_t seed = 7) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(tFDR, seed);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 5;
        ctrl.lloop_strategy = strategy;

        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, ctrl);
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
    const double tpp = rates::tpp(selected, data_.support);
    const double fdp = rates::fdp(selected, data_.support);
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
        EXPECT_GE(rates::tpp(selected, data_.support), 0.8)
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
    // Regression: the seed used to be truncated with
    // static_cast<unsigned int>, so seeds differing by 2^32 aliased to
    // identical runs. The occurrence statistics of two such seeds must now
    // differ (the selection itself may coincide on easy data). The seed is
    // a std::int64_t, because long holds 32 bits on Windows.
    const auto a = run_selector(tc::LLoopStrategy::SKIPL, 0.2, 99);
    const auto b = run_selector(tc::LLoopStrategy::SKIPL, 0.2,
                               std::int64_t{99} + (std::int64_t{1} << 32));
    const bool identical_runs = (a.Phi_mat.rows() == b.Phi_mat.rows()) &&
                                a.Phi_mat.isApprox(b.Phi_mat);
    EXPECT_FALSE(identical_runs);
}

TEST_F(CTRexCoreTest, PureNoiseSelectsLittle) {
    // Null model: response independent of X
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = 0;
    config.set_snr = false;
    config.noise_power = 1.0;
    auto null_data = datagen::generate_ccg_data(n_, p_, 777, config);

    auto ctrl = fx::quiet_control<tc::CTRexControl>(0.1, 5);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 5;

    Eigen::Map<Eigen::MatrixXcd> Xm(null_data.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(null_data.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, ctrl);
    const auto result = selector.select();

    // Under the null, the selector should return (almost) nothing
    EXPECT_LE(result.selected_var.sum(), 2);
}

TEST_F(CTRexCoreTest, InvalidArgumentsThrow) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

    tc::CTRexControl bad_target;
    bad_target.tFDR = -0.1;
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, bad_target), std::invalid_argument);
    bad_target.tFDR = 1.5;
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, bad_target), std::invalid_argument);

    tc::CTRexControl bad_ctrl;
    bad_ctrl.K = 1;
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, bad_ctrl), std::invalid_argument);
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
        tc::CTRexSelector selector(Xm, ym, fx::quiet_control(0.2, 7));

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
    auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
    ctrl.center = true;
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, ctrl);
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
    auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, ctrl);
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
    auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;

    tc::CTRexResult res_l2;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, ctrl);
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
        tc::CTRexSelector selector(Xm, ym, ctrl);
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
// Probe exposing build_design and the runner's dummy blocks: pins the
// white-dummy standardization convention.
class DummyConventionProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    using tc::CTRexSelector::build_design;
    const std::vector<ct::MatrixXcd>& dummy_blocks() const {
        return runner_->get_dummy_blocks();
    }
};
}  // namespace

TEST_F(CTRexCoreTest, WhiteDummiesAlwaysCenteredAndScaled) {
    // Reference convention (TRexSelector-beyond): white dummies are exact
    // zero-mean with exact working-scale norms, INDEPENDENT of ctrl.center
    // (which is purely the X/y intercept statement).
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

    {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.K = 4;
        ctrl.center = false;  // the DESIGN stays uncentered ...
        DummyConventionProbe probe(Xm, ym, ctrl);
        probe.build_design(/*num_dummies=*/p_, /*lloop_iteration=*/1);
        for (const auto& block : probe.dummy_blocks()) {
            for (Eigen::Index j = 0; j < block.cols(); ++j) {
                EXPECT_LT(std::abs(block.col(j).mean()), 1e-13)
                    << "... but dummy column " << j
                    << " must be exactly centered anyway";
                EXPECT_NEAR(block.col(j).norm(), 1.0, 1e-12)
                    << "unit-L2 dummy norm, column " << j;
            }
        }
    }

    // ZSCORE working scale: centered unit-SD dummy columns.
    {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.K = 4;
        ctrl.center = false;
        ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
        DummyConventionProbe probe(Xm, ym, ctrl);
        probe.build_design(p_, 1);
        const double sd_norm = std::sqrt(static_cast<double>(n_ - 1));
        for (const auto& block : probe.dummy_blocks()) {
            for (Eigen::Index j = 0; j < block.cols(); ++j) {
                EXPECT_LT(std::abs(block.col(j).mean()), 1e-13);
                EXPECT_NEAR(block.col(j).norm(), sd_norm, 1e-10);
            }
        }
    }
}

TEST_F(CTRexCoreTest, DefaultL2ScalingUnitNorms) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, fx::quiet_control(0.2, 7));
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_NEAR(data_.X.col(j).norm(), 1.0, 1e-10)
            << "default ScalingMode::L2 must produce unit-L2 columns";
    }
}

TEST_F(CTRexCoreTest, ZScoreScalingUnitSd) {
    auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
    ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, ctrl);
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
    auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
    ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
    ctrl.max_dummy_multiplier = 3;
    ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, ctrl);
        selector.select();
        EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
            << "select() must restore the ZSCORE-normalized X buffer.";
    }

    // Destructor path (select() never run)
    {
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        tc::CTRexSelector selector(Xm, ym, ctrl);
        EXPECT_FALSE(data_.X.isApprox(X_before, 1e-12));
    }
    EXPECT_TRUE(data_.X.isApprox(X_before, 1e-12))
        << "the destructor must restore the ZSCORE-normalized X buffer.";
}

TEST_F(CTRexCoreTest, L2AndZScoreSelectIdentically) {
    // Uniform column rescaling (unit L2 vs unit SD differ by the constant
    // factor sqrt(n-1)) leaves the LARS path order — and hence the selection
    // — invariant for the plain CTRex.
    auto ctrl_l2 = fx::quiet_control<tc::CTRexControl>(0.2, 7);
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
        tc::CTRexSelector s(Xm, ym, ctrl);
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

TEST_F(CTRexCoreTest, SecondSelectorOnSameBufferThrows) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

    tc::CTRexSelector first(Xm, ym, fx::quiet_control(0.2, 7));
    // A second live selector on the SAME buffer would corrupt both.
    EXPECT_THROW(tc::CTRexSelector(Xm, ym, fx::quiet_control(0.2, 8)),
                 std::logic_error);

    // After the first restores (select() end), the buffer is free again.
    first.select();
    EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, fx::quiet_control(0.2, 8)));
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
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.K = K;
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        const VotingGridProbe probe(Xm, ym, ctrl);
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
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.K = K;
        ctrl.opt_thresh = thresh;
        Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        const VotingGridProbe probe(Xm, ym, ctrl);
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

TEST(CTRexFdpTest, PhiPrimeIsCappedAtOneAndTheEstimateStaysNonNegative) {
    // Variable 0 drops from 1.0 to 0.6 at T = 2 (a negative increment), while
    // variable 1 rises to 0.55: the mass above Phi = 0.5 grows by only 0.15
    // against a larger expected null inflow, so the scale of T = 2 is
    // negative and their product lifts Phi'(0) above 1 before the cap.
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
    EXPECT_EQ(phi_prime(0), 1.0) << "Phi' above 1 is capped at 1";
    EXPECT_NEAR(phi_prime(1), 0.55 * scale2, 1e-12) << "Phi' below 0 stays";
    EXPECT_NEAR(phi_prime(2), scale1, 1e-12);
    EXPECT_LE(phi_prime.maxCoeff(), 1.0);

    // At v = 0.575 variables 0 and 2 are selected. Without the cap the null
    // mass is (1 - uncapped0) + (1 - scale1) < 0, a negative estimate.
    ct::VectorXd grid(3);
    grid << 0.5, 0.575, 0.8;
    ASSERT_LT((1.0 - uncapped0) + (1.0 - scale1), 0.0);
    const ct::VectorXd fdp_hat = fdp::compute_FDP_hat(grid, Phi, phi_prime);
    EXPECT_NEAR(fdp_hat(1), (1.0 - scale1) / 2.0, 1e-12);
    EXPECT_GE(fdp_hat.minCoeff(), 0.0);
    EXPECT_LE(fdp_hat.maxCoeff(), 1.0);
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
    // target. R's whole-grid match took the later, infeasible row ({0, 2});
    // the rule takes the feasible one ({0, 1}). Row T = 3 is dropped.
    ct::VectorXd grid(1);
    grid << 0.5;
    ct::MatrixXd Phi(3, 3);
    Phi << 1.0, 1.0, 0.0,
           1.0, 0.0, 0.6,
           1.0, 1.0, 1.0;
    ct::MatrixXd FDP(3, 1);
    FDP << 0.05, 0.30, 0.00;

    const auto sel = fdp::select_var_fun(/*p=*/3, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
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

    const auto sel = fdp::select_var_fun(/*p=*/4, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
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

    const auto sel = fdp::select_var_fun(/*p=*/6, /*tFDR=*/0.1, /*T_stop=*/4, FDP, Phi, grid);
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
    const auto by_time = fdp::select_var_fun(6, 0.1, 4, FDP_tie, Phi_tie, grid);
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

    const auto sel = fdp::select_var_fun(/*p=*/4, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_EQ(sel.R_mat(1, 0), 4.0);
    EXPECT_EQ(sel.v_thresh, 0.5);
    EXPECT_EQ(support_of(sel.selected_var), (std::vector<Eigen::Index>{0, 1, 2}));
}

TEST(CTRexSelectionRuleTest, AnAllNaNEstimateSelectsNothingAtLevelOne) {
    ct::VectorXd grid(2);
    grid << 0.5, 0.75;
    const ct::MatrixXd Phi = ct::MatrixXd::Ones(3, 4);
    const ct::MatrixXd FDP = ct::MatrixXd::Constant(3, 2, std::numeric_limits<double>::quiet_NaN());

    const auto sel = fdp::select_var_fun(/*p=*/4, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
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

    const auto sel = fdp::select_var_fun(/*p=*/3, /*tFDR=*/0.1, /*T_stop=*/3, FDP, Phi, grid);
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

    const auto at_one = fdp::select_var_fun(/*p=*/4, /*tFDR=*/1.0, /*T_stop=*/3, FDP, Phi, grid);
    EXPECT_EQ(at_one.v_thresh, 0.5);
    EXPECT_EQ(support_of(at_one.selected_var), (std::vector<Eigen::Index>{0, 1, 2, 3}));

    const auto at_zero = fdp::select_var_fun(/*p=*/4, /*tFDR=*/0.0, /*T_stop=*/3, FDP, Phi, grid);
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
                auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
                ctrl.scaling_mode = mode;
                ctrl.center = center;
                Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
                Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

                const std::string what = invalid_argument_text(
                    [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
                EXPECT_NE(what.find("X(3, 5)"), std::string::npos) << what;
                EXPECT_NE(what.find("0-based"), std::string::npos) << what;
                EXPECT_TRUE(same_bits(X, X_before))
                    << "mode " << static_cast<int>(mode) << ", center " << center;

                // The refused constructor released its buffer claim.
                X(3, 5) = ct::Scalar(0.25, -0.25);
                EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, ctrl));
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
            auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
            ctrl.scaling_mode = mode;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);

            const std::string what = invalid_argument_text(
                [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.center = true;
        ctrl.scaling_mode = mode;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

        const std::string what = invalid_argument_text(
            [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.center = false;
        ctrl.scaling_mode = mode;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

        const std::string what = invalid_argument_text(
            [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.center = false;
        ctrl.scaling_mode = mode;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
        EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, ctrl))
            << "mode " << static_cast<int>(mode);
    }
}

TEST_F(CTRexCoreTest, EmptyDesignAndShortResponseAreRefused) {
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    Eigen::Map<Eigen::MatrixXcd> no_columns(data_.X.data(), n_, 0);
    EXPECT_THROW(tc::CTRexSelector(no_columns, ym, fx::quiet_control(0.2, 7)), std::invalid_argument);

    Eigen::Map<Eigen::VectorXcd> no_rows_y(data_.y.data(), 0);
    Eigen::Map<Eigen::MatrixXcd> no_rows(data_.X.data(), 0, p_);
    EXPECT_THROW(tc::CTRexSelector(no_rows, no_rows_y, fx::quiet_control(0.2, 7)), std::invalid_argument);

    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> short_y(data_.y.data(), n_ - 1);
    const std::string what = invalid_argument_text(
        [&] { tc::CTRexSelector selector(Xm, short_y, fx::quiet_control(0.2, 7)); });
    EXPECT_NE(what.find("one entry per row"), std::string::npos) << what;
}

TEST_F(CTRexCoreTest, TargetFdrIsInTheClosedUnitIntervalAndNotNaN) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    for (const double refused : {std::numeric_limits<double>::quiet_NaN(), -0.1, 1.1}) {
        const std::string what = invalid_argument_text(
            [&] { tc::CTRexSelector selector(Xm, ym, fx::quiet_control(refused, 7)); });
        EXPECT_NE(what.find("tFDR must be in [0, 1]"), std::string::npos)
            << "tFDR = " << refused << ": " << what;
    }
    for (const double accepted : {0.0, 1.0}) {
        EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, fx::quiet_control(accepted, 7))) << "tFDR = " << accepted;
    }
}

TEST_F(CTRexCoreTest, CountsOfTheControlAreRefusedOutOfRange) {
    const ct::MatrixXcd X_before = data_.X;
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    const auto refusal = [&](std::size_t K, std::size_t max_dummy_multiplier) {
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.K = K;
        ctrl.max_dummy_multiplier = max_dummy_multiplier;
        return invalid_argument_text([&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = 3;
    const ct::Scalar values[] = {ct::Scalar(0.1, 0.0), ct::Scalar(0.3, 0.7), 1e-9 * ct::Scalar(0.3, 0.7)};
    for (const Eigen::Index n : {60, 150, 1000}) {
        auto data = datagen::generate_ccg_data(n, 8, 4321, config);
        for (const ct::Scalar value : values) {
            for (const auto mode : all_scaling_modes) {
                ct::MatrixXcd X = data.X;
                X.col(3).setConstant(value);
                const ct::MatrixXcd X_before = X;
                auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
                ctrl.center = true;
                ctrl.scaling_mode = mode;
                Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, 8);
                Eigen::Map<Eigen::VectorXcd> ym(data.y.data(), n);

                const std::string what = invalid_argument_text(
                    [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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
            auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
            ctrl.center = true;
            ctrl.scaling_mode = mode;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

            const std::string what = invalid_argument_text(
                [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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
        auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
        ctrl.center = center;
        ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
        ctrl.max_dummy_multiplier = 3;

        auto run = [&](double scale_X, double scale_y) {
            ct::MatrixXcd X = scale_X * data_.X;
            ct::VectorXcd y = scale_y * data_.y;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
            tc::CTRexSelector selector(Xm, ym, ctrl);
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
            auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
            ctrl.center = center;
            ctrl.scaling_mode = mode;
            Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
            EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, ctrl))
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
                auto ctrl = fx::quiet_control<tc::CTRexControl>(0.2, 7);
                ctrl.center = center;
                ctrl.scaling_mode = mode;
                Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
                Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);

                const std::string what = invalid_argument_text(
                    [&] { tc::CTRexSelector selector(Xm, ym, ctrl); });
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

    // The dummy helper keeps warn-and-pin: an all-zero column stays zero.
    ct::MatrixXcd D = ct::MatrixXcd::Zero(6, 2);
    D.col(0) = X_before.col(1);
    EXPECT_NO_THROW(tc::dn::normalize_matrix(D, /*center=*/true));
    EXPECT_TRUE(D.col(1).isZero(0.0));
    EXPECT_NEAR(D.col(0).norm(), 1.0, 1e-12);
}

TEST_F(CTRexCoreTest, SecondSelectCallThrows) {
    Eigen::Map<Eigen::MatrixXcd> Xm(data_.X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(data_.y.data(), n_);
    tc::CTRexSelector selector(Xm, ym, fx::quiet_control(0.2, 7));
    selector.select();
    EXPECT_THROW(selector.select(), std::logic_error)
        << "a second select() would silently run on restored (raw) data";
}

} /* End of namespace ctrex::test::ctrex_selector_methods */
