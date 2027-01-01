#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cmetrics/metrics.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace er = ctrex::ctrex_selector_methods::ad::utils::experiment_runner;
namespace fdp = ctrex::ctrex_selector_methods::ad::utils::fdp;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace metrics = ctrex::metrics;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_da {

// ---------------------------------------------------------------------------
// A grouped complex design: groups of phase-rotated copies of a base signal
// (strongly correlated within a group) plus light noise, one active variable
// per active group. Correlation structure is what DA exploits.
// ---------------------------------------------------------------------------
class CTRexDATest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 90;
    static constexpr Eigen::Index p_ = 40;
    static constexpr Eigen::Index group_size_ = 5;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;
    std::vector<std::size_t> active_;

    void SetUp() override { draw_design(/*seed=*/31, /*noise=*/0.1, /*active=*/{0, 10, 20}); }

    /** @brief Draws X_ and y_ with the seeds seed to seed + 2. The noise level of a column is relative to the base
     *  signal of its group, and active_ takes the active variables. */
    void draw_design(unsigned seed, double noise_level, std::vector<std::size_t> active) {
        const Eigen::Index num_groups = p_ / group_size_;
        ct::MatrixXcd base(n_, num_groups), noise(n_, p_);
        dummygen::generate_dummies(base, n_, num_groups, seed);
        dummygen::generate_dummies(noise, n_, p_, seed + 1);

        std::mt19937 gen(seed + 2);
        rnd::UniformReal phase(0.0, 6.283185);

        X_.resize(n_, p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            const Eigen::Index g = j / group_size_;
            const double theta = phase(gen);
            X_.col(j) = base.col(g) *
                            ct::Scalar(std::cos(theta), std::sin(theta)) +
                        noise_level * noise.col(j);
        }

        active_ = std::move(active);
        ct::VectorXcd y_true = ct::VectorXcd::Zero(n_);
        for (auto idx : active_) {
            y_true += ct::Scalar(1.0, 1.0) * X_.col(static_cast<Eigen::Index>(idx));
        }
        const double signal_power = y_true.squaredNorm() / static_cast<double>(n_);
        const double noise_sd = std::sqrt(signal_power / 8.0 / 2.0);
        rnd::Normal normal;
        y_.resize(n_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            y_(i) = y_true(i) + fx::draw_complex(normal, gen, noise_sd);
        }
    }

    da::CTRexDAResult run_da(
        da::DAMethod method,
        tc::dn::ScalingMode scaling_mode = tc::dn::ScalingMode::L2) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.scaling_mode = scaling_mode;
        ctrl.da_method = method;

        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
        da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        return selector.get_result();
    }

    /** @brief Runs AR1 with a coefficient, up to 5p dummies and its own copy of the data: the restore of X is
     *  exact only up to rounding. */
    da::CTRexDAResult run_ar1(double corr_coef, tc::dn::ScalingMode scaling_mode = tc::dn::ScalingMode::L2) const {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 5;
        ctrl.scaling_mode = scaling_mode;
        ctrl.da_method = da::DAMethod::AR1;
        ctrl.corr_coef = corr_coef;

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        return selector.get_result();
    }

    /** @brief A coefficient that gives AR1 the half-width 2, less than a group of the design. */
    static constexpr double narrow_window_ = 0.1;
};

// ---------------------------------------------------------------------------
// The result of T-Rex+DA before a run, and its getters, which read one field
// of get_result() each.
// ---------------------------------------------------------------------------
TEST_F(CTRexDATest, TheResultHoldsItsDefaultsBeforeSelect) {
    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
    ctrl.da_method = da::DAMethod::AR1;
    const da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);

    const da::CTRexDAResult& result = selector.get_result();
    EXPECT_EQ(result.rho_thresh, da::NO_RHO_THRESH);
    EXPECT_EQ(result.rho_grid.size(), 0);
    EXPECT_EQ(result.da_method_used, da::DAMethod::BT) << "the default of the control, not the method of the run";
    EXPECT_EQ(result.corr_coef_used, 0.0);
    EXPECT_TRUE(result.FDP_hat_array_bt.empty());
    EXPECT_TRUE(result.Phi_array_bt.empty());
    EXPECT_TRUE(result.R_array_bt.empty());
    EXPECT_EQ(result.T_stop, 0u) << "the base part is empty as well";
    EXPECT_EQ(selector.get_rho_thresh(), da::NO_RHO_THRESH);
    EXPECT_EQ(selector.get_rho_grid().size(), 0);
    EXPECT_EQ(selector.get_da_method_used(), da::DAMethod::BT);
    EXPECT_EQ(selector.get_corr_coef_used(), 0.0);
}

TEST_F(CTRexDATest, TheGettersReadTheResult) {
    for (const auto method : {da::DAMethod::AR1, da::DAMethod::BT, da::DAMethod::NN}) {
        const std::string where = "method " + std::to_string(static_cast<int>(method));
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.da_method = method;
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        const tc::CTRexResult returned = selector.select();

        const da::CTRexDAResult& result = selector.get_result();
        EXPECT_EQ(selector.get_da_method_used(), method) << where;
        EXPECT_EQ(result.da_method_used, method) << where;
        EXPECT_EQ(selector.get_corr_coef_used(), result.corr_coef_used) << where;
        EXPECT_EQ(selector.get_rho_thresh(), result.rho_thresh) << where;
        EXPECT_EQ(selector.get_rho_grid(), result.rho_grid) << where;
        EXPECT_EQ(selector.get_FDP_hat_array_bt(), result.FDP_hat_array_bt) << where;
        EXPECT_EQ(selector.get_Phi_array_bt(), result.Phi_array_bt) << where;
        EXPECT_EQ(selector.get_R_array_bt(), result.R_array_bt) << where;

        // One matrix per point of the grid, and no grid for AR1
        const bool has_grid = method == da::DAMethod::BT || method == da::DAMethod::NN;
        const auto grid_len = static_cast<std::size_t>(result.rho_grid.size());
        EXPECT_EQ(grid_len > 0, has_grid) << where;
        EXPECT_EQ(result.FDP_hat_array_bt.size(), grid_len) << where;
        EXPECT_EQ(result.Phi_array_bt.size(), grid_len) << where;
        EXPECT_EQ(result.R_array_bt.size(), grid_len) << where;
        for (Eigen::Index r = 1; r < result.rho_grid.size(); ++r) {
            EXPECT_LE(result.rho_grid(r - 1), result.rho_grid(r)) << where << ": the grid is ascending";
        }
        if (has_grid) { EXPECT_EQ(result.corr_coef_used, 0.0) << where << ": no coefficient with a grid"; }

        // rho_thresh is a point of the grid when a cell was selected, and NO_RHO_THRESH else
        if (has_grid && result.T_star > 0) {
            EXPECT_TRUE((result.rho_grid.array() == result.rho_thresh).any()) << where;
        } else {
            EXPECT_EQ(result.rho_thresh, da::NO_RHO_THRESH) << where;
        }

        // The base part is the result that select() returned
        EXPECT_EQ(result.selected_indices, returned.selected_indices) << where;
        EXPECT_EQ(result.T_star, returned.T_star) << where;
        EXPECT_EQ(result.v_thresh, returned.v_thresh) << where;
    }
}

// The selection of BT and NN is taken at the cell (T_star, v_thresh, rho_thresh): the selected
// variables are those whose deflated occurrence at T_star under the winning rho exceeds v_thresh.
TEST_F(CTRexDATest, TheSelectionOfTheRhoMethodsIsTakenAtTStar) {
    for (const auto method : {da::DAMethod::BT, da::DAMethod::NN}) {
        const auto res = run_da(method);
        const std::string where = "method " + std::to_string(static_cast<int>(method));
        EXPECT_EQ(res.selected_indices, tc::selected_indices_of(res.selected_var)) << where;
        if (method == da::DAMethod::BT) { ASSERT_GT(res.selected_var.sum(), 0) << where; }
        if (res.T_star == 0) {
            // No feasible cell: nothing is selected at the voting threshold 1
            EXPECT_EQ(res.v_thresh, 1.0) << where;
            EXPECT_EQ(res.selected_var.sum(), 0) << where;
            continue;
        }
        EXPECT_LE(res.T_star, res.T_stop > 1 ? res.T_stop - 1 : 1u) << where;

        Eigen::Index grid_point = res.rho_grid.size();
        for (Eigen::Index r = 0; r < res.rho_grid.size(); ++r) {
            if (res.rho_grid(r) == res.rho_thresh) { grid_point = r; }
        }
        ASSERT_LT(grid_point, res.rho_grid.size()) << where << ": rho_thresh is a point of the rho grid";
        const auto win = static_cast<std::size_t>(grid_point);
        const auto row = static_cast<Eigen::Index>(res.T_star) - 1;
        ASSERT_LT(row, res.Phi_array_bt[win].rows()) << where;
        for (Eigen::Index j = 0; j < p_; ++j) {
            EXPECT_EQ(res.selected_var(j) == 1, res.Phi_array_bt[win](row, j) > res.v_thresh)
                << where << ", variable " << j;
        }
    }
}

// AR1 selects on the deflated occurrences of the 2-D grid, at the cell (T_star, v_thresh).
TEST_F(CTRexDATest, TheSelectionOfAR1IsTakenAtTStar) {
    const auto res = run_ar1(narrow_window_);
    EXPECT_EQ(res.selected_indices, tc::selected_indices_of(res.selected_var));
    ASSERT_GT(res.T_star, 0u);
    ASSERT_GT(res.selected_var.sum(), 0);
    const auto row = static_cast<Eigen::Index>(res.T_star) - 1;
    ASSERT_LT(row, res.Phi_mat.rows());
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_EQ(res.selected_var(j) == 1, res.Phi_mat(row, j) > res.v_thresh) << "variable " << j;
    }
}

// The mean FDP of BT and NN over data sets stays below the target. The columns of a group correlate by about 0.7, and
// the first column of five of the eight groups is active. The bound on the mean TPP refuses a method that keeps the
// target because it selects nothing.
TEST_F(CTRexDATest, TheMeanFdpOfTheRhoMethodsStaysBelowTheTarget) {
    constexpr int data_sets = 30;
    constexpr double tFDR = 0.2;
    for (const auto method : {da::DAMethod::BT, da::DAMethod::NN}) {
        double mean_fdp = 0.0, mean_tpp = 0.0;
        for (int k = 0; k < data_sets; ++k) {
            draw_design(static_cast<unsigned>(31 + 1000 * k), /*noise=*/0.7, {0, 5, 10, 15, 20});
            auto ctrl = fx::quiet_control<da::CTRexDAControl>(11 + k);
            ctrl.K = 10;
            ctrl.max_dummy_multiplier = 5;
            ctrl.da_method = method;
            Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
            Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
            da::CTRexDASelector selector(Xm, ym, tFDR, ctrl);
            const std::vector<std::size_t> selected = selector.select().selected_indices;
            mean_fdp += metrics::fdp(selected, active_) / data_sets;
            mean_tpp += metrics::tpp(selected, active_) / data_sets;
        }
        EXPECT_LT(mean_fdp, tFDR) << "method " << static_cast<int>(method);
        EXPECT_GT(mean_tpp, 0.3) << "method " << static_cast<int>(method);
    }
}

// L2 and ZSCORE runs select identically and stop at the same T, because the coherences do not depend on the scale
// of a column and the dummies are standardized per mode. Up to 5p dummies let the T-loop run (T_stop > 1) for every
// method on this design. The estimate of AR1 is that of a wide window there, which leaves nothing to select, so the
// run takes a supplied coefficient and the estimates of the two modes are compared by themselves.
TEST_F(CTRexDATest, ScalingModeParity) {
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[static_cast<std::size_t>(j)] = j / group_size_; }

    auto run = [&](da::DAMethod method, bool prior_groups, tc::dn::ScalingMode mode) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 5;
        ctrl.scaling_mode = mode;
        ctrl.da_method = method;
        if (method == da::DAMethod::AR1) { ctrl.corr_coef = narrow_window_; }
        if (prior_groups) { ctrl.prior_groups = {level}; }

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        return selector.get_result();
    };

    for (const bool prior_groups : {false, true}) {
        for (auto method : {da::DAMethod::AR1, da::DAMethod::BT}) {
            if (prior_groups && method != da::DAMethod::BT) { continue; }
            const std::string where = prior_groups ? std::string("PRIOR_GROUPS")
                                                   : "method " + std::to_string(static_cast<int>(method));
            const auto res_l2 = run(method, prior_groups, tc::dn::ScalingMode::L2);
            const auto res_z = run(method, prior_groups, tc::dn::ScalingMode::ZSCORE);
            EXPECT_GT(res_l2.T_stop, 1u) << where;
            EXPECT_GT(res_z.T_stop, 1u) << where;
            EXPECT_GT(res_l2.selected_var.sum(), 0) << where;
            EXPECT_TRUE((res_l2.selected_var.array() == res_z.selected_var.array()).all()) << where;
            EXPECT_EQ(res_l2.T_stop, res_z.T_stop) << where;
        }
    }

    const double of_l2 = run_ar1(tc::AUTO_ESTIMATE_CORRELATION, tc::dn::ScalingMode::L2).corr_coef_used;
    const double of_z = run_ar1(tc::AUTO_ESTIMATE_CORRELATION, tc::dn::ScalingMode::ZSCORE).corr_coef_used;
    EXPECT_GT(of_l2, 0.5);
    EXPECT_NEAR(of_l2, of_z, 1e-12);
}

TEST_F(CTRexDATest, XRestoredAfterSelect) {
    // X is normalized in place through the Map during select() and must be
    // restored to the original values (up to round-trip FP error) on return.
    const ct::MatrixXcd X_before = X_;
    run_da(da::DAMethod::BT);
    EXPECT_TRUE(X_.isApprox(X_before, 1e-12))
        << "The caller's X buffer must be restored after select().";
}

// ---------------------------------------------------------------------------
// Validation.
// ---------------------------------------------------------------------------
TEST_F(CTRexDATest, ValidationThrows) {
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);

    auto bad_thresh = fx::quiet_control<da::CTRexDAControl>(11);
    bad_thresh.rho_thresh_da = 1.5;
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_thresh),
                 std::invalid_argument);

    auto bad_groups = fx::quiet_control<da::CTRexDAControl>(11);
    bad_groups.prior_groups = {std::vector<Eigen::Index>(p_ - 1, 0)};  // wrong length
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_groups),
                 std::invalid_argument);

    auto bad_labels = fx::quiet_control<da::CTRexDAControl>(11);
    bad_labels.prior_groups = {std::vector<Eigen::Index>(p_, 0)};
    bad_labels.prior_groups[0][3] = -1;  // negative label
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_labels),
                 std::invalid_argument);

    // WARD heights are not correlation distances, so the DA rho grid
    // rho = 1 - height would leave [0, 1]; rejected for BT/PRIOR_GROUPS.
    auto bad_linkage = fx::quiet_control<da::CTRexDAControl>(11);
    bad_linkage.hc_linkage =
        ctrex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::WARD;
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_linkage),
                 std::invalid_argument);
}

TEST_F(CTRexDATest, PriorGroupsRuns) {
    // Two (identical) hierarchy levels of true group labels: the constraint
    // partition is the group structure itself; the rho grid comes from the
    // pooled within-group dendrogram heights + the rho = 1 anchor,
    // subsampled to hc_grid_length (default min(20, p) = 20).
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[j] = j / group_size_; }

    auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 3;
    ctrl.prior_groups = {level, level};

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
    selector.select();
    const auto res = selector.get_result();
    EXPECT_EQ(res.da_method_used, da::DAMethod::PRIOR_GROUPS);
    ASSERT_EQ(res.rho_grid.size(), 20);
    EXPECT_DOUBLE_EQ(res.rho_grid(res.rho_grid.size() - 1), 1.0);
}

// ---------------------------------------------------------------------------
// AR(1) correlation estimator recovers a known coefficient. A probe subclass
// exposes the protected estimator (the reference test pattern).
// ---------------------------------------------------------------------------
class DAProbe : public da::CTRexDASelector {
public:
    using da::CTRexDASelector::CTRexDASelector;
    double ar1() const { return estimate_ar1_corr(); }
};

TEST(CTRexDAEstimator, AR1RecoversKnownRho) {
    // AR(1) across the p predictors (columns) for each sample (row):
    // x_{i,t} = rho x_{i,t-1} + sqrt(1 - rho^2) e_{i,t}, complex innovations.
    const Eigen::Index n = 150, p = 500;
    const double rho = 0.7;
    const double s = std::sqrt(1.0 - rho * rho);
    std::mt19937 gen(7);
    rnd::Normal nd;

    ct::MatrixXcd X(n, p);
    for (Eigen::Index i = 0; i < n; ++i) {
        ct::Scalar prev = fx::draw_complex(nd, gen) / std::sqrt(2.0);
        X(i, 0) = prev;
        for (Eigen::Index t = 1; t < p; ++t) {
            const ct::Scalar e = fx::draw_complex(nd, gen) / std::sqrt(2.0);
            const ct::Scalar cur = rho * prev + s * e;
            X(i, t) = cur;
            prev = cur;
        }
    }
    ct::VectorXcd y = X.col(0);  // arbitrary; estimator ignores y

    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n);
    auto ctrl = fx::quiet_control<da::CTRexDAControl>(1);
    ctrl.da_method = da::DAMethod::AR1;
    DAProbe probe(Xm, ym, 0.2, ctrl);

    EXPECT_NEAR(probe.ar1(), rho, 0.08);
}

// Columns that are multiples of each other have the coherence 1. The estimate is never above it, so it stays a
// correlation coefficient.
TEST(CTRexDAEstimator, AR1OfProportionalColumnsIsAtMostOne) {
    const Eigen::Index n = 30, p = 8;
    for (unsigned seed = 1; seed <= 20; ++seed) {
        ct::MatrixXcd draws(n, p);
        dummygen::generate_dummies(draws, n, p, seed);
        ct::MatrixXcd X(n, p);
        for (Eigen::Index j = 0; j < p; ++j) { X.col(j) = draws(0, j) * draws.col(0); }
        ct::VectorXcd y = draws.col(1);
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n);
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(1);
        ctrl.da_method = da::DAMethod::AR1;
        const DAProbe probe(Xm, ym, 0.2, ctrl);
        EXPECT_LE(probe.ar1(), 1.0) << "seed " << seed;
        EXPECT_NEAR(probe.ar1(), 1.0, 1e-12) << "seed " << seed;
    }
}

// ---------------------------------------------------------------------------
// Prior groups — constrained sub-clustering. A probe exposes the protected
// setup machinery and dependency-structure fields (reference test pattern).
// ---------------------------------------------------------------------------
class DASetupProbe : public da::CTRexDASelector {
public:
    using da::CTRexDASelector::CTRexDASelector;
    using da::CTRexDASelector::setup_da;
    using da::CTRexDASelector::da_correct;
    using da::CTRexDASelector::evaluate_step;
    using da::CTRexDASelector::da_setup_;
    using da::CTRexDASelector::phi_acc_bt_;
    using da::CTRexDASelector::fdp_acc_bt_;
    using da::CTRexDASelector::BTSelection;
    using da::CTRexDASelector::select_variables_bt;
    using da::CTRexDASelector::corr_distance_matrix;
};

/** @brief A DASetupProbe on its own copy of (X, y), with the target 0.2 and
 *  the seed 42 and without output; the copies and their Maps outlive the
 *  probe, which keeps a pointer to the Map of X. */
struct DAProbeRun {
    ct::MatrixXcd X_run;
    ct::VectorXcd y_run;
    Eigen::Map<ct::MatrixXcd> Xm;
    Eigen::Map<ct::VectorXcd> ym;
    DASetupProbe probe;

    DAProbeRun(const ct::MatrixXcd& X, const ct::VectorXcd& y,
               const da::CTRexDAControl& ctrl)
        : X_run(X), y_run(y),
          Xm(X_run.data(), X_run.rows(), X_run.cols()),
          ym(y_run.data(), y_run.size()),
          probe(Xm, ym, 0.2, run_settings(ctrl)) {}

    /** @brief Returns the control with the run settings of the probe. */
    static da::CTRexDAControl run_settings(da::CTRexDAControl ctrl) {
        ctrl.seed = 42;
        ctrl.verbose = false;
        return ctrl;
    }
};

TEST_F(CTRexDATest, PriorGroupsConstrainedSubclusteringStructure) {
    // One level with the true group labels: the rho grid must end at the
    // conservative rho = 1 singleton anchor, no neighborhood may cross a
    // prior-group boundary, and no neighborhood can exceed the group size.
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[j] = j / group_size_; }

    auto ctrl = fx::quiet_control<da::CTRexDAControl>(42);
    ctrl.prior_groups = {level};

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    DASetupProbe probe(Xm, ym, 0.2, ctrl);
    probe.setup_da();

    ASSERT_TRUE(probe.da_setup_.use_bt_style);
    const std::size_t grid_len = probe.da_setup_.rho_grid_len;
    ASSERT_EQ(grid_len, std::min<std::size_t>(20, static_cast<std::size_t>(p_)));
    ASSERT_EQ(probe.da_setup_.rho_grid.size(), static_cast<Eigen::Index>(grid_len));
    for (std::size_t r = 1; r < grid_len; ++r) {
        EXPECT_LE(probe.da_setup_.rho_grid[r - 1], probe.da_setup_.rho_grid[r]);
    }
    EXPECT_DOUBLE_EQ(probe.da_setup_.rho_grid[grid_len - 1], 1.0);

    bool any_nonempty = false;
    for (Eigen::Index j = 0; j < p_; ++j) {
        for (std::size_t r = 0; r < grid_len; ++r) {
            const auto& mates = probe.da_setup_.gr_j_list[static_cast<std::size_t>(j)][r];
            if (!mates.empty()) { any_nonempty = true; }
            // Hard constraint: mates never leave the prior group.
            for (const auto k : mates) {
                EXPECT_EQ(k / group_size_, j / group_size_)
                    << "Neighborhood crossed a prior-group boundary.";
                EXPECT_NE(k, j);
            }
            // Tightness: never more mates than the prior group offers.
            EXPECT_LE(mates.size(), static_cast<std::size_t>(group_size_ - 1));
        }
        // rho = 1 anchor: all neighborhoods empty (conservative Psi = 1/2).
        EXPECT_TRUE(probe.da_setup_.gr_j_list[static_cast<std::size_t>(j)][grid_len - 1].empty());
    }
    EXPECT_TRUE(any_nonempty)
        << "Sub-clustering produced no neighborhoods at any grid point.";
}

TEST_F(CTRexDATest, PriorGroupsFinestCommonRefinement) {
    // Level 0 = the true groups (size 5), level 1 = parity: the constraint
    // partition is the finest common refinement, so an admissible mate must
    // share the group AND the parity.
    std::vector<Eigen::Index> level0(p_), level1(p_);
    for (Eigen::Index j = 0; j < p_; ++j) {
        level0[j] = j / group_size_;
        level1[j] = j % 2;
    }

    auto ctrl = fx::quiet_control<da::CTRexDAControl>(42);
    ctrl.prior_groups = {level0, level1};

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    DASetupProbe probe(Xm, ym, 0.2, ctrl);
    probe.setup_da();

    for (Eigen::Index j = 0; j < p_; ++j) {
        for (std::size_t r = 0; r < probe.da_setup_.rho_grid_len; ++r) {
            for (const auto k :
                 probe.da_setup_.gr_j_list[static_cast<std::size_t>(j)][r]) {
                EXPECT_EQ(k / group_size_, j / group_size_);
                EXPECT_EQ(k % 2, j % 2)
                    << "Neighborhood ignored the refinement level.";
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The cut of a BT-style grid point. A grid point stands for a merge height h
// (rho = 1 - h) and is cut at h, so the two clusters joined there are
// neighbors at that point. A cut at 1 - rho loses the merge when 1 - h rounds.
// ---------------------------------------------------------------------------

namespace {

/** @brief Returns one column of the cluster @p id of an agglomerative_cluster merge list over
 *  @p p objects (an id >= p names the cluster formed by merge id - p). */
Eigen::Index cluster_member(const std::vector<hac::MergeStep>& merges, Eigen::Index p, Eigen::Index id) {
    while (id >= p) { id = merges[static_cast<std::size_t>(id - p)].cluster1; }
    return id;
}

/**
 * @brief Expects that every grid point of @p probe but the rho = 1 anchor keeps
 * the merge that defines it: the two clusters it joins are neighbors there.
 * Dendrogram g of @p merges runs over the columns @p groups[g] (local ids).
 * Returns the number of grid points checked.
 */
std::size_t expect_every_grid_point_keeps_its_merge(const DASetupProbe& probe,
                                              const std::vector<std::vector<Eigen::Index>>& groups,
                                              const std::vector<std::vector<hac::MergeStep>>& merges) {
    std::size_t checked = 0;
    for (std::size_t r = 0; r + 1 < probe.da_setup_.rho_grid_len; ++r) {
        bool found = false;
        for (std::size_t g = 0; g < groups.size() && !found; ++g) {
            const auto size = static_cast<Eigen::Index>(groups[g].size());
            for (const auto& step : merges[g]) {
                if (1.0 - step.distance != probe.da_setup_.rho_grid[r]) { continue; }
                const auto& cols = groups[g];
                const Eigen::Index a = cols[static_cast<std::size_t>(cluster_member(merges[g], size, step.cluster1))];
                const Eigen::Index b = cols[static_cast<std::size_t>(cluster_member(merges[g], size, step.cluster2))];
                const auto& mates = probe.da_setup_.gr_j_list[static_cast<std::size_t>(a)][r];
                EXPECT_NE(std::find(mates.begin(), mates.end(), b), mates.end())
                    << "grid point " << r << " lost the merge of columns " << a << " and " << b
                    << " at height " << step.distance;
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found) << "grid point " << r << " stands for no merge height";
        ++checked;
    }
    return checked;
}

/**
 * @brief An integer design on the edge: 17 rows (n - 1 = 16) and columns whose
 * Gram entries are real integers / 64, so under ScalingMode::NONE every distance
 * is computed exactly and alike on every platform. Under Average linkage columns
 * 0 and 1 merge first; their merge with column 2 has a height h whose 1 - h is a
 * rounding tie, with 1 - (1 - h) < h. Columns 3 and 4 form a second pair.
 */
ct::MatrixXcd da_cut_edge_design() {
    const std::vector<std::vector<int>> columns = {
        {-2, -5, 2, -5, 3, 3, 3, 5, -2, -3, 3, -4, 5, 5, -4, 4, 2},
        {-2, -3, 2, -5, 5, 3, 4, 4, -3, -4, 5, -4, 4, 4, -3, 5, 1},
        {-1, -4, 3, -3, 4, 4, 4, 3, -1, -5, 4, -3, 4, 5, -5, 5, 1},
        {-3, 1, 2, -4, -3, -3, 3, -2, 1, 2, 2, -2, -2, -2, 3, -5, -2},
        {-4, 1, 3, -4, -4, -3, 4, -2, 1, 1, 3, -2, -2, -2, 3, -5, -2}};
    // Phases i, -i, i in the first group and 1, -1 in the second keep every Gram
    // entry real; the factor 1/8 puts the column norms into [0.25, 4].
    const std::vector<ct::Scalar> phases = {{0.0, 1.0}, {0.0, -1.0}, {0.0, 1.0}, {1.0, 0.0}, {-1.0, 0.0}};
    ct::MatrixXcd X(17, 5);
    for (Eigen::Index j = 0; j < 5; ++j) {
        for (Eigen::Index i = 0; i < 17; ++i) {
            const double entry = columns[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] / 8.0;
            X(i, j) = phases[static_cast<std::size_t>(j)] * entry;
        }
    }
    return X;
}

}  // namespace

TEST(CTRexDASetup, EveryBTGridPointKeepsItsMerge) {
    const ct::MatrixXcd X = da_cut_edge_design().leftCols(3);
    const ct::VectorXcd y = X.rowwise().sum();
    da::CTRexDAControl ctrl;
    ctrl.da_method = da::DAMethod::BT;
    ctrl.hc_linkage = hac::LinkageMethod::AVERAGE;
    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
    DAProbeRun run(X, y, ctrl);
    run.probe.setup_da();

    const auto merges = hac::agglomerative_cluster(run.probe.corr_distance_matrix(), hac::LinkageMethod::AVERAGE);
    ASSERT_EQ(merges.size(), 2u);
    // The design sits on the edge on this platform: 1 - rho is below the height.
    const double height = merges[1].distance;
    ASSERT_LT(1.0 - (1.0 - height), height);

    ASSERT_EQ(run.probe.da_setup_.rho_grid_len, 3u);
    EXPECT_EQ(expect_every_grid_point_keeps_its_merge(run.probe, {{0, 1, 2}}, {merges}), 2u);
    for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_EQ(run.probe.da_setup_.gr_j_list[j][0].size(), 2u) << "column " << j;
    }
}

TEST(CTRexDASetup, EveryPriorGroupsGridPointKeepsItsMerge) {
    const ct::MatrixXcd X = da_cut_edge_design();
    const ct::VectorXcd y = X.rowwise().sum();
    da::CTRexDAControl ctrl;
    ctrl.prior_groups = {{0, 0, 0, 1, 1}};
    ctrl.hc_linkage = hac::LinkageMethod::AVERAGE;
    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
    DAProbeRun run(X, y, ctrl);
    run.probe.setup_da();

    const std::vector<std::vector<Eigen::Index>> groups = {{0, 1, 2}, {3, 4}};
    std::vector<std::vector<hac::MergeStep>> merges;
    for (const auto& cols : groups) {
        merges.push_back(
            hac::agglomerative_cluster(run.probe.corr_distance_matrix(cols), hac::LinkageMethod::AVERAGE));
    }
    ASSERT_EQ(merges[0].size(), 2u);
    const double height = merges[0][1].distance;
    ASSERT_LT(1.0 - (1.0 - height), height);

    // Three pooled heights and the anchor.
    ASSERT_EQ(run.probe.da_setup_.rho_grid_len, 4u);
    EXPECT_EQ(expect_every_grid_point_keeps_its_merge(run.probe, groups, merges), 3u);
}

TEST_F(CTRexDATest, BTStyleNeighborsAgreeUnderL2AndZScore) {
    // Each mode on its own copy of the fixture: the neighbor structure is
    // identical, the grids agree to rounding, and every grid point keeps its
    // merge in both modes.
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[static_cast<std::size_t>(j)] = j / group_size_; }
    std::vector<Eigen::Index> all_columns(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { all_columns[static_cast<std::size_t>(j)] = j; }

    for (const bool prior_groups : {false, true}) {
        da::CTRexDAControl ctrl_l2;
        ctrl_l2.da_method = da::DAMethod::BT;
        if (prior_groups) { ctrl_l2.prior_groups = {level}; }
        da::CTRexDAControl ctrl_z = ctrl_l2;
        ctrl_z.scaling_mode = tc::dn::ScalingMode::ZSCORE;

        DAProbeRun l2(X_, y_, ctrl_l2);
        DAProbeRun z(X_, y_, ctrl_z);
        l2.probe.setup_da();
        z.probe.setup_da();

        ASSERT_EQ(l2.probe.da_setup_.rho_grid_len, z.probe.da_setup_.rho_grid_len);
        EXPECT_EQ(l2.probe.da_setup_.gr_j_list, z.probe.da_setup_.gr_j_list) << "prior groups " << prior_groups;
        for (std::size_t r = 0; r < l2.probe.da_setup_.rho_grid_len; ++r) {
            EXPECT_NEAR(l2.probe.da_setup_.rho_grid[r], z.probe.da_setup_.rho_grid[r], 1e-12) << "grid point " << r;
        }

        for (const DAProbeRun* run : {&l2, &z}) {
            std::vector<std::vector<Eigen::Index>> groups;
            if (prior_groups) {
                for (Eigen::Index g = 0; g < p_ / group_size_; ++g) {
                    std::vector<Eigen::Index> cols;
                    for (Eigen::Index k = 0; k < group_size_; ++k) { cols.push_back(g * group_size_ + k); }
                    groups.push_back(cols);
                }
            } else {
                groups.push_back(all_columns);
            }
            std::vector<std::vector<hac::MergeStep>> merges;
            for (const auto& cols : groups) {
                merges.push_back(
                    hac::agglomerative_cluster(run->probe.corr_distance_matrix(cols), hac::LinkageMethod::SINGLE));
            }
            EXPECT_EQ(expect_every_grid_point_keeps_its_merge(run->probe, groups, merges),
                      run->probe.da_setup_.rho_grid_len - 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Deflation: every method divides every step of the occurrence history by
// the penalty of the last step,
//   Phi^DA_t(j) = Phi_t(j) / (2 - min |Phi_T(j) - Phi_T(k)|),  t = 1..T,
// over the comparison set of j (the window of AR1, the group mates for
// BT-style; an empty set divides by 2). One factor per variable keeps the
// increments of the history non-negative. The shares hold K = 20 votes.
// ---------------------------------------------------------------------------
TEST(CTRexDADeflation, PenaltyOfTheLastStepForEveryMethod) {
    const Eigen::Index n = 30;
    const Eigen::Index p = 4;
    const Eigen::Index T = 3;
    ct::MatrixXcd X(n, p);
    dummygen::generate_dummies(X, n, p, 5);
    const ct::VectorXcd y = X.col(0);

    // Variable 3 stays at 0.5 while its neighbor 2 rises to 0.5.
    ct::MatrixXd phi(p, T);
    phi << 0.2, 0.6, 1.0,
           0.2, 0.3, 0.4,
           0.0, 0.1, 0.5,
           0.1, 0.5, 0.5;
    const ct::VectorXd phi_last = phi.col(T - 1);

    using Sets = std::vector<std::vector<Eigen::Index>>;
    // Hand computation of the deflated history for the comparison sets.
    auto last_step = [&](const Sets& sets) {
        ct::MatrixXd out(p, T);
        for (Eigen::Index j = 0; j < p; ++j) {
            double min_diff = 0.0;  // an empty set divides by 2
            if (!sets[static_cast<std::size_t>(j)].empty()) {
                min_diff = 2.0;
                for (const auto k : sets[static_cast<std::size_t>(j)]) {
                    min_diff = std::min(min_diff, std::abs(phi_last(j) - phi_last(k)));
                }
            }
            out.row(j) = phi.row(j) / (2.0 - min_diff);
        }
        return out;
    };
    auto expect_last_step = [&](const ct::MatrixXd& deflated, const Sets& sets,
                              const std::string& what) {
        const ct::MatrixXd expected = last_step(sets);
        ASSERT_EQ(deflated.rows(), p) << what;
        ASSERT_EQ(deflated.cols(), T) << what;
        for (Eigen::Index j = 0; j < p; ++j) {
            for (Eigen::Index t = 0; t < T; ++t) {
                EXPECT_DOUBLE_EQ(deflated(j, t), expected(j, t))
                    << what << ", variable " << j << ", step " << t + 1;
            }
        }
        for (Eigen::Index t = 1; t < T; ++t) {
            EXPECT_GE((deflated.col(t) - deflated.col(t - 1)).minCoeff(), 0.0)
                << what << ": negative increment at step " << t + 1;
        }
    };

    auto control = [](da::DAMethod method) {
        da::CTRexDAControl ctrl;
        ctrl.da_method = method;
        return ctrl;
    };
    // AR1 through da_correct: the history and Phi, deflated in place. A half-width of 1 holds the direct neighbors.
    DAProbeRun ar1_run(X, y, control(da::DAMethod::AR1));
    ar1_run.probe.da_setup_.kap = 1;
    ct::MatrixXd ar1 = phi;
    ct::VectorXd ar1_Phi = phi_last;
    ar1_run.probe.da_correct(ar1, ar1_Phi, static_cast<double>(ar1_run.probe.get_K()));
    expect_last_step(ar1, {{1}, {0, 2}, {1, 3}, {2}}, "AR1");
    EXPECT_TRUE(ar1_Phi == ar1.col(T - 1));

    // The penalty of step 2 alone would give 0.5 / 1.6 for variable 3, above
    // its value 0.5 / 2 of step 3: a negative increment.
    EXPECT_DOUBLE_EQ(ar1(3, 1), 0.5 / 2.0);
    EXPECT_DOUBLE_EQ(ar1(3, 2), 0.5 / 2.0);

    // BT-style with two cut levels: the pairs {0, 1} and {2, 3}, then
    // singletons. The deflated history enters only Phi_prime, so the pin is
    // Phi and Phi_prime of each level against the hand-deflated history.
    const Eigen::Index num_dummies = 8;
    ct::VectorXd voting_grid(2);
    voting_grid << 0.5, 0.75;
    const er::ExperimentResults exp_results{phi, phi_last};
    const std::vector<std::pair<Sets, std::string>> levels = {
        {{{1}, {0}, {3}, {2}}, "BT, pair level"},
        {{{}, {}, {}, {}}, "BT, singleton level"}};
    for (std::size_t r = 0; r < levels.size(); ++r) {
        DAProbeRun run(X, y, control(da::DAMethod::BT));
        run.probe.da_setup_.use_bt_style = true;
        run.probe.da_setup_.rho_grid_len = 2;
        run.probe.da_setup_.gr_j_list = {{{1}, {}}, {{0}, {}}, {{3}, {}}, {{2}, {}}};
        run.probe.da_setup_.opt_point_bt = r;
        const auto view = run.probe.evaluate_step(exp_results, T, num_dummies, voting_grid);

        const auto& [sets, what] = levels[r];
        const ct::MatrixXd history = last_step(sets);
        expect_last_step(history, sets, what);
        const ct::VectorXd Phi = history.col(T - 1);
        const ct::VectorXd Phi_prime = fdp::compute_Phi_prime(p, T, num_dummies, history, Phi);
        ASSERT_EQ(view.Phi.size(), p) << what;
        ASSERT_EQ(view.Phi_prime.size(), p) << what;
        for (Eigen::Index j = 0; j < p; ++j) {
            EXPECT_DOUBLE_EQ(view.Phi(j), Phi(j)) << what << ", variable " << j;
            EXPECT_DOUBLE_EQ(view.Phi_prime(j), Phi_prime(j)) << what << ", variable " << j;
        }
    }
}

// A deflated share compares with every voting level as the exact quotient m / (2 K - |m - m'|) of the votes does, for
// every pair of vote counts, and a share that equals a level is not above it. At K = 20 eleven quotients equal a level,
// 18 / 36 at the level 0.5 among them. K * (m / K) lies above m = 7 at K = 25 and below m = 1 at K = 49, so a count
// that is not rounded to the nearest number fails.
TEST(CTRexDADeflation, AShareEqualToAVotingLevelIsTheLevel) {
    const Eigen::Index n = 20;
    ct::MatrixXcd X(n, 2);
    dummygen::generate_dummies(X, n, 2, 9);
    const ct::VectorXcd y = X.col(0);
    for (const auto& [K, expected_ties] : {std::pair{20, 11}, std::pair{25, 10}, std::pair{49, 19}}) {
        const int num_levels = (K + 1) / 2;
        ct::VectorXd voting_grid(num_levels);
        for (int i = 0; i < num_levels; ++i) { voting_grid(i) = (K + 2.0 * i) / (2.0 * K); }

        da::CTRexDAControl ctrl;
        ctrl.K = static_cast<std::size_t>(K);
        ctrl.da_method = da::DAMethod::AR1;
        DAProbeRun ar1(X, y, ctrl);
        ar1.probe.da_setup_.kap = 1;
        ctrl.da_method = da::DAMethod::BT;
        DAProbeRun bt(X, y, ctrl);
        bt.probe.da_setup_.use_bt_style = true;
        bt.probe.da_setup_.rho_grid_len = 1;
        bt.probe.da_setup_.gr_j_list = {{{1}}, {{0}}};

        int ties = 0;
        for (int m = 0; m <= K; ++m) {
            for (int mate = 0; mate <= K; ++mate) {
                const ct::VectorXd shares{{m / static_cast<double>(K), mate / static_cast<double>(K)}};
                ct::MatrixXd history = shares;
                ct::VectorXd of_ar1 = shares;
                ar1.probe.da_correct(history, of_ar1, K);
                const ct::VectorXd of_bt = bt.probe.evaluate_step({shares, shares}, 1, 4, voting_grid).Phi;
                for (int i = 0; i < num_levels; ++i) {
                    // m / (2 K - |m - mate|) against (K + 2 i) / (2 K), in whole numbers
                    const int difference = 2 * K * m - (K + 2 * i) * (2 * K - std::abs(m - mate));
                    const std::string where = std::to_string(m) + " and " + std::to_string(mate) + " of " +
                                              std::to_string(K) + " votes, level " + std::to_string(voting_grid(i));
                    EXPECT_EQ(of_ar1(0) > voting_grid(i), difference > 0) << "AR1, " << where;
                    EXPECT_EQ(of_bt(0) > voting_grid(i), difference > 0) << "BT, " << where;
                    if (difference == 0) {
                        ++ties;
                        EXPECT_EQ(of_ar1(0), voting_grid(i)) << "AR1, " << where;
                        EXPECT_EQ(of_bt(0), voting_grid(i)) << "BT, " << where;
                    }
                }
            }
        }
        EXPECT_EQ(ties, expected_ties) << "K = " << K;
    }
}

/** @brief Returns a chain of proper columns with the correlation rho^|i - j|. */
ct::MatrixXcd chain_of_columns(Eigen::Index n, Eigen::Index p, double rho, std::mt19937& gen) {
    rnd::Normal normal;
    ct::MatrixXcd X(n, p);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < p; ++j) {
            const ct::Scalar e = fx::draw_complex(normal, gen);
            X(i, j) = j == 0 ? e : rho * X(i, j - 1) + std::sqrt(1.0 - rho * rho) * e;
        }
    }
    return X;
}

/** @brief Returns the matrix with a random phase on every column. */
ct::MatrixXcd with_random_phases(ct::MatrixXcd X, std::mt19937& gen) {
    rnd::UniformReal phase(0.0, 6.283185);
    for (Eigen::Index j = 0; j < X.cols(); ++j) { X.col(j) *= std::polar(1.0, phase(gen)); }
    return X;
}

// A run of AR1 deflates the votes: row T of its occurrences is that of the plain run with the same dummies (SKIPL),
// each count divided by 2 K minus the distance to the nearest count in the window.
TEST(CTRexDADeflation, ARunOfAR1DeflatesTheVotesOfThePlainRun) {
    constexpr int K = 20;
    const Eigen::Index n = 60, p = 12, width = 2;
    std::mt19937 gen(3);
    const ct::MatrixXcd X = chain_of_columns(n, p, 0.9, gen);
    // Two neighbors are active, so members of one window share votes
    ct::VectorXcd y = X.col(5) + X.col(6);
    rnd::Normal normal;
    for (Eigen::Index i = 0; i < n; ++i) { y(i) += fx::draw_complex(normal, gen, 3.0); }

    auto occurrences = [&](auto ctrl, auto make_selector) {
        ctrl.K = K;
        ctrl.lloop_strategy = tc::LLoopStrategy::SKIPL;
        ctrl.max_dummy_multiplier = 2;
        ct::MatrixXcd X_run = X;
        ct::VectorXcd y_run = y;
        Eigen::Map<ct::MatrixXcd> Xm(X_run.data(), n, p);
        Eigen::Map<ct::VectorXcd> ym(y_run.data(), n);
        return make_selector(Xm, ym, ctrl).select().Phi_mat;
    };
    const ct::MatrixXd plain =
        occurrences(fx::quiet_control<tc::CTRexControl>(4),
                    [](auto& Xm, auto& ym, const auto& ctrl) { return tc::CTRexSelector(Xm, ym, 0.5, ctrl); });
    auto ar1 = fx::quiet_control<da::CTRexDAControl>(4);
    ar1.da_method = da::DAMethod::AR1;
    ar1.corr_coef = 0.1;  // half-width 2
    const ct::MatrixXd deflated = occurrences(
        ar1, [](auto& Xm, auto& ym, const auto& ctrl) { return da::CTRexDASelector(Xm, ym, 0.5, ctrl); });

    const Eigen::Index rows = std::min(plain.rows(), deflated.rows());
    ASSERT_GE(rows, 2);
    const ct::MatrixXd votes = (K * plain).array().round();
    for (Eigen::Index t = 0; t < rows; ++t) {
        for (Eigen::Index j = 0; j < p; ++j) {
            double nearest = K;
            for (Eigen::Index k = std::max<Eigen::Index>(0, j - width); k <= std::min(p - 1, j + width); ++k) {
                if (k != j) { nearest = std::min(nearest, std::abs(votes(t, j) - votes(t, k))); }
            }
            EXPECT_EQ(deflated(t, j), votes(t, j) / (2.0 * K - nearest)) << "T = " << t + 1 << ", variable " << j;
        }
    }
    EXPECT_GT((plain.topRows(rows) - deflated.topRows(rows)).maxCoeff(), 0.0) << "the votes are deflated";
}

// ---------------------------------------------------------------------------
// AR1 window and coefficient inputs.
// ---------------------------------------------------------------------------

// The window of AR1 holds a neighbor for every coefficient and threshold, so its comparison set is empty for one
// column alone. Definition 1 of the T-Rex+DA paper gives an empty set the factor 1/2, in AR1 as in BT.
TEST(CTRexDAWindow, OnlyOneColumnHasAnEmptyWindowAndItsVotesAreHalved) {
    const double tiny = std::numeric_limits<double>::min(), below_one = std::nextafter(1.0, 0.0);
    for (const double coefficient : {0.0, tiny, 1e-9, 0.5, below_one, 1.0}) {
        for (const double rho_thresh : {0.0, tiny, 0.02, 0.999, below_one}) {
            for (const std::size_t p : {std::size_t{1}, std::size_t{2}, std::size_t{500}}) {
                const std::size_t width = da::ar1_half_width(coefficient, rho_thresh, p);
                EXPECT_GE(width, 1U) << coefficient << ", " << rho_thresh << ", p = " << p;
                EXPECT_LE(width, p) << coefficient << ", " << rho_thresh << ", p = " << p;
            }
        }
    }

    ct::MatrixXcd X(20, 1);
    dummygen::generate_dummies(X, 20, 1, 9);
    da::CTRexDAControl ctrl;
    ctrl.da_method = da::DAMethod::AR1;
    DAProbeRun run(X, X.col(0), ctrl);
    run.probe.setup_da();
    ASSERT_EQ(run.probe.da_setup_.kap, 1U);
    ct::MatrixXd history{{0.25, 0.75, 1.0}};
    ct::VectorXd Phi = history.col(2);
    run.probe.da_correct(history, Phi, 20.0);
    EXPECT_EQ(history, (ct::MatrixXd{{0.125, 0.375, 0.5}}));
    EXPECT_EQ(Phi(0), 0.5);
}

// The estimate, the window and the run of AR1 are the same for a design and for the design with a random phase on every
// column, with more columns than rows and with fewer. The coherence of neighbors is 0.5, which gives the half-width 6.
TEST(CTRexDAWindow, AR1DoesNotDependOnThePhasesOfTheColumns) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{100, 200}, {150, 100}}) {
        const std::string where = "n = " + std::to_string(n) + ", p = " + std::to_string(p);
        std::mt19937 gen(5);
        const ct::MatrixXcd X = chain_of_columns(n, p, 0.5, gen);
        const ct::MatrixXcd turned = with_random_phases(X, gen);
        ct::VectorXcd y = X.col(p / 4) + X.col(3 * p / 4);
        rnd::Normal normal;
        for (Eigen::Index i = 0; i < n; ++i) { y(i) += fx::draw_complex(normal, gen); }

        da::CTRexDAControl ctrl;
        ctrl.da_method = da::DAMethod::AR1;
        DAProbeRun of_drawn(X, y, ctrl), of_turned(turned, y, ctrl);
        const tc::CTRexResult drawn_result = of_drawn.probe.select(), turned_result = of_turned.probe.select();
        EXPECT_NEAR(of_drawn.probe.da_setup_.corr_coef_used, 0.5, 0.05) << where;
        EXPECT_NEAR(of_turned.probe.da_setup_.corr_coef_used, of_drawn.probe.da_setup_.corr_coef_used, 1e-12) << where;
        EXPECT_EQ(of_drawn.probe.da_setup_.kap, 6U) << where;
        EXPECT_EQ(of_turned.probe.da_setup_.kap, 6U) << where;
        EXPECT_FALSE(drawn_result.selected_indices.empty()) << where;
        EXPECT_EQ(turned_result.selected_indices, drawn_result.selected_indices) << where;
        EXPECT_EQ(turned_result.Phi_mat, drawn_result.Phi_mat) << where;
    }
}

TEST(CTRexDAWindow, AR1HalfWidthFormulaLimitsAndRejections) {
    const std::size_t p = 40;

    // ceil(log(0.02) / log(0.5)) = 6, ceil(log(0.5) / log(0.7)) = 2
    EXPECT_EQ(da::ar1_half_width(0.5, 0.02, p), 6U);
    EXPECT_EQ(da::ar1_half_width(-0.5, 0.02, p), 6U);
    EXPECT_EQ(da::ar1_half_width(0.7, 0.5, p), 2U);

    // Limits: at least 1, at most p
    EXPECT_EQ(da::ar1_half_width(0.0, 0.02, p), 1U);
    EXPECT_EQ(da::ar1_half_width(1e-300, 0.999, p), 1U);
    EXPECT_EQ(da::ar1_half_width(0.5, 0.0, p), p);
    EXPECT_EQ(da::ar1_half_width(1.0, 0.02, p), p);
    EXPECT_EQ(da::ar1_half_width(-3.0, 0.02, p), p);
    EXPECT_EQ(da::ar1_half_width(0.999999, 0.02, p), p);

    // Rejected: a threshold outside [0, 1) and inputs that are not numbers
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(da::ar1_half_width(0.5, 1.0, p), std::invalid_argument);
    EXPECT_THROW(da::ar1_half_width(0.5, -0.1, p), std::invalid_argument);
    EXPECT_THROW(da::ar1_half_width(0.5, nan, p), std::invalid_argument);
    EXPECT_THROW(da::ar1_half_width(nan, 0.02, p), std::invalid_argument);

    // A correlation coefficient lies in [-1, 1]; the sentinel is none.
    for (const double usable : {-1.0, -0.5, 0.0, 1.0}) {
        EXPECT_TRUE(da::is_corr_coef(usable)) << usable;
    }
    for (const double unusable : {-1.5, 1.0000001, tc::AUTO_ESTIMATE_CORRELATION, nan}) {
        EXPECT_FALSE(da::is_corr_coef(unusable)) << unusable;
    }
}

TEST(CTRexDASetup, AR1WindowFollowsCoefficientMagnitude) {
    const Eigen::Index n = 30;
    const Eigen::Index p = 40;
    ct::MatrixXcd X(n, p);
    dummygen::generate_dummies(X, n, p, 6);
    const ct::VectorXcd y = X.col(0);

    auto setup = [&](double corr_coef, double rho_thresh) {
        da::CTRexDAControl ctrl;
        ctrl.da_method = da::DAMethod::AR1;
        ctrl.corr_coef = corr_coef;
        ctrl.rho_thresh_da = rho_thresh;
        DAProbeRun run(X, y, ctrl);
        run.probe.setup_da();
        return std::pair{run.probe.da_setup_.kap, run.probe.da_setup_.corr_coef_used};
    };
    const auto full = static_cast<std::size_t>(p);

    // ceil(log(0.02) / log(0.5)) = ceil(5.64) = 6
    EXPECT_EQ(setup(0.5, 0.02).first, 6U);
    const auto [kap_negative, corr_negative] = setup(-0.5, 0.02);
    EXPECT_EQ(kap_negative, 6U) << "A negative coefficient gives the window of its magnitude.";
    EXPECT_EQ(corr_negative, -0.5) << "The coefficient is kept as supplied.";

    EXPECT_EQ(setup(0.0, 0.02).first, 1U);         // minimal window
    EXPECT_EQ(setup(0.5, 0.0).first, full);        // every lag reaches the threshold
    EXPECT_EQ(setup(1.0, 0.02).first, full);       // perfect correlation
    EXPECT_EQ(setup(-1.0, 0.02).first, full);
    EXPECT_EQ(setup(0.999999, 0.02).first, full);  // wider than the design
    EXPECT_GE(setup(0.5, 0.999).first, 1U);        // never an empty window
}

TEST(CTRexDASetup, UnusableCoefficientIsEstimated) {
    const Eigen::Index n = 40;
    const Eigen::Index p = 30;
    ct::MatrixXcd X(n, p);
    dummygen::generate_dummies(X, n, p, 7);
    const ct::VectorXcd y = X.col(0);

    auto coefficient = [&](double corr_coef, std::string& warning) {
        da::CTRexDAControl ctrl;
        ctrl.da_method = da::DAMethod::AR1;
        ctrl.corr_coef = corr_coef;
        DAProbeRun run(X, y, ctrl);
        testing::internal::CaptureStderr();
        run.probe.setup_da();
        warning = testing::internal::GetCapturedStderr();
        return run.probe.da_setup_.corr_coef_used;
    };

    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::string warning;
    const double estimated = coefficient(tc::AUTO_ESTIMATE_CORRELATION, warning);
    EXPECT_TRUE(warning.empty()) << "The sentinel requests the estimate silently.";

    for (const double unusable : {-1.5, 1.5, -2.5, nan}) {
        EXPECT_DOUBLE_EQ(coefficient(unusable, warning), estimated) << unusable;
        EXPECT_NE(warning.find("corr_coef"), std::string::npos) << unusable;
        EXPECT_EQ(std::count(warning.begin(), warning.end(), '\n'), 1) << unusable << ": one warning";
    }

    for (const double usable : {-1.0, -0.5, 0.0, 1.0}) {
        EXPECT_DOUBLE_EQ(coefficient(usable, warning), usable) << usable;
        EXPECT_TRUE(warning.empty()) << usable;
    }
}

TEST_F(CTRexDATest, ResultReportsTheCoefficientAsSupplied) {
    auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
    ctrl.K = 20;
    ctrl.da_method = da::DAMethod::AR1;
    ctrl.corr_coef = -0.5;

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
    selector.select();
    EXPECT_EQ(selector.get_result().corr_coef_used, -0.5);
}

TEST_F(CTRexDATest, ValidationOfTheCorrelationThreshold) {
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    auto construct = [&](da::DAMethod method, double rho_thresh) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.da_method = method;
        ctrl.rho_thresh_da = rho_thresh;
        const da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
    };

    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto method : {da::DAMethod::AR1, da::DAMethod::BT, da::DAMethod::NN}) {
        EXPECT_THROW(construct(method, nan), std::invalid_argument) << static_cast<int>(method);
        EXPECT_THROW(construct(method, -0.1), std::invalid_argument) << static_cast<int>(method);
        EXPECT_THROW(construct(method, 1.5), std::invalid_argument) << static_cast<int>(method);
        EXPECT_NO_THROW(construct(method, 0.0)) << static_cast<int>(method);
    }

    // AR1: a threshold of 1 leaves no neighbor in the window. The other methods do not read it and keep [0, 1].
    EXPECT_THROW(construct(da::DAMethod::AR1, 1.0), std::invalid_argument);
    EXPECT_NO_THROW(construct(da::DAMethod::AR1, 0.999));
    EXPECT_NO_THROW(construct(da::DAMethod::BT, 1.0));
    EXPECT_NO_THROW(construct(da::DAMethod::NN, 1.0));
    try {
        construct(da::DAMethod::AR1, 1.0);
        FAIL() << "AR1 accepted rho_thresh_da = 1.";
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        EXPECT_NE(text.find("CTRexDASelector: rho_thresh_da"), std::string::npos) << text;
        EXPECT_NE(text.find("Got: 1"), std::string::npos) << text;
    }
}

// ---------------------------------------------------------------------------
// BT-style selection on hand-set accumulators (one matrix per rho level, one
// row per T step; with T_stop = 3 the rows 0 and 1 are read, the last row is
// dropped). The largest count among the feasible cells (T, v, rho) wins; a tie
// goes to the highest v, then the highest rho, then the latest T.
// ---------------------------------------------------------------------------
class CTRexDASelection : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 20;
    static constexpr Eigen::Index p_ = 3;
    static constexpr Eigen::Index T_stop_ = 3;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;
    ct::VectorXd voting_grid_;

    void SetUp() override {
        X_.resize(n_, p_);
        dummygen::generate_dummies(X_, n_, p_, 8);
        y_ = X_.col(0);
        voting_grid_.resize(2);
        voting_grid_ << 0.5, 0.75;
    }

    /** @brief Returns the matrix with the given rows. */
    static ct::MatrixXd rows(std::initializer_list<std::initializer_list<double>> values) {
        ct::MatrixXd out(static_cast<Eigen::Index>(values.size()),
                         static_cast<Eigen::Index>(values.begin()->size()));
        Eigen::Index i = 0;
        for (const auto& row : values) {
            Eigen::Index j = 0;
            for (const double value : row) { out(i, j++) = value; }
            ++i;
        }
        return out;
    }

    /** @brief Returns the selection of a probe whose two rho levels (0.4, 0.9)
     *  carry the given accumulators (target FDR 0.2). */
    DASetupProbe::BTSelection select(const std::vector<ct::MatrixXd>& phi,
                                      const std::vector<ct::MatrixXd>& fdp) const {
        da::CTRexDAControl ctrl;
        ctrl.da_method = da::DAMethod::BT;
        DAProbeRun run(X_, y_, ctrl);
        run.probe.da_setup_.use_bt_style = true;
        run.probe.da_setup_.rho_grid = ct::VectorXd{{0.4, 0.9}};
        run.probe.da_setup_.rho_grid_len = 2;
        run.probe.da_setup_.opt_point_bt = 1;
        run.probe.phi_acc_bt_ = phi;
        run.probe.fdp_acc_bt_ = fdp;
        return run.probe.select_variables_bt(voting_grid_, T_stop_);
    }
};

TEST_F(CTRexDASelection, LargestCountAmongTheFeasibleCellsOnly) {
    // Count 2 at v = 0.5 in every read row; at rho = 0.9, T row 1 also counts
    // 2 at v = 0.75, but that cell is above the target. The dropped last row
    // counts 3 everywhere at an estimate of 0 and must not be read.
    const std::vector<ct::MatrixXd> phi = {
        rows({{0.8, 0.6, 0.1}, {0.8, 0.6, 0.1}, {1.0, 1.0, 1.0}}),
        rows({{0.8, 0.6, 0.1}, {0.9, 0.8, 0.1}, {1.0, 1.0, 1.0}})};
    const std::vector<ct::MatrixXd> fdp = {
        rows({{0.1, 0.1}, {0.1, 0.1}, {0.0, 0.0}}),
        rows({{0.1, 0.1}, {0.1, 0.5}, {0.0, 0.0}})};

    const auto sel = select(phi, fdp);
    EXPECT_DOUBLE_EQ(sel.v_thresh, 0.5) << "The infeasible cell with the same count won.";
    EXPECT_DOUBLE_EQ(sel.rho_thresh, 0.9);
    EXPECT_EQ(sel.rho_index, 1);
    EXPECT_EQ(sel.selected_var, (ct::VectorXi(3) << 1, 1, 0).finished());
    ASSERT_EQ(sel.R_array_bt.size(), 2U);
    EXPECT_EQ(sel.R_array_bt[1].rows(), 2) << "The last T row is dropped.";
    EXPECT_DOUBLE_EQ(sel.R_array_bt[1](1, 1), 2.0);
}

TEST_F(CTRexDASelection, TieGoesToTheHighestVotingLevelThenRhoThenT) {
    const ct::MatrixXd low = rows({{0.1, 0.1, 0.1}, {0.1, 0.1, 0.1}, {0.1, 0.1, 0.1}});
    const ct::MatrixXd feasible = rows({{0.1, 0.1}, {0.1, 0.1}, {0.9, 0.9}});
    const std::vector<ct::MatrixXd> fdp = {feasible, feasible};

    // Count 2 at v = 0.75 only at (rho 0.4, T row 0); count 2 at v = 0.5 at
    // later rho and T as well: the voting level decides first.
    auto sel = select({rows({{0.8, 0.8, 0.1}, {0.6, 0.6, 0.1}, {0.1, 0.1, 0.1}}),
                       rows({{0.6, 0.6, 0.1}, {0.6, 0.6, 0.1}, {0.1, 0.1, 0.1}})}, fdp);
    EXPECT_DOUBLE_EQ(sel.v_thresh, 0.75);
    EXPECT_DOUBLE_EQ(sel.rho_thresh, 0.4);

    // Count 2 at v = 0.5 at (rho 0.4, T row 1) and (rho 0.9, T row 0): rho
    // decides before T.
    sel = select({rows({{0.6, 0.1, 0.1}, {0.6, 0.6, 0.1}, {0.1, 0.1, 0.1}}),
                  rows({{0.6, 0.1, 0.6}, {0.6, 0.1, 0.1}, {0.1, 0.1, 0.1}})}, fdp);
    EXPECT_DOUBLE_EQ(sel.v_thresh, 0.5);
    EXPECT_DOUBLE_EQ(sel.rho_thresh, 0.9);
    EXPECT_EQ(sel.selected_var, (ct::VectorXi(3) << 1, 0, 1).finished());

    // Count 2 at v = 0.5 in T rows 0 and 1 of rho 0.4: the latest T.
    sel = select({rows({{0.6, 0.6, 0.1}, {0.6, 0.1, 0.6}, {0.1, 0.1, 0.1}}), low}, fdp);
    EXPECT_DOUBLE_EQ(sel.v_thresh, 0.5);
    EXPECT_DOUBLE_EQ(sel.rho_thresh, 0.4);
    EXPECT_EQ(sel.selected_var, (ct::VectorXi(3) << 1, 0, 1).finished());
}

TEST_F(CTRexDASelection, NoFeasibleCellGivesAnEmptySelectionAtThresholdOne) {
    const ct::MatrixXd high = rows({{0.8, 0.6, 0.1}, {0.9, 0.8, 0.1}, {1.0, 1.0, 1.0}});
    const ct::MatrixXd infeasible = rows({{0.3, 0.3}, {0.3, 0.3}, {0.0, 0.0}});

    const auto sel = select({high, high}, {infeasible, infeasible});
    EXPECT_EQ(sel.selected_var, ct::VectorXi::Zero(3));
    EXPECT_EQ(sel.v_thresh, 1.0) << "The core reports exactly 1 without a feasible cell.";
    EXPECT_EQ(sel.rho_thresh, da::NO_RHO_THRESH) << "No cell of the grid is selected.";
    EXPECT_EQ(sel.T_star, 0u);
    EXPECT_EQ(sel.rho_index, -1);
}

// NN with one grid point (rho = 0, all pairs neighbors) where no cell is feasible by construction:
// y = 3 x_0 + 0.01 e, e orthogonal to every column of X, so after x_0 only a dummy can enter. At T = 1,
// Phi(0) = 1 and every other Phi = 0: the deflated Phi(0) = 1 counts at every voting level, and its FDP
// estimate (p - 1) / L = 19 / 60 exceeds the target.
TEST(CTRexDANoFeasibleCell, NNWithOneGridPointReportsThresholdOne) {
    const Eigen::Index n = 50;
    const Eigen::Index p = 20;
    ct::MatrixXcd X(n, p);
    ct::MatrixXcd noise(n, 1);
    dummygen::generate_dummies(X, n, p, 105);
    dummygen::generate_dummies(noise, n, 1, 205);
    const ct::VectorXcd e = noise.col(0);
    const ct::VectorXcd e_perp = e - X * X.householderQr().solve(e);
    ct::VectorXcd y = 3.0 * X.col(0) + 0.01 * e_perp;

    const double tFDR = 0.1;
    auto ctrl = fx::quiet_control<da::CTRexDAControl>(5);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 3;
    ctrl.da_method = da::DAMethod::NN;
    ctrl.hc_grid_length = 1;

    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n);
    da::CTRexDASelector selector(Xm, ym, tFDR, ctrl);
    selector.select();
    const auto& res = selector.get_result();

    // The branch is reached: every cell selects and lies above the target.
    ASSERT_EQ(res.rho_grid.size(), 1);
    ASSERT_EQ(res.FDP_hat_array_bt.size(), 1U);
    ASSERT_EQ(res.R_array_bt.size(), 1U);
    ASSERT_TRUE((res.FDP_hat_array_bt[0].array() > tFDR).all());
    ASSERT_GE(res.R_array_bt[0].minCoeff(), 1.0);

    EXPECT_EQ(res.selected_var.sum(), 0);
    EXPECT_EQ(res.v_thresh, 1.0);
    EXPECT_EQ(res.T_star, 0u);
    EXPECT_EQ(res.rho_thresh, da::NO_RHO_THRESH) << "No cell of the grid is selected.";
    EXPECT_EQ(selector.get_rho_thresh(), da::NO_RHO_THRESH);
    EXPECT_EQ(res.R_mat, res.R_array_bt[0]) << "R_mat holds the counts at the 75% point, here the one point.";
}

// ---------------------------------------------------------------------------
// NN neighbors.
// ---------------------------------------------------------------------------
// NN takes its neighbors from the coherence of the columns of the working design, as BT and PRIOR_GROUPS
// cluster. A common offset makes the columns coherent (about 0.5). Under centering the working design does
// not hold it, and the neighbors are those of the data without the offset.
TEST(CTRexDASetup, NNNeighborsFollowTheWorkingDesign) {
    const Eigen::Index n = 40;
    const Eigen::Index p = 12;
    ct::MatrixXcd X_plain(n, p);
    dummygen::generate_dummies(X_plain, n, p, 9);
    ct::MatrixXcd X_offset = X_plain;
    X_offset.array() += ct::Scalar(0.8, 0.6);
    const ct::VectorXcd y = X_plain.col(0);

    using Lists = std::vector<std::vector<std::vector<Eigen::Index>>>;
    auto neighbors = [&](const ct::MatrixXcd& X, bool center) {
        da::CTRexDAControl ctrl;
        ctrl.da_method = da::DAMethod::NN;
        ctrl.center = center;
        DAProbeRun run(X, y, ctrl);
        run.probe.setup_da();

        // Each set holds exactly the k != j with rho_r <= |rho_jk| = 1 - d_jk.
        const ct::MatrixXd dist = run.probe.corr_distance_matrix();
        const auto& lists = run.probe.da_setup_.gr_j_list;
        for (Eigen::Index j = 0; j < p; ++j) {
            for (std::size_t r = 0; r < run.probe.da_setup_.rho_grid_len; ++r) {
                std::vector<Eigen::Index> expected;
                for (Eigen::Index k = 0; k < p; ++k) {
                    if (k != j && run.probe.da_setup_.rho_grid[r] <= 1.0 - dist(j, k)) { expected.push_back(k); }
                }
                auto actual = lists[static_cast<std::size_t>(j)][r];
                std::sort(actual.begin(), actual.end());
                EXPECT_EQ(actual, expected) << "center " << center << ", variable " << j << ", level " << r;
            }
        }
        return Lists(lists);
    };

    const Lists lists_offset = neighbors(X_offset, false);
    const Lists lists_centered = neighbors(X_offset, true);
    const Lists lists_plain = neighbors(X_plain, true);
    EXPECT_EQ(lists_centered, lists_plain) << "Under centering an offset of the columns changes the NN neighbors.";

    // The offset that stays in the columns gives every variable neighbors above the first level. The centered
    // columns are independent draws, and some variable has none there.
    bool one_without = false;
    for (Eigen::Index j = 0; j < p; ++j) {
        EXPECT_FALSE(lists_offset[static_cast<std::size_t>(j)][2].empty()) << "variable " << j;
        one_without = one_without || lists_centered[static_cast<std::size_t>(j)][2].empty();
    }
    EXPECT_TRUE(one_without) << "The centered columns keep the neighbors of the offset.";
}

// BT and PRIOR_GROUPS cluster the columns of the working design: under centering a common offset of the
// columns changes neither the grid nor the neighbors. Without centering it moves the whole grid up.
TEST(CTRexDASetup, TheTreesFollowTheWorkingDesign) {
    const Eigen::Index n = 40;
    const Eigen::Index p = 12;
    ct::MatrixXcd X_plain(n, p);
    dummygen::generate_dummies(X_plain, n, p, 9);
    ct::MatrixXcd X_offset = X_plain;
    X_offset.array() += ct::Scalar(0.8, 0.6);
    const ct::VectorXcd y = X_plain.col(0);

    for (const bool prior_groups : {false, true}) {
        da::CTRexDAControl ctrl;
        ctrl.da_method = da::DAMethod::BT;
        if (prior_groups) { ctrl.prior_groups = {{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}}; }
        DAProbeRun offset(X_offset, y, ctrl);
        ctrl.center = true;
        DAProbeRun centered(X_offset, y, ctrl);
        DAProbeRun plain(X_plain, y, ctrl);
        for (DAProbeRun* run : {&offset, &centered, &plain}) { run->probe.setup_da(); }

        const da::DASetupResult& of_centered = centered.probe.da_setup_;
        const da::DASetupResult& of_plain = plain.probe.da_setup_;
        EXPECT_EQ(of_centered.gr_j_list, of_plain.gr_j_list) << "prior groups " << prior_groups;
        ASSERT_EQ(of_centered.rho_grid_len, of_plain.rho_grid_len);
        for (std::size_t r = 0; r < of_plain.rho_grid_len; ++r) {
            EXPECT_NEAR(of_centered.rho_grid[r], of_plain.rho_grid[r], 1e-12) << "grid point " << r;
        }
        EXPECT_GT(offset.probe.da_setup_.rho_grid[0], of_centered.rho_grid[0] + 0.1);
    }
}

// The coherence does not depend on the scale of a column, so a column in other units keeps its neighbors
// under BT, NN and PRIOR_GROUPS. Its small norm is no reason to refuse the design.
TEST(CTRexDASetup, AColumnInOtherUnitsKeepsItsNeighbors) {
    const Eigen::Index n = 40;
    const Eigen::Index p = 12;
    ct::MatrixXcd X_plain(n, p);
    dummygen::generate_dummies(X_plain, n, p, 9);
    ct::MatrixXcd X_units = X_plain;
    X_units.col(3) *= 1e-8;
    const ct::VectorXcd y = X_plain.col(0);

    for (const int method : {0, 1, 2}) {
        da::CTRexDAControl ctrl;
        ctrl.da_method = method == 1 ? da::DAMethod::NN : da::DAMethod::BT;
        if (method == 2) { ctrl.prior_groups = {{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}}; }
        DAProbeRun units(X_units, y, ctrl);
        DAProbeRun plain(X_plain, y, ctrl);
        ASSERT_NO_THROW(units.probe.setup_da()) << "method " << method;
        plain.probe.setup_da();
        EXPECT_EQ(units.probe.da_setup_.gr_j_list, plain.probe.da_setup_.gr_j_list) << "method " << method;
    }

    // Where the selector leaves the scaling to the caller, that column lies below the floor of the correlation,
    // as the residue of a centered constant column does. It is refused with its number.
    ctrex::utils::logging::ScopedWarningCollector collector;
    for (const auto method : {da::DAMethod::BT, da::DAMethod::NN}) {
        da::CTRexDAControl ctrl;
        ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
        ctrl.da_method = method;
        DAProbeRun units(X_units, y, ctrl);
        try {
            units.probe.setup_da();
            ADD_FAILURE() << "method " << static_cast<int>(method) << " accepts the column";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("column 3 (0-based) has a variance that is not finite or at most "
                                                 "1e-12 times the largest one"),
                      std::string::npos)
                << e.what();
        }
    }
}

// PRIOR_GROUPS clusters inside each group. The refusal of a column below the floor of the correlation names its number
// in X there as well, which the user drops, and not its place in the group.
TEST(CTRexDASetup, ARefusedColumnOfAPriorGroupIsNamedByItsNumberInX) {
    ctrex::utils::logging::ScopedWarningCollector collector;
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{12, 20}, {40, 20}}) {
        for (const bool real_valued : {false, true}) {
            ct::MatrixXcd X_plain(n, p);
            dummygen::generate_dummies(X_plain, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 9);
            if (real_valued) { X_plain = X_plain.real().cast<ct::Scalar>().eval(); }
            const ct::VectorXcd y = X_plain.col(0);

            std::vector<Eigen::Index> blocks, alternating;
            for (Eigen::Index j = 0; j < p; ++j) {
                blocks.push_back(j < 11 ? 0 : 1);
                alternating.push_back(j % 3);
            }
            for (const auto& level : {blocks, alternating}) {
                for (const Eigen::Index small : {Eigen::Index{4}, Eigen::Index{13}}) {
                    ct::MatrixXcd X = X_plain;
                    X.col(small) *= 1e-8;
                    da::CTRexDAControl ctrl;
                    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
                    ctrl.prior_groups = {level};
                    DAProbeRun run(X, y, ctrl);
                    std::string text = "(no refusal)";
                    try { run.probe.setup_da(); } catch (const std::invalid_argument& e) { text = e.what(); }
                    const std::string start = "complex_corr: column " + std::to_string(small) + " (0-based) has a ";
                    EXPECT_EQ(text.rfind(start, 0), 0U)
                        << text << " n = " << n << (real_valued ? ", real" : ", complex");
                }
            }
        }
    }
}

// The distance that the grouping reads is the coherence distance of the working design: of the columns as
// given without centering, of the centered columns with it, in each of the three scaling modes.
TEST(CTRexDASetup, TheCorrDistanceIsThatOfTheWorkingDesign) {
    const Eigen::Index n = 40;
    const Eigen::Index p = 12;
    ct::MatrixXcd X(n, p);
    dummygen::generate_dummies(X, n, p, 9);
    X.array() += ct::Scalar(0.8, 0.6);
    for (Eigen::Index j = 0; j < p; ++j) { X.col(j) *= static_cast<double>(j + 1); }
    const ct::VectorXcd y = X.col(0);

    for (const bool center : {false, true}) {
        ct::MatrixXcd working = X;
        if (center) {
            for (Eigen::Index j = 0; j < p; ++j) { working.col(j).array() -= working.col(j).mean(); }
        }
        ct::MatrixXd expected(p, p);
        for (Eigen::Index j = 0; j < p; ++j) {
            for (Eigen::Index k = 0; k < p; ++k) {
                const double abs_corr =
                    std::abs(working.col(j).dot(working.col(k))) / (working.col(j).norm() * working.col(k).norm());
                expected(j, k) = j == k ? 0.0 : 1.0 - abs_corr;
            }
        }
        for (const auto scaling :
             {tc::dn::ScalingMode::L2, tc::dn::ScalingMode::ZSCORE, tc::dn::ScalingMode::NONE}) {
            da::CTRexDAControl ctrl;
            ctrl.da_method = da::DAMethod::NN;
            ctrl.center = center;
            ctrl.scaling_mode = scaling;
            DAProbeRun run(X, y, ctrl);
            const ct::MatrixXd dist = run.probe.corr_distance_matrix();
            EXPECT_LT((dist - expected).cwiseAbs().maxCoeff(), 1e-12) << "center " << center;

            // A subset has the distances of its columns in the whole matrix
            const std::vector<Eigen::Index> cols{7, 2, 10};
            const ct::MatrixXd sub = run.probe.corr_distance_matrix(cols);
            for (Eigen::Index a = 0; a < 3; ++a) {
                for (Eigen::Index b = 0; b < 3; ++b) {
                    const double whole = expected(cols[static_cast<std::size_t>(a)], cols[static_cast<std::size_t>(b)]);
                    EXPECT_NEAR(sub(a, b), whole, 1e-12) << "center " << center;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Construction checks of the grid methods: hc_grid_length in [2, p] for BT and
// PRIOR_GROUPS and in [1, p] for NN (0 means min(20, p)); BT needs at least 2 columns.
// ---------------------------------------------------------------------------
TEST_F(CTRexDATest, GridLengthLiesInItsRange) {
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[j] = j / group_size_; }
    auto control = [&](da::DAMethod method, std::size_t grid_length) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.da_method = method;
        ctrl.hc_grid_length = grid_length;
        if (method == da::DAMethod::PRIOR_GROUPS) { ctrl.prior_groups = {level}; }
        return ctrl;
    };
    auto construct = [&](da::DAMethod method, std::size_t grid_length) {
        const da::CTRexDASelector selector(Xm, ym, 0.2, control(method, grid_length));
    };

    const auto p = static_cast<std::size_t>(p_);
    for (const auto method : {da::DAMethod::BT, da::DAMethod::NN, da::DAMethod::PRIOR_GROUPS}) {
        EXPECT_THROW(construct(method, p + 1), std::invalid_argument) << static_cast<int>(method);
        EXPECT_THROW(construct(method, std::numeric_limits<std::size_t>::max()), std::invalid_argument)
            << static_cast<int>(method);
        EXPECT_NO_THROW(construct(method, p)) << static_cast<int>(method);
        EXPECT_NO_THROW(construct(method, 2)) << static_cast<int>(method);
        EXPECT_NO_THROW(construct(method, 0)) << static_cast<int>(method);
    }
    EXPECT_NO_THROW(construct(da::DAMethod::NN, 1));
    // AR1 does not use the grid.
    EXPECT_NO_THROW(construct(da::DAMethod::AR1, 1));
    EXPECT_NO_THROW(construct(da::DAMethod::AR1, p + 1));

    for (const auto& [method, shortest] : {std::pair{da::DAMethod::NN, "1"}, std::pair{da::DAMethod::BT, "2"},
                                           std::pair{da::DAMethod::PRIOR_GROUPS, "2"}}) {
        try {
            construct(method, p + 1);
            ADD_FAILURE() << static_cast<int>(method) << " accepted hc_grid_length = p + 1.";
        } catch (const std::invalid_argument& error) {
            EXPECT_EQ(error.what(), std::string("CTRexDASelector: hc_grid_length must be in [") + shortest +
                                        ", p], or 0 for min(20, p). Got: hc_grid_length = 41, p = 40");
        }
    }

    // NN builds the grid it is given: 0 resolves to min(20, p), p is the longest grid.
    for (const auto& [grid_length, expected] : {std::pair<std::size_t, std::size_t>{0, 20}, {p, p}}) {
        DAProbeRun run(X_, y_, control(da::DAMethod::NN, grid_length));
        run.probe.setup_da();
        EXPECT_EQ(run.probe.da_setup_.rho_grid_len, expected) << "hc_grid_length = " << grid_length;
    }
}

// One point of BT and PRIOR_GROUPS is rho = 1, where a variable has a neighbor in a proportional column alone, so
// nothing else can be selected: the constructor refuses it before X is touched. PRIOR_GROUPS is refused under every
// method that the prior groups replace, and for one column as well, which 0 leaves to run.
TEST_F(CTRexDATest, AGridOfOnePointIsRefusedForTheClusteredMethods) {
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[static_cast<std::size_t>(j)] = j / group_size_; }
    const auto text_of = [](const std::string& method, const std::string& advice) {
        return "CTRexDASelector: hc_grid_length = 1 leaves da_method = " + method + " the one threshold rho = 1, where "
               "only proportional columns are neighbors. The votes of every other variable are halved there, so it can "
               "never be selected. " + advice;
    };
    const ct::MatrixXcd before = X_;
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    for (const auto method : {da::DAMethod::BT, da::DAMethod::AR1, da::DAMethod::NN, da::DAMethod::PRIOR_GROUPS}) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.da_method = method;
        ctrl.hc_grid_length = 1;
        if (method != da::DAMethod::BT) { ctrl.prior_groups = {level}; }
        try {
            const da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
            ADD_FAILURE() << static_cast<int>(method) << " was accepted.";
        } catch (const std::invalid_argument& error) {
            EXPECT_EQ(error.what(), text_of(method == da::DAMethod::BT ? "BT" : "PRIOR_GROUPS",
                                            "Use at least 2, or 0 for min(20, p)."));
        }
        EXPECT_EQ(X_, before) << static_cast<int>(method);
    }

    Eigen::Map<ct::MatrixXcd> one_column(X_.data(), n_, 1);
    auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
    ctrl.prior_groups = {{0}};
    ctrl.hc_grid_length = 1;
    try {
        const da::CTRexDASelector selector(one_column, ym, 0.2, ctrl);
        ADD_FAILURE() << "One column was accepted with one point.";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(error.what(), text_of("PRIOR_GROUPS", "One column alone runs with 0 only."));
    }
    ctrl.hc_grid_length = 0;
    EXPECT_NO_THROW(da::CTRexDASelector(one_column, ym, 0.2, ctrl));
}

// Prior groups without two columns in a group leave no neighbor to anyone: select() names the reason once, runs and
// selects nothing. The groups are those of all levels together. One pair is enough for the grid, and nothing is said.
TEST(CTRexDASetup, PriorGroupsWithoutAPairAreNamedInAWarning) {
    using Levels = std::vector<std::vector<Eigen::Index>>;
    const std::string start = "CTRexDASelector: da_method = PRIOR_GROUPS: no group of prior_groups holds two columns";
    const std::string tail = ". The one threshold is rho = 1, where no variable has a neighbor and the votes of each "
                             "are halved, so nothing is selected.";
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{20, 30}, {60, 12}}) {
        for (const bool real_valued : {false, true}) {
            const std::string where = "n = " + std::to_string(n) + ", p = " + std::to_string(p) +
                                      (real_valued ? ", real" : ", complex");
            ct::MatrixXcd X(n, p), noise(n, 1);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 41);
            dummygen::generate_dummies(noise, static_cast<std::size_t>(n), 1, 42);
            if (real_valued) {
                X = X.real().cast<ct::Scalar>().eval();
                noise = noise.real().cast<ct::Scalar>().eval();
            }
            const ct::VectorXcd y = 3.0 * X.col(1) + noise.col(0);

            std::vector<Eigen::Index> alone(static_cast<std::size_t>(p)), rows, columns, pair;
            for (Eigen::Index j = 0; j < p; ++j) {
                alone[static_cast<std::size_t>(j)] = j;
                rows.push_back(j / 5);
                columns.push_back(j % 5);
            }
            pair = alone;
            pair[1] = 0;
            const auto run = [&](const Levels& prior_groups) {
                auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
                ctrl.K = 10;
                ctrl.max_dummy_multiplier = 2;
                ctrl.prior_groups = prior_groups;
                ct::MatrixXcd X_run = X;
                ct::VectorXcd y_run = y;
                Eigen::Map<ct::MatrixXcd> Xm(X_run.data(), n, p);
                Eigen::Map<ct::VectorXcd> ym(y_run.data(), n);
                ctrex::utils::logging::ScopedWarningCollector collector;
                da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
                (void)selector.select();
                std::vector<std::string> warnings;
                for (const std::string& text : collector.take()) {
                    if (text.rfind(start, 0) == 0) { warnings.push_back(text); }
                }
                return std::pair{selector.get_result(), warnings};
            };
            const auto [of_one_level, one_warning] = run({alone});
            EXPECT_EQ(one_warning, (std::vector<std::string>{start + tail})) << where;
            const auto [of_two_levels, two_warnings] = run({rows, columns});
            EXPECT_EQ(two_warnings,
                      (std::vector<std::string>{start + " that share their label on every level" + tail})) << where;
            for (const auto& result : {of_one_level, of_two_levels}) {
                EXPECT_TRUE(result.selected_indices.empty()) << where;
                EXPECT_EQ(result.rho_grid, ct::VectorXd::Ones(1)) << where;
            }
            EXPECT_TRUE(run({pair}).second.empty()) << where;
            EXPECT_TRUE(run({rows}).second.empty()) << where;
        }
    }
}

/** @brief BT, NN and PRIOR_GROUPS warn once about the columns of X with a coherence of at least 0.99 and name the first
 *  pair by its numbers in X. A pair below that, a pair in two prior groups, and AR1 give no warning. */
TEST(NearCopiesOfAColumn, TheFirstPairIsNamedOnce) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{80, 20}, {30, 60}}) {
        ct::MatrixXcd X(n, p), noise(n, 1);
        dummygen::generate_dummies(X, n, p, 51);
        dummygen::generate_dummies(noise, n, 1, 52);
        const ct::VectorXcd y = 3.0 * X.col(1) + noise.col(0);

        // Column k becomes column j with another phase and the coherence rho
        const auto pair_up = [&X](Eigen::Index j, Eigen::Index k, double rho) {
            const ct::VectorXcd a = X.col(j).normalized();
            const ct::VectorXcd b = (X.col(k) - a * a.dot(X.col(k))).normalized();
            X.col(k) = ct::Scalar(0.6, 0.8) * (rho * a + std::sqrt(1.0 - rho * rho) * b);
        };
        const auto warnings = [&, n = n, p = p](da::DAMethod method, std::vector<Eigen::Index> groups = {}) {
            auto ctrl = fx::quiet_control<da::CTRexDAControl>(/*seed=*/5);
            ctrl.da_method = method;
            if (!groups.empty()) { ctrl.prior_groups = {std::move(groups)}; }
            ct::MatrixXcd X_run = X;
            ct::VectorXcd y_run = y;
            Eigen::Map<ct::MatrixXcd> Xm(X_run.data(), n, p);
            Eigen::Map<ct::VectorXcd> ym(y_run.data(), n);
            ctrex::utils::logging::ScopedWarningCollector collector;
            da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
            (void)selector.select();
            std::vector<std::string> found;
            for (const std::string& text : collector.take()) {
                if (text.find("a coherence of at least 0.99") != std::string::npos) { found.push_back(text); }
            }
            return found;
        };
        std::vector<Eigen::Index> together(static_cast<std::size_t>(p)), apart(together);
        for (Eigen::Index j = 0; j < p; ++j) {
            together[static_cast<std::size_t>(j)] = j < 4 ? 0 : 1;   // 4 and 9, 12 and 15 share a group
            apart[static_cast<std::size_t>(j)] = j < 9 ? 0 : 1;      // 4 and 9 are in two groups
        }
        const std::string where = "n = " + std::to_string(n) + ", p = " + std::to_string(p);

        pair_up(4, 9, 0.985);
        for (const auto method : {da::DAMethod::BT, da::DAMethod::NN}) {
            EXPECT_TRUE(warnings(method).empty()) << where;
        }

        pair_up(4, 9, 0.995);
        const auto names_the_pair = [&](const std::vector<std::string>& found, const std::string& pairs) {
            ASSERT_EQ(found.size(), 1U) << where;
            EXPECT_NE(found[0].find(pairs), std::string::npos) << where << ": " << found[0];
        };
        names_the_pair(warnings(da::DAMethod::BT), "X holds 1 pair of columns with");
        names_the_pair(warnings(da::DAMethod::NN), "(columns 4 and 9, 0-based)");
        names_the_pair(warnings(da::DAMethod::PRIOR_GROUPS, together), "(columns 4 and 9, 0-based)");
        EXPECT_TRUE(warnings(da::DAMethod::PRIOR_GROUPS, apart).empty()) << where;
        EXPECT_TRUE(warnings(da::DAMethod::AR1).empty()) << where;

        pair_up(12, 15, 1.0);
        for (const auto method : {da::DAMethod::BT, da::DAMethod::NN}) {
            names_the_pair(warnings(method), "X holds 2 pairs of columns with a coherence of at least 0.99 "
                                             "(the first: columns 4 and 9, 0-based)");
        }
        names_the_pair(warnings(da::DAMethod::PRIOR_GROUPS, apart), "(columns 12 and 15, 0-based)");
    }
}

// A number that is no value of DAMethod runs no method: the constructor refuses it, also beside prior groups.
TEST_F(CTRexDATest, AnUnknownMethodIsRefused) {
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[static_cast<std::size_t>(j)] = j / group_size_; }
    for (const bool prior_groups : {false, true}) {
        for (const int number : {-1, 4, 99}) {
            const std::string where = "da_method = " + std::to_string(number) + (prior_groups ? ", prior groups" : "");
            auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
            ctrl.da_method = static_cast<da::DAMethod>(number);
            if (prior_groups) { ctrl.prior_groups = {level}; }
            try {
                const da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
                ADD_FAILURE() << where << " was accepted.";
            } catch (const std::invalid_argument& error) {
                EXPECT_STREQ(error.what(), "CTRexDASelector: da_method must be AR1, BT, NN or PRIOR_GROUPS.") << where;
            }
        }
    }
}

// Prior groups replace every method: the run is the one of PRIOR_GROUPS, bit for bit.
TEST_F(CTRexDATest, PriorGroupsReplaceEveryMethod) {
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[static_cast<std::size_t>(j)] = j / group_size_; }
    auto run = [&](da::DAMethod method) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 5;
        ctrl.da_method = method;
        ctrl.prior_groups = {level};
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        return selector.get_result();
    };

    const da::CTRexDAResult expected = run(da::DAMethod::PRIOR_GROUPS);
    ASSERT_FALSE(expected.selected_indices.empty());
    for (const auto method : {da::DAMethod::AR1, da::DAMethod::BT, da::DAMethod::NN}) {
        const std::string where = "method " + std::to_string(static_cast<int>(method));
        const da::CTRexDAResult result = run(method);
        EXPECT_EQ(result.da_method_used, da::DAMethod::PRIOR_GROUPS) << where;
        EXPECT_EQ(result.selected_indices, expected.selected_indices) << where;
        EXPECT_EQ(result.T_stop, expected.T_stop) << where;
        EXPECT_EQ(result.rho_thresh, expected.rho_thresh) << where;
        EXPECT_EQ(result.rho_grid, expected.rho_grid) << where;
        EXPECT_EQ(result.Phi_array_bt, expected.Phi_array_bt) << where;
    }
}

TEST(CTRexDAConstruction, BTNeedsTwoColumns) {
    const Eigen::Index n = 20;
    ct::MatrixXcd X(n, 1);
    dummygen::generate_dummies(X, n, 1, 10);
    ct::VectorXcd y = 2.0 * X.col(0);
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, 1);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n);

    auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
    ctrl.da_method = da::DAMethod::BT;
    try {
        const da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        FAIL() << "BT accepted a design with one column.";
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        EXPECT_NE(text.find("CTRexDASelector: da_method = BT"), std::string::npos) << text;
        EXPECT_NE(text.find("Got: p = 1"), std::string::npos) << text;
    }

    // NN and PRIOR_GROUPS run on one column (a grid of one point).
    ctrl.da_method = da::DAMethod::NN;
    EXPECT_NO_THROW(da::CTRexDASelector(Xm, ym, 0.2, ctrl));
    ctrl.prior_groups = {{0}};
    EXPECT_NO_THROW(da::CTRexDASelector(Xm, ym, 0.2, ctrl));
}

// ---------------------------------------------------------------------------
// DA + CTOMP: the exchangeable tie-break exists BECAUSE greedy
// winner-take-all concentrates the per-experiment occurrence mass on one
// member of a correlated cluster, degenerating the DA deflation
// delta = 2 - min|Phi_j - Phi_k| toward the identity. With the band on,
// statistically exchangeable picks are randomized and the occurrence mass
// spreads across the cluster again.
// ---------------------------------------------------------------------------
TEST_F(CTRexDATest, CTOMPTieBreakSpreadsOccurrenceMass) {
    namespace disp = tc::disp;

    auto run = [&](double alpha) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.solver_type = disp::CTSolverType::CTOMP;
        ctrl.solver_params.exch_tie_alpha = alpha;
        ctrl.da_method = da::DAMethod::AR1;

        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
        da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        return selector.get_result();
    };

    // Occurrence profile of active group 0 (columns 0..group_size_-1, all
    // phase-rotated copies of one base signal) at the final T row.
    auto group0_phi = [&](const da::CTRexDAResult& res) {
        return res.Phi_mat.row(res.Phi_mat.rows() - 1)
            .head(group_size_).eval();
    };

    const auto res_off = run(/*alpha=*/0.0);
    const auto res_on = run(/*alpha=*/0.25);

    // Both runs complete with the DA machinery intact
    EXPECT_EQ(res_off.selected_var.size(), p_);
    EXPECT_EQ(res_on.selected_var.size(), p_);

    const auto phi_off = group0_phi(res_off);
    const auto phi_on = group0_phi(res_on);

    // Winner-take-all: at most one member of the exchangeable cluster
    // carries dominant occurrence mass.
    EXPECT_LE((phi_off.array() >= 0.5).count(), 1)
        << "alpha = 0 must concentrate the occurrence mass";

    // Randomized picks: the mass spreads across several cluster members.
    EXPECT_GE((phi_on.array() >= 0.15).count(), 2)
        << "alpha = 0.25 must spread the occurrence mass";
}

/** @brief Two exact copies of an active column, one with another phase, share the votes of the experiments with a
 *  path solver and with CT-OMP, with and without its tie band. T-Rex+DA then selects neither. */
TEST(ExactCopiesOfAnActiveColumn, TheyShareTheVotesAndNoneIsSelected) {
    namespace disp = tc::disp;
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{150, 40}, {50, 80}}) {
        for (const auto& [solver, band] : {std::pair{disp::CTSolverType::CTLARS, 0.0}, {disp::CTSolverType::CTOMP, 0.0},
                                           {disp::CTSolverType::CTOMP, 0.25}}) {
            for (unsigned set = 1; set <= 5; ++set) {
                ct::MatrixXcd X(n, p), noise(n, 1);
                dummygen::generate_dummies(X, n, p, set);
                dummygen::generate_dummies(noise, n, 1, set + 100);
                X.col(1) = ct::Scalar(0.6, 0.8) * X.col(0);
                ct::VectorXcd y = X.col(0) + 0.5 * noise.col(0);

                auto ctrl = fx::quiet_control<da::CTRexDAControl>(/*seed=*/set);
                ctrl.da_method = da::DAMethod::BT;
                ctrl.solver_type = solver;
                ctrl.solver_params.exch_tie_alpha = band;
                Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
                Eigen::Map<ct::VectorXcd> ym(y.data(), n);
                da::CTRexDASelector selector(Xm, ym, 0.2, ctrl);
                const auto& result = selector.select();

                SCOPED_TRACE("n = " + std::to_string(n) + ", band " + std::to_string(band) + ", CT-OMP " +
                             std::to_string(solver == disp::CTSolverType::CTOMP) + ", data set " + std::to_string(set));
                const ct::VectorXd votes = result.Phi_mat.row(result.Phi_mat.rows() - 1);
                EXPECT_GT(votes(0), 0.0);
                EXPECT_GT(votes(1), 0.0);
                EXPECT_EQ(result.selected_var(0), 0);
                EXPECT_EQ(result.selected_var(1), 0);
            }
        }
    }
}

/** @brief A fresh control runs CT-OMP with the tie band 0.25, where the base control has it off: every run is the one
 *  of 0.25, bit for bit. The band acts only where a top pick has a tie, so a run of 0 can be the same, and at least
 *  one of the five data sets has to differ. Solver parameters replaced as a whole have the band off again. */
TEST_F(CTRexDATest, ADefaultControlRunsCTOMPWithTheTieBand) {
    namespace disp = tc::disp;
    EXPECT_EQ(tc::CTRexControl{}.solver_params.exch_tie_alpha, 0.0);

    auto occurrences = [&](Eigen::Index n, auto&& change) {
        auto ctrl = fx::quiet_control<da::CTRexDAControl>(11);
        ctrl.max_dummy_multiplier = 3;
        ctrl.solver_type = disp::CTSolverType::CTOMP;
        change(ctrl);
        ct::MatrixXcd X = X_.topRows(n);
        ct::VectorXcd y = y_.head(n);
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n);
        const ct::MatrixXd phi = da::CTRexDASelector(Xm, ym, 0.2, ctrl).select().Phi_mat;
        return std::vector<double>(phi.data(), phi.data() + phi.size());
    };

    for (const Eigen::Index n : {n_, Eigen::Index{30}}) {  // n >= p and p > n
        SCOPED_TRACE(n);
        int moved_by_the_band = 0;
        for (unsigned seed = 31; seed < 36; ++seed) {
            draw_design(seed, /*noise_level=*/0.1, /*active=*/{0, 10, 20});
            const auto by_default = occurrences(n, [](da::CTRexDAControl&) {});
            const auto without_band =
                occurrences(n, [](da::CTRexDAControl& ctrl) { ctrl.solver_params.exch_tie_alpha = 0.0; });
            EXPECT_EQ(by_default,
                      occurrences(n, [](da::CTRexDAControl& ctrl) { ctrl.solver_params.exch_tie_alpha = 0.25; }));
            EXPECT_EQ(without_band, occurrences(n, [](da::CTRexDAControl& ctrl) { ctrl.solver_params = {}; }));
            moved_by_the_band += static_cast<int>(by_default != without_band);
        }
        EXPECT_GE(moved_by_the_band, 1);
    }
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::ctrex_da
