#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_selector_methods/ctrex_da/ctrex_da.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

namespace da = ctrex::ctrex_selector_methods::ctrex_da;
namespace tc = ctrex::ctrex_selector_methods::ctrex_core;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;

namespace ctrex::test::ctrex_selector_methods {

// ---------------------------------------------------------------------------
// A grouped complex design: groups of phase-rotated copies of a base signal
// (strongly correlated within a group) plus light noise, one active variable
// per active group. Correlation structure is what DA exploits.
// ---------------------------------------------------------------------------
class CTRexDATest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 90;
    static constexpr Eigen::Index p_ = 40;
    static constexpr Eigen::Index grp_size_ = 5;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;
    std::vector<std::size_t> active_;

    void SetUp() override {
        const Eigen::Index num_groups = p_ / grp_size_;
        ct::MatrixXcd base(n_, num_groups), noise(n_, p_);
        dg::generate_dummies(base, n_, num_groups, 31);
        dg::generate_dummies(noise, n_, p_, 32);

        std::mt19937 gen(33);
        rnd::UniformReal phase(0.0, 6.283185);

        X_.resize(n_, p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            const Eigen::Index g = j / grp_size_;
            const double theta = phase(gen);
            X_.col(j) = base.col(g) *
                            ct::Scalar(std::cos(theta), std::sin(theta)) +
                        0.1 * noise.col(j);
        }

        active_ = {0, 10, 20};
        ct::VectorXcd y_true = ct::VectorXcd::Zero(n_);
        for (auto idx : active_) {
            y_true += ct::Scalar(1.0, 1.0) * X_.col(static_cast<Eigen::Index>(idx));
        }
        const double signal_power = y_true.squaredNorm() / static_cast<double>(n_);
        const double noise_sd = std::sqrt(signal_power / 8.0 / 2.0);
        rnd::Normal normal;
        y_.resize(n_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            y_(i) = y_true(i) +
                    ct::Scalar(noise_sd * normal(gen), noise_sd * normal(gen));
        }
    }

    da::DASelectionResult runDA(
        da::DAMethod method,
        tc::dn::ScalingMode scaling_mode = tc::dn::ScalingMode::L2) {
        da::CTRexDAControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.ctrex_ctrl.scaling_mode = scaling_mode;
        ctrl.method = method;

        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        da::CTRexDASelector selector(Xm, ym, /*tFDR=*/0.2, ctrl, 11,
                                     /*verbose=*/false);
        selector.select();
        return selector.getDAResult();
    }
};

TEST_F(CTRexDATest, AR1RunsAndStays2D) {
    const auto res = runDA(da::DAMethod::AR1);
    EXPECT_EQ(res.method, da::DAMethod::AR1);
    EXPECT_TRUE(res.rho_grid.empty());  // AR1 is 2-D
    EXPECT_EQ(res.selected_var.size(), p_);
}

TEST_F(CTRexDATest, EquiRunsAndStays2D) {
    const auto res = runDA(da::DAMethod::EQUI);
    EXPECT_EQ(res.method, da::DAMethod::EQUI);
    EXPECT_TRUE(res.rho_grid.empty());
}

TEST_F(CTRexDATest, BTIs3DAndSelects) {
    const auto res = runDA(da::DAMethod::BT);
    EXPECT_EQ(res.method, da::DAMethod::BT);
    EXPECT_FALSE(res.rho_grid.empty());  // BT-style is 3-D
    EXPECT_FALSE(res.Phi_array_BT.empty());
    EXPECT_FALSE(res.R_array_BT.empty());
    EXPECT_EQ(res.selected_var.size(), p_);
    // The winning rho threshold is drawn from the rho grid.
    const double lo = res.rho_grid.front();
    const double hi = res.rho_grid.back();
    EXPECT_GE(res.rho_thresh, std::min(lo, hi) - 1e-9);
    EXPECT_LE(res.rho_thresh, std::max(lo, hi) + 1e-9);
}

TEST_F(CTRexDATest, NNIs3DAndSelects) {
    const auto res = runDA(da::DAMethod::NN);
    EXPECT_EQ(res.method, da::DAMethod::NN);
    EXPECT_FALSE(res.rho_grid.empty());
    EXPECT_EQ(res.selected_var.size(), p_);
}

// FDR control: the realized FDP on this correlated design should respect the
// target for a dependency-aware method (BT).
TEST_F(CTRexDATest, BTControlsFDPEmpirically) {
    const auto res = runDA(da::DAMethod::BT);
    int selected = 0, false_pos = 0;
    for (Eigen::Index j = 0; j < p_; ++j) {
        if (res.selected_var(j) == 1) {
            ++selected;
            const bool is_active =
                std::find(active_.begin(), active_.end(),
                          static_cast<std::size_t>(j)) != active_.end();
            if (!is_active) { ++false_pos; }
        }
    }
    if (selected > 0) {
        const double fdp = static_cast<double>(false_pos) /
                           static_cast<double>(selected);
        // Loose bound: tFDR = 0.2 with finite-sample slack on a small design.
        EXPECT_LE(fdp, 0.5);
    }
}

TEST_F(CTRexDATest, ScalingModeParity) {
    // The DA estimators (AR1/EQUI/NN/BT) are scale-invariant and the plain
    // dummies are standardized per mode, so L2 and ZSCORE runs must select
    // identically (mirrors the parent's DA ScalingModeParity test).
    for (auto method : {da::DAMethod::AR1, da::DAMethod::BT}) {
        const auto res_l2 = runDA(method, tc::dn::ScalingMode::L2);
        const auto res_z = runDA(method, tc::dn::ScalingMode::ZSCORE);
        EXPECT_TRUE((res_l2.selected_var.array() ==
                     res_z.selected_var.array()).all())
            << "method " << static_cast<int>(method);
        EXPECT_EQ(res_l2.T_stop, res_z.T_stop)
            << "method " << static_cast<int>(method);
    }
}

TEST_F(CTRexDATest, XRestoredAfterSelect) {
    // X is normalized in place through the Map during select() and must be
    // restored to the original values (up to round-trip FP error) on return.
    const ct::MatrixXcd X_before = X_;
    runDA(da::DAMethod::BT);
    EXPECT_TRUE(X_.isApprox(X_before, 1e-12))
        << "The caller's X buffer must be restored after select().";
}

// ---------------------------------------------------------------------------
// Validation.
// ---------------------------------------------------------------------------
TEST_F(CTRexDATest, ValidationThrows) {
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);

    da::CTRexDAControlParameter bad_thr;
    bad_thr.rho_thr_DA = 1.5;
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_thr, 11, false),
                 std::invalid_argument);

    da::CTRexDAControlParameter bad_groups;
    bad_groups.prior_groups = {std::vector<Eigen::Index>(p_ - 1, 0)};  // wrong length
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_groups, 11, false),
                 std::invalid_argument);

    da::CTRexDAControlParameter bad_labels;
    bad_labels.prior_groups = {std::vector<Eigen::Index>(p_, 0)};
    bad_labels.prior_groups[0][3] = -1;  // negative label
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_labels, 11, false),
                 std::invalid_argument);

    // WardD2 heights are not correlation distances, so the DA rho grid
    // rho = 1 - height would leave [0, 1]; rejected for BT/PRIOR_GROUPS.
    da::CTRexDAControlParameter bad_linkage;
    bad_linkage.hc_linkage =
        ctrex::ctrex_ml_methods::clustering::hierarchical::LinkageMethod::WardD2;
    EXPECT_THROW(da::CTRexDASelector(Xm, ym, 0.2, bad_linkage, 11, false),
                 std::invalid_argument);
}

TEST_F(CTRexDATest, PriorGroupsRuns) {
    // Two (identical) hierarchy levels of true group labels: the constraint
    // partition is the group structure itself; the rho grid comes from the
    // pooled within-group dendrogram heights + the rho = 1 anchor,
    // subsampled to hc_grid_length (default min(20, p) = 20).
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[j] = j / grp_size_; }

    da::CTRexDAControlParameter ctrl;
    ctrl.ctrex_ctrl.K = 20;
    ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
    ctrl.prior_groups = {level, level};

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
    da::CTRexDASelector selector(Xm, ym, 0.2, ctrl, 11, false);
    selector.select();
    const auto res = selector.getDAResult();
    EXPECT_EQ(res.method, da::DAMethod::PRIOR_GROUPS);
    EXPECT_EQ(res.rho_grid.size(), 20u);
    EXPECT_DOUBLE_EQ(res.rho_grid.back(), 1.0);
}

// ---------------------------------------------------------------------------
// AR(1) correlation estimator recovers a known coefficient. A probe subclass
// exposes the protected estimator (the reference test pattern).
// ---------------------------------------------------------------------------
class DAProbe : public da::CTRexDASelector {
public:
    using da::CTRexDASelector::CTRexDASelector;
    double ar1() const { return estimateAR1Correlation(); }
    double equi() const { return estimateEquiCorrelation(); }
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
        ct::Scalar prev(nd(gen) / std::sqrt(2.0), nd(gen) / std::sqrt(2.0));
        X(i, 0) = prev;
        for (Eigen::Index t = 1; t < p; ++t) {
            const ct::Scalar e(nd(gen) / std::sqrt(2.0), nd(gen) / std::sqrt(2.0));
            const ct::Scalar cur = rho * prev + s * e;
            X(i, t) = cur;
            prev = cur;
        }
    }
    ct::VectorXcd y = X.col(0);  // arbitrary; estimator ignores y

    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n, p);
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), n);
    da::CTRexDAControlParameter ctrl;
    ctrl.method = da::DAMethod::AR1;
    DAProbe probe(Xm, ym, 0.2, ctrl, 1, false);

    EXPECT_NEAR(probe.ar1(), rho, 0.08);
}

// ---------------------------------------------------------------------------
// Prior groups — constrained sub-clustering. A probe exposes the protected
// setup machinery and dependency-structure fields (reference test pattern).
// ---------------------------------------------------------------------------
class DASetupProbe : public da::CTRexDASelector {
public:
    using da::CTRexDASelector::CTRexDASelector;
    using da::CTRexDASelector::setupDA;
    using da::CTRexDASelector::use_BT_style_;
    using da::CTRexDASelector::gr_j_list_;
    using da::CTRexDASelector::rho_grid_;
    using da::CTRexDASelector::rho_grid_len_;
};

TEST_F(CTRexDATest, PriorGroupsConstrainedSubclusteringStructure) {
    // One level with the true group labels: the rho grid must end at the
    // conservative rho = 1 singleton anchor, no neighborhood may cross a
    // prior-group boundary, and no neighborhood can exceed the group size.
    std::vector<Eigen::Index> level(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { level[j] = j / grp_size_; }

    da::CTRexDAControlParameter ctrl;
    ctrl.prior_groups = {level};

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
    DASetupProbe probe(Xm, ym, 0.2, ctrl, 42, false);
    probe.setupDA();

    ASSERT_TRUE(probe.use_BT_style_);
    const std::size_t grid_len = probe.rho_grid_len_;
    ASSERT_EQ(grid_len, std::min<std::size_t>(20, static_cast<std::size_t>(p_)));
    ASSERT_EQ(probe.rho_grid_.size(), grid_len);
    for (std::size_t r = 1; r < grid_len; ++r) {
        EXPECT_LE(probe.rho_grid_[r - 1], probe.rho_grid_[r]);
    }
    EXPECT_DOUBLE_EQ(probe.rho_grid_.back(), 1.0);

    bool any_nonempty = false;
    for (Eigen::Index j = 0; j < p_; ++j) {
        for (std::size_t r = 0; r < grid_len; ++r) {
            const auto& mates = probe.gr_j_list_[static_cast<std::size_t>(j)][r];
            if (!mates.empty()) { any_nonempty = true; }
            // Hard constraint: mates never leave the prior group.
            for (const auto k : mates) {
                EXPECT_EQ(k / grp_size_, j / grp_size_)
                    << "Neighborhood crossed a prior-group boundary.";
                EXPECT_NE(k, j);
            }
            // Tightness: never more mates than the prior group offers.
            EXPECT_LE(mates.size(), static_cast<std::size_t>(grp_size_ - 1));
        }
        // rho = 1 anchor: all neighborhoods empty (conservative Psi = 1/2).
        EXPECT_TRUE(probe.gr_j_list_[static_cast<std::size_t>(j)]
                                    [grid_len - 1].empty());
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
        level0[j] = j / grp_size_;
        level1[j] = j % 2;
    }

    da::CTRexDAControlParameter ctrl;
    ctrl.prior_groups = {level0, level1};

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
    DASetupProbe probe(Xm, ym, 0.2, ctrl, 42, false);
    probe.setupDA();

    for (Eigen::Index j = 0; j < p_; ++j) {
        for (std::size_t r = 0; r < probe.rho_grid_len_; ++r) {
            for (const auto k :
                 probe.gr_j_list_[static_cast<std::size_t>(j)][r]) {
                EXPECT_EQ(k / grp_size_, j / grp_size_);
                EXPECT_EQ(k % 2, j % 2)
                    << "Neighborhood ignored the refinement level.";
            }
        }
    }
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
    namespace sd = tc::sd;

    auto run = [&](double alpha) {
        da::CTRexDAControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.ctrex_ctrl.solver_type = sd::SolverTypeForCTRex::CTOMP;
        ctrl.ctrex_ctrl.solver_params.exch_tie_alpha = alpha;
        ctrl.method = da::DAMethod::AR1;

        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        da::CTRexDASelector selector(Xm, ym, /*tFDR=*/0.2, ctrl, 11,
                                     /*verbose=*/false);
        selector.select();
        return selector.getDAResult();
    };

    // Occurrence profile of active group 0 (columns 0..grp_size_-1, all
    // phase-rotated copies of one base signal) at the final T row.
    auto group0_phi = [&](const da::DASelectionResult& res) {
        return res.Phi_mat.row(res.Phi_mat.rows() - 1)
            .head(grp_size_).eval();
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

}  // namespace ctrex::test::ctrex_selector_methods
