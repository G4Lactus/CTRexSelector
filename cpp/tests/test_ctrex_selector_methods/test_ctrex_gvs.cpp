#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>
#include <ctrex_selector_methods/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

namespace tg = ctrex::ctrex_selector_methods::ctrex_gvs;
namespace tc = ctrex::ctrex_selector_methods::ctrex_core;
namespace hcl = ctrex::ctrex_ml_methods::clustering::hierarchical;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;
namespace stats = ctrex::ctrex_ml_methods::stats;

namespace ctrex::test::ctrex_selector_methods {

/**
 * @brief Probe exposing the clusters, their Cholesky factors, the dummy
 * blocks of the runner and the dummy stream of one experiment.
 */
class GVSDummyProbe : public tg::CTRexGVSSelector {
public:
    using tg::CTRexGVSSelector::CTRexGVSSelector;
    using tg::CTRexGVSSelector::onSelectBegin;
    using tg::CTRexGVSSelector::buildDesign;
    using tg::CTRexGVSSelector::clusters_;
    using tg::CTRexGVSSelector::cluster_chol_;

    /** @brief Returns the centered dummy blocks the runner holds. */
    const std::vector<ct::MatrixXcd>& dummyBlocks() const { return runner_->getDummyBlocks(); }

    /** @brief Returns a copy of the working (normalized) design. */
    ct::MatrixXcd workingX() const { return *X_; }

    /** @brief Returns the dummy stream of experiment k in L iteration lloop_iteration. */
    std::mt19937 dummyStream(int k, int lloop_iteration) const {
        std::seed_seq seq{static_cast<std::uint32_t>(seed_base_ & 0xFFFFFFFFu),
                          static_cast<std::uint32_t>(seed_base_ >> 32),
                          static_cast<std::uint32_t>(k),
                          static_cast<std::uint32_t>(lloop_iteration),
                          0x9E3779B9u};
        return std::mt19937(seq);
    }
};

/**
 * @brief Grouped complex design in the spirit of Demo_ctrex_gvs.R:
 * groups of phase-rotated copies of a base signal plus noise; one active
 * variable per active group.
 */
class CTRexGVSTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 40;
    static constexpr Eigen::Index grp_size_ = 5;
    static constexpr Eigen::Index num_groups_ = p_ / grp_size_;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;
    std::vector<std::size_t> active_;   // one active variable per active group
    std::vector<int> true_groups_;      // group id per variable

    void SetUp() override {
        ct::MatrixXcd base(n_, num_groups_), noise(n_, p_);
        dg::generate_dummies(base, n_, num_groups_, 31);
        dg::generate_dummies(noise, n_, p_, 32);

        std::mt19937 gen(33);
        rnd::UniformReal phase(0.0, 6.28);

        X_.resize(n_, p_);
        true_groups_.resize(static_cast<std::size_t>(p_));
        for (Eigen::Index j = 0; j < p_; ++j) {
            const Eigen::Index g = j / grp_size_;
            true_groups_[static_cast<std::size_t>(j)] = static_cast<int>(g);
            const double theta = phase(gen);
            X_.col(j) = base.col(g) *
                            ct::Scalar(std::cos(theta), std::sin(theta)) +
                        0.1 * noise.col(j);
        }

        // Three active groups, first member each, coefficient 1 + 1i
        active_ = {0, 10, 20};
        ct::VectorXcd y_true = ct::VectorXcd::Zero(n_);
        for (auto idx : active_) {
            y_true += ct::Scalar(1.0, 1.0) * X_.col(static_cast<Eigen::Index>(idx));
        }

        // Circular noise at SNR ~ 8
        const double signal_power = y_true.squaredNorm() / double(n_);
        const double noise_sd = std::sqrt(signal_power / 8.0 / 2.0);
        rnd::Normal normal;
        y_.resize(n_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            y_(i) = y_true(i) + ct::Scalar(noise_sd * normal(gen),
                                           noise_sd * normal(gen));
        }
    }

    tc::SelectionResult runGVS(tg::GVSType type,
                               hcl::LinkageMethod linkage,
                               tg::GVSInfo* info_out = nullptr) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = type;
        ctrl.hc_linkage = linkage;
        ctrl.corr_max = 0.5;
        // Not a tuner test: keep the AUTO-resolved IEN 2D scan cheap (the
        // full 100 x 40 default is a debug-build time sink).
        ctrl.cv_n_lambda2 = 8;
        ctrl.cv_n_lambda1 = 8;

        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, /*tFDR=*/0.2, ctrl, 11,
                                      /*verbose=*/false);
        auto result = selector.select();
        if (info_out) { *info_out = selector.getGVSInfo(); }
        return result;
    }

    /** @brief Group ids hit by the selection. */
    std::vector<bool> groupsHit(const tc::SelectionResult& result) const {
        std::vector<bool> hit(static_cast<std::size_t>(num_groups_), false);
        for (Eigen::Index j = 0; j < p_; ++j) {
            if (result.selected_var(j) == 1) {
                hit[static_cast<std::size_t>(j / grp_size_)] = true;
            }
        }
        return hit;
    }

    /** @brief Returns the column of X_ that is column i of the interleaved
     *  design; variable i of that design belongs to group i % num_groups_,
     *  and its c-th member is the c-th member of the contiguous group. */
    static Eigen::Index interleavedSource(Eigen::Index i) {
        return (i % num_groups_) * grp_size_ + i / num_groups_;
    }

    /** @brief Returns X_ with interleaved groups (column i = interleavedSource(i)). */
    ct::MatrixXcd interleavedDesign() const {
        ct::MatrixXcd X(n_, p_);
        for (Eigen::Index i = 0; i < p_; ++i) {
            X.col(i) = X_.col(interleavedSource(i));
        }
        return X;
    }

    /** @brief Returns the interleaved prior groups: id i % num_groups_. */
    static std::vector<Eigen::Index> interleavedGroups() {
        std::vector<Eigen::Index> groups(static_cast<std::size_t>(p_));
        for (Eigen::Index i = 0; i < p_; ++i) {
            groups[static_cast<std::size_t>(i)] = i % num_groups_;
        }
        return groups;
    }
};

TEST_F(CTRexGVSTest, ClusteringRecoversTheGroups) {
    tg::GVSInfo info;
    runGVS(tg::GVSType::cEN, hcl::LinkageMethod::Single, &info);

    EXPECT_EQ(info.max_clusters, static_cast<int>(num_groups_));
    ASSERT_EQ(info.cluster_labels.size(), static_cast<std::size_t>(p_));
    // First-appearance numbering: variables of group g get label g + 1
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_EQ(info.cluster_labels[static_cast<std::size_t>(j)],
                  true_groups_[static_cast<std::size_t>(j)] + 1);
    }
    for (auto size : info.cluster_sizes) {
        EXPECT_EQ(size, grp_size_);
    }
    EXPECT_GT(info.lambda2_used, 0.0);
}

TEST_F(CTRexGVSTest, SelectsWithinActiveGroups) {
    for (auto type : {tg::GVSType::cEN, tg::GVSType::cIEN}) {
        for (auto linkage : {hcl::LinkageMethod::Single,
                             hcl::LinkageMethod::WardD2}) {
            const auto result = runGVS(type, linkage);
            const auto hit = groupsHit(result);

            // All active groups represented in the selection
            int active_hits = 0;
            for (auto idx : active_) {
                if (hit[static_cast<std::size_t>(
                        static_cast<Eigen::Index>(idx) / grp_size_)]) {
                    ++active_hits;
                }
            }
            EXPECT_GE(active_hits, 2)
                << "type " << static_cast<int>(type)
                << ", linkage " << static_cast<int>(linkage);

            // Not too many null groups selected (statistical bound: on this
            // small, highly coherent design a few null groups may pass at
            // tFDR = 0.2 — mirrors the R reference behavior)
            int null_hits = 0;
            for (Eigen::Index g = 0; g < num_groups_; ++g) {
                const bool is_active =
                    g == 0 || g == 10 / grp_size_ || g == 20 / grp_size_;
                if (!is_active && hit[static_cast<std::size_t>(g)]) {
                    ++null_hits;
                }
            }
            EXPECT_LE(null_hits, 3)
                << "type " << static_cast<int>(type)
                << ", linkage " << static_cast<int>(linkage);
        }
    }
}

TEST_F(CTRexGVSTest, ExplicitLambda2IsRespected) {
    tg::CTRexGVSControlParameter ctrl;
    ctrl.ctrex_ctrl.K = 20;
    ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
    ctrl.lambda_2 = 0.42;

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
    selector.select();
    EXPECT_DOUBLE_EQ(selector.getGVSInfo().lambda2_used, 0.42);
}

TEST_F(CTRexGVSTest, InvalidCorrMaxThrows) {
    tg::CTRexGVSControlParameter ctrl;
    ctrl.corr_max = 1.5;
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
    EXPECT_THROW(tg::CTRexGVSSelector(Xm, ym, 0.2, ctrl),
                 std::invalid_argument);
}

TEST_F(CTRexGVSTest, ScalingModeParity) {
    // L2 and ZSCORE runs must produce the identical selection for BOTH
    // lambda oracles: the auto-computed lambda_2 is converted to the working
    // column scale (factor n - 1 between the modes), which makes the
    // augmented systems global scalar multiples of each other, and LARS
    // paths are invariant under global column scaling. Regression for the
    // missing scale_adjust (the parent's 5ad5425 class of bug).
    for (auto method : {tg::LambdaSelectionMethod::RidgeCV_1SE,
                        tg::LambdaSelectionMethod::EnetCCD_1SE}) {
        for (auto type : {tg::GVSType::cEN, tg::GVSType::cIEN}) {
            tg::CTRexGVSControlParameter ctrl;
            ctrl.ctrex_ctrl.K = 20;
            ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
            ctrl.gvs_type = type;
            ctrl.lambda_method = method;

            Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);

            tc::SelectionResult res_l2, res_z;
            double lambda_l2 = 0.0, lambda_z = 0.0;
            {
                ctrl.ctrex_ctrl.scaling_mode = tc::dn::ScalingMode::L2;
                tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
                res_l2 = s.select();
                lambda_l2 = s.getGVSInfo().lambda2_used;
            }
            {
                ctrl.ctrex_ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
                tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
                res_z = s.select();
                lambda_z = s.getGVSInfo().lambda2_used;
            }

            EXPECT_TRUE((res_l2.selected_var.array() ==
                         res_z.selected_var.array()).all())
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);
            EXPECT_EQ(res_l2.T_stop, res_z.T_stop)
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);

            // The working-scale lambdas differ by exactly (n - 1)
            const double expected = static_cast<double>(n_ - 1);
            EXPECT_NEAR(lambda_z / lambda_l2, expected, 1e-9 * expected)
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);
        }
    }
}

TEST_F(CTRexGVSTest, NoneModeOnUnitL2DesignMatchesL2) {
    // ScalingMode::NONE contract (unit-L2-commensurate design): NONE on a
    // pre-unit-L2-normalized copy must select identically to L2 on the raw
    // design, with the auto lambda_2 on the same unit-L2 working scale for
    // BOTH oracles — NONE is deliberately NOT lumped with ZSCORE.
    ct::MatrixXcd X_unit = X_;
    for (Eigen::Index j = 0; j < p_; ++j) {
        X_unit.col(j) /= X_unit.col(j).norm();
    }

    for (auto method : {tg::LambdaSelectionMethod::RidgeCV_1SE,
                        tg::LambdaSelectionMethod::EnetCCD_1SE}) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
        ctrl.lambda_method = method;

        tc::SelectionResult res_l2, res_none;
        double lambda_l2 = 0.0, lambda_none = 0.0;
        {
            ctrl.ctrex_ctrl.scaling_mode = tc::dn::ScalingMode::L2;
            Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
            tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
            res_l2 = s.select();
            lambda_l2 = s.getGVSInfo().lambda2_used;
        }
        {
            ctrl.ctrex_ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
            Eigen::Map<Eigen::MatrixXcd> Xm(X_unit.data(), n_, p_);
            Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
            tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
            res_none = s.select();
            lambda_none = s.getGVSInfo().lambda2_used;
        }

        EXPECT_TRUE((res_l2.selected_var.array() ==
                     res_none.selected_var.array()).all())
            << "method " << static_cast<int>(method);
        EXPECT_EQ(res_l2.T_stop, res_none.T_stop)
            << "method " << static_cast<int>(method);
        EXPECT_NEAR(lambda_none / lambda_l2, 1.0, 1e-9)
            << "method " << static_cast<int>(method);
    }
}

TEST_F(CTRexGVSTest, AutoLambdaMethodResolvesByTrack) {
    // AUTO (the default) must behave exactly like the explicit track
    // default: cEN -> EnetCCD_1SE, cIEN -> IenetCCD_1SE (same seed => same
    // folds => identical lambda_2 and selection).
    auto run = [&](tg::GVSType type, tg::LambdaSelectionMethod method,
                   double& lambda_out) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = type;
        ctrl.lambda_method = method;
        ctrl.cv_n_lambda2 = 8;   // keep the IEN 2D scan cheap in tests
        ctrl.cv_n_lambda1 = 8;
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
        const auto res = s.select();
        lambda_out = s.getGVSInfo().lambda2_used;
        return res;
    };

    for (auto type : {tg::GVSType::cEN, tg::GVSType::cIEN}) {
        const auto expected = (type == tg::GVSType::cIEN)
            ? tg::LambdaSelectionMethod::IenetCCD_1SE
            : tg::LambdaSelectionMethod::EnetCCD_1SE;
        double lambda_auto = 0.0, lambda_explicit = 0.0;
        const auto res_auto =
            run(type, tg::LambdaSelectionMethod::AUTO, lambda_auto);
        const auto res_explicit = run(type, expected, lambda_explicit);
        // Relative tolerance instead of bit equality: with an external BLAS
        // (OpenBLAS) the first and the second selector of a process can land
        // a few ulps apart (kernel/buffer history inside the BLAS); Eigen's
        // own kernels and Accelerate are bit-stable.
        EXPECT_NEAR(lambda_auto, lambda_explicit,
                    1e-12 * std::abs(lambda_explicit))
            << "type " << static_cast<int>(type);
        EXPECT_TRUE((res_auto.selected_var.array() ==
                     res_explicit.selected_var.array()).all())
            << "type " << static_cast<int>(type);
    }
}

TEST_F(CTRexGVSTest, IenetOracleRequiresIENTrackAndFillsDiagnostics) {
    // Misuse gate: the IEN-geometry oracles consume the group structure and
    // must refuse the cEN track.
    {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.gvs_type = tg::GVSType::cEN;
        ctrl.lambda_method = tg::LambdaSelectionMethod::IenetCCD_1SE;
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
        EXPECT_THROW(s.select(), std::invalid_argument);
    }

    // cIEN + IenetCCD_1SE end-to-end: positive solver-scale lambda_2 and a
    // populated tuner health record (structural fields are IEN-only).
    {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = tg::GVSType::cIEN;
        ctrl.lambda_method = tg::LambdaSelectionMethod::IenetCCD_1SE;
        ctrl.cv_n_lambda2 = 8;
        ctrl.cv_n_lambda1 = 8;
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
        const auto result = s.select();
        EXPECT_GT(s.getGVSInfo().lambda2_used, 0.0);
        EXPECT_EQ(result.selected_var.size(), p_);
        const auto& diag = s.getLambda2CVDiagnostics();
        EXPECT_TRUE(diag.ran);
        EXPECT_GT(diag.seconds, 0.0);
        EXPECT_GT(diag.support_cap, 0);
    }

    // User-supplied lambda_2: no tuner runs, the record says so.
    {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = tg::GVSType::cIEN;
        ctrl.lambda_2 = 0.42;
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
        s.select();
        EXPECT_FALSE(s.getLambda2CVDiagnostics().ran);
    }
}

TEST_F(CTRexGVSTest, IenetOracleScalingModeParity) {
    // The IEN tuner standardizes internally, so its solver-scale pick is
    // invariant to the working column scale; the working-scale conversion
    // (factor n - 1 under ZSCORE) then makes the GVS selection
    // scaling-mode invariant, exactly as for the EN-shaped oracles.
    tg::CTRexGVSControlParameter ctrl;
    ctrl.ctrex_ctrl.K = 20;
    ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
    ctrl.gvs_type = tg::GVSType::cIEN;
    ctrl.lambda_method = tg::LambdaSelectionMethod::IenetCCD_1SE;
    ctrl.cv_n_lambda2 = 8;
    ctrl.cv_n_lambda1 = 8;

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);

    tc::SelectionResult res_l2, res_z;
    double lambda_l2 = 0.0, lambda_z = 0.0;
    {
        ctrl.ctrex_ctrl.scaling_mode = tc::dn::ScalingMode::L2;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
        res_l2 = s.select();
        lambda_l2 = s.getGVSInfo().lambda2_used;
    }
    {
        ctrl.ctrex_ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl, 11, false);
        res_z = s.select();
        lambda_z = s.getGVSInfo().lambda2_used;
    }

    EXPECT_TRUE((res_l2.selected_var.array() == res_z.selected_var.array())
                    .all());
    EXPECT_EQ(res_l2.T_stop, res_z.T_stop);
    const double expected = static_cast<double>(n_ - 1);
    EXPECT_NEAR(lambda_z / lambda_l2, expected, 1e-9 * expected);
}

TEST_F(CTRexGVSTest, EnetCCDLambdaOracleRuns) {
    tg::CTRexGVSControlParameter ctrl;
    ctrl.ctrex_ctrl.K = 20;
    ctrl.ctrex_ctrl.max_dummy_multiplier = 2;
    ctrl.lambda_method = tg::LambdaSelectionMethod::EnetCCD_1SE;

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
    const auto result = selector.select();

    // The CCD oracle produced a positive L2 penalty and a valid selection.
    EXPECT_GT(selector.getGVSInfo().lambda2_used, 0.0);
    EXPECT_EQ(result.selected_var.size(), p_);
}

// ---------------------------------------------------------------------------
// Solver-encapsulated architecture: the en_solver / ien_solver knobs pick
// machine-precision-equivalent solver realizations, so the SELECTIONS must
// coincide (same seed => same dummies => same paths).
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, ENSolverRealizationsSelectIdentically) {
    auto run = [&](tg::ENSolverType en_solver) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = tg::GVSType::cEN;
        ctrl.en_solver = en_solver;
        ctrl.corr_max = 0.5;

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
        return selector.select();
    };

    const auto res_native = run(tg::ENSolverType::CTENET);
    const auto res_aug = run(tg::ENSolverType::CTENET_AUG);
    EXPECT_TRUE((res_native.selected_var.array() ==
                 res_aug.selected_var.array()).all())
        << "native CTENET and CTENET_AUG must select identically";
}

TEST_F(CTRexGVSTest, IENSolverRealizationsSelectIdentically) {
    auto run = [&](tg::IENSolverType ien_solver) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = tg::GVSType::cIEN;
        ctrl.ien_solver = ien_solver;
        ctrl.corr_max = 0.5;
        // Not a tuner test: keep the AUTO-resolved IEN 2D scan cheap.
        ctrl.cv_n_lambda2 = 8;
        ctrl.cv_n_lambda1 = 8;

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
        return selector.select();
    };

    const auto res_aug = run(tg::IENSolverType::CTIENET_AUG);
    const auto res_native = run(tg::IENSolverType::CTIENET);
    EXPECT_TRUE((res_native.selected_var.array() ==
                 res_aug.selected_var.array()).all())
        << "native CTIENET and CTIENET_AUG must select identically";
    EXPECT_EQ(res_aug.selected_var.size(), p_);
}

// ---------------------------------------------------------------------------
// Route 1: prior_groups skips the HAC and uses the labels directly.
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, PriorGroupsRouteHonorsLabels) {
    tg::CTRexGVSControlParameter ctrl;
    ctrl.ctrex_ctrl.K = 20;
    ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
    ctrl.gvs_type = tg::GVSType::cEN;
    // Oracle labels: the TRUE groups (0-based)
    ctrl.prior_groups.resize(static_cast<std::size_t>(p_));
    for (Eigen::Index j = 0; j < p_; ++j) {
        ctrl.prior_groups[static_cast<std::size_t>(j)] = j / grp_size_;
    }

    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
    selector.select();

    const auto& info = selector.getGVSInfo();
    EXPECT_EQ(info.max_clusters, static_cast<int>(num_groups_));
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_EQ(info.cluster_labels[static_cast<std::size_t>(j)],
                  static_cast<int>(j / grp_size_) + 1)
            << "prior label not honored at variable " << j;
    }
}

TEST_F(CTRexGVSTest, PriorGroupsValidationThrows) {
    auto make = [&](std::vector<Eigen::Index> groups) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.prior_groups = std::move(groups);

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
        selector.select();  // validation fires in onSelectBegin
    };

    // Wrong length
    EXPECT_THROW(make(std::vector<Eigen::Index>(
                     static_cast<std::size_t>(p_ - 1), 0)),
                 std::invalid_argument);
    // Negative id
    {
        std::vector<Eigen::Index> bad(static_cast<std::size_t>(p_), 0);
        bad[0] = -1;
        EXPECT_THROW(make(std::move(bad)), std::invalid_argument);
    }
    // Non-contiguous ids
    {
        std::vector<Eigen::Index> bad(static_cast<std::size_t>(p_), 0);
        bad[0] = 5;
        EXPECT_THROW(make(std::move(bad)), std::invalid_argument);
    }
}

TEST_F(CTRexGVSTest, SurvivesConstantAtom) {
    // Regression for the demo-07 crash class: a steering matrix contains an
    // exactly constant column (the broadside atom). Under the old
    // center-by-default preprocessing this column became exactly zero, its
    // coherence 0/0 = NaN, and the NaN-poisoned distance matrix drove the
    // NN-chain into out-of-range indexing. The GVS selector must complete on
    // such a design with the default preprocessing; with explicit centering
    // the constant column is dead, and the constructor refuses it before X is
    // touched.
    ct::MatrixXcd X_const = X_;
    X_const.col(7).setConstant(ct::Scalar(0.125, 0.0));

    auto makeControl = [](bool center) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.ctrex_ctrl.center = center;
        ctrl.gvs_type = tg::GVSType::cEN;
        ctrl.hc_linkage = hcl::LinkageMethod::WardD2;
        ctrl.corr_max = 0.5;
        ctrl.lambda_2 = 0.1;  // fixed: keep the test off the CV path
        return ctrl;
    };

    {
        ct::MatrixXcd X = X_const;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, makeControl(false), 11, false);

        tc::SelectionResult result;
        ASSERT_NO_THROW(result = selector.select())
            << "GVS must survive a constant atom without centering";
        EXPECT_EQ(result.selected_var.size(), p_);
    }
    {
        ct::MatrixXcd X = X_const;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        EXPECT_THROW(tg::CTRexGVSSelector(Xm, ym, 0.2, makeControl(true), 11, false),
                     std::invalid_argument)
            << "centering annihilates the constant atom: refused at construction";
        EXPECT_TRUE(X == X_const) << "a refused construction leaves X as it was";
    }

    // The clustering runs on the RAW column directions, so the labels must
    // be independent of the centering option (design without the constant
    // atom, which centering would refuse).
    std::vector<std::vector<int>> labels_by_center;
    for (const bool center : {false, true}) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, makeControl(center), 11, false);
        ASSERT_NO_THROW(selector.select()) << "center = " << center;
        labels_by_center.push_back(selector.getGVSInfo().cluster_labels);
    }
    EXPECT_EQ(labels_by_center[0], labels_by_center[1])
        << "cluster labels must not depend on ctrl.center";
}

// ---------------------------------------------------------------------------
// Dummy layout: the IEN solvers give dummy column j of every layer the group
// of variable j, so the colored draw of a cluster sits at the positions of
// its members, also when a cluster is not an index-contiguous block.
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, ClusterDummiesSitAtThePositionsOfTheirVariables) {
    // Interleaved prior groups (id i % M) on the cIEN track. The expected
    // blocks are recomputed from the same stream and the stored Cholesky
    // factors: per layer, cluster by cluster, column c of the colored draw at
    // the c-th member. The columns of one group carry its covariance, the
    // columns of different groups are independent draws.
    ct::MatrixXcd X = interleavedDesign();
    ct::VectorXcd y = y_;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);

    tg::CTRexGVSControlParameter ctrl;
    ctrl.ctrex_ctrl.K = 3;
    ctrl.gvs_type = tg::GVSType::cIEN;
    ctrl.lambda_2 = 0.1;  // fixed: no cross-validation
    ctrl.prior_groups = interleavedGroups();

    constexpr Eigen::Index layers = 2;
    constexpr int lloop_iteration = 1;
    GVSDummyProbe probe(Xm, ym, 0.2, ctrl, 11, false);
    probe.onSelectBegin();
    probe.buildDesign(layers * p_, lloop_iteration);

    // Group m holds the variables m, m + M, m + 2M, ... in this order, and its
    // factor is the one of these columns of the working design.
    ASSERT_EQ(probe.clusters_.size(), static_cast<std::size_t>(num_groups_));
    const ct::MatrixXcd X_work = probe.workingX();
    for (Eigen::Index m = 0; m < num_groups_; ++m) {
        const auto& members = probe.clusters_[static_cast<std::size_t>(m)];
        ASSERT_EQ(members.size(), static_cast<std::size_t>(grp_size_));
        ct::MatrixXcd X_m(n_, grp_size_);
        for (Eigen::Index c = 0; c < grp_size_; ++c) {
            ASSERT_EQ(members[static_cast<std::size_t>(c)], m + c * num_groups_);
            X_m.col(c) = X_work.col(m + c * num_groups_);
        }
        const ct::MatrixXcd& chol = probe.cluster_chol_[static_cast<std::size_t>(m)];
        EXPECT_TRUE((chol * chol.adjoint()).isApprox(stats::hermitianSecondMoment(X_m), 1e-12))
            << "group " << m;
    }

    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const auto& blocks = probe.dummyBlocks();
    ASSERT_EQ(blocks.size(), 3u);
    for (int k = 0; k < 3; ++k) {
        std::mt19937 rng = probe.dummyStream(k, lloop_iteration);
        ct::MatrixXcd expected(n_, layers * p_);
        for (Eigen::Index w = 0; w < layers; ++w) {
            for (Eigen::Index m = 0; m < num_groups_; ++m) {
                ct::MatrixXcd W(n_, grp_size_);
                for (Eigen::Index c = 0; c < grp_size_; ++c) {
                    for (Eigen::Index i = 0; i < n_; ++i) {
                        const auto [re, im] = rnd::normalPair(rng);
                        W(i, c) = ct::Scalar(re * inv_sqrt2, im * inv_sqrt2);
                    }
                }
                const ct::MatrixXcd colored =
                    W * probe.cluster_chol_[static_cast<std::size_t>(m)].transpose();
                for (Eigen::Index c = 0; c < grp_size_; ++c) {
                    expected.col(w * p_ + m + c * num_groups_) = colored.col(c);
                }
            }
        }
        for (Eigen::Index j = 0; j < expected.cols(); ++j) {
            expected.col(j).array() -= expected.col(j).mean();
        }

        const ct::MatrixXcd& block = blocks[static_cast<std::size_t>(k)];
        ASSERT_EQ(block.rows(), n_);
        ASSERT_EQ(block.cols(), layers * p_);
        const double scale = expected.cwiseAbs().maxCoeff();
        EXPECT_LE((block - expected).cwiseAbs().maxCoeff(), 1e-12 * scale) << "experiment " << k;
    }
}

TEST_F(CTRexGVSTest, InterleavedGroupsSelectAsThePermutedContiguousDesign) {
    // The interleaved design is X_ with its columns permuted. With the dummies
    // at the positions of their variables both runs solve the same systems up
    // to the column order, so the selection and the relative occurrences are
    // the ones of the contiguous run, mapped through the permutation. Prior
    // groups and the clustering, both cIEN solvers.
    const ct::MatrixXcd X_int = interleavedDesign();

    auto run = [&](const ct::MatrixXcd& X_in, std::vector<Eigen::Index> prior_groups,
                   tg::IENSolverType ien_solver, std::vector<int>& labels) {
        tg::CTRexGVSControlParameter ctrl;
        ctrl.ctrex_ctrl.K = 20;
        ctrl.ctrex_ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = tg::GVSType::cIEN;
        ctrl.ien_solver = ien_solver;
        ctrl.corr_max = 0.5;
        ctrl.lambda_2 = 0.1;  // fixed: no cross-validation
        ctrl.prior_groups = std::move(prior_groups);

        ct::MatrixXcd X = X_in;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl, 11, false);
        auto result = selector.select();
        labels = selector.getGVSInfo().cluster_labels;
        return result;
    };

    for (const bool prior : {true, false}) {
        for (const auto ien_solver : {tg::IENSolverType::CTIENET_AUG, tg::IENSolverType::CTIENET}) {
            std::vector<Eigen::Index> groups_contiguous, groups_interleaved;
            if (prior) {
                groups_interleaved = interleavedGroups();
                for (Eigen::Index j = 0; j < p_; ++j) { groups_contiguous.push_back(j / grp_size_); }
            }
            std::vector<int> labels_c, labels_i;
            const auto res_c = run(X_, groups_contiguous, ien_solver, labels_c);
            const auto res_i = run(X_int, groups_interleaved, ien_solver, labels_i);
            const std::string where = std::string(prior ? "prior groups" : "clustering") + ", solver " +
                                      std::to_string(static_cast<int>(ien_solver));

            // The clusters of the interleaved run are the interleaved groups
            for (Eigen::Index i = 0; i < p_; ++i) {
                ASSERT_EQ(labels_i[static_cast<std::size_t>(i)], static_cast<int>(i % num_groups_) + 1) << where;
                ASSERT_EQ(labels_c[static_cast<std::size_t>(i)], static_cast<int>(i / grp_size_) + 1) << where;
            }

            ASSERT_EQ(res_i.T_stop, res_c.T_stop) << where;
            ASSERT_EQ(res_i.num_dummies, res_c.num_dummies) << where;
            ASSERT_EQ(res_i.Phi_mat.rows(), res_c.Phi_mat.rows()) << where;
            EXPECT_EQ(res_i.v_thresh, res_c.v_thresh) << where;
            for (Eigen::Index i = 0; i < p_; ++i) {
                const Eigen::Index j = interleavedSource(i);
                EXPECT_EQ(res_i.selected_var(i), res_c.selected_var(j)) << where << ", variable " << i;
                EXPECT_TRUE(res_i.Phi_mat.col(i) == res_c.Phi_mat.col(j)) << where << ", variable " << i;
            }
            EXPECT_TRUE(res_i.FDP_hat_mat.isApprox(res_c.FDP_hat_mat, 1e-12)) << where;
        }
    }
}

} /* End of namespace ctrex::test::ctrex_selector_methods */
