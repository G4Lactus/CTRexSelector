#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstring>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>

namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;

namespace ctrex::test::ctsolvers {

/**
 * @brief Fixture for the augmentation wrapper solvers: AR(1)-correlated
 * complex design, pre-standardized (solvers run with normalize=false), a
 * dummy block honoring the GVS layer contract L % p == 0, and a simple
 * contiguous group structure for the IEN wrapper.
 */
class AugWrapperTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 12;
    static constexpr Eigen::Index num_dummies_ = 24;  // 2 layers of p

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    Eigen::VectorXi groups_;

    void SetUp() override {
        std::mt19937_64 rng(20260815u);
        rnd::Normal gauss;
        const double rho = 0.7;
        const double innov = std::sqrt(1.0 - rho * rho);
        auto draw = [&]() {
            return ct::Scalar(gauss(rng), gauss(rng)) / std::sqrt(2.0);
        };

        X_.resize(n_, p_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            X_(i, 0) = draw();
            for (Eigen::Index j = 1; j < p_; ++j) {
                X_(i, j) = rho * X_(i, j - 1) + innov * draw();
            }
        }
        D_.resize(n_, num_dummies_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            for (Eigen::Index j = 0; j < num_dummies_; ++j) {
                D_(i, j) = draw();
            }
        }

        ct::VectorXcd beta = ct::VectorXcd::Zero(p_);
        const double amps[4] = {2.0, -1.5, 1.0, -0.8};
        for (int k = 0; k < 4; ++k) {
            beta(k) = ct::Scalar(amps[k], 0.0) *
                      std::exp(ct::Scalar(0.0, M_PI * k / 3.0));
        }
        y_.resize(n_);
        ct::VectorXcd noise(n_);
        for (Eigen::Index i = 0; i < n_; ++i) { noise(i) = draw(); }
        y_ = X_ * beta + 0.5 * noise;

        scaler::scaleXInPlace(X_);
        scaler::scaleXInPlace(D_);
        scaler::centerYInPlace(y_);

        // Three contiguous groups of four predictors
        groups_.resize(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            groups_(j) = static_cast<int>(j / 4);
        }
    }

    Eigen::Map<Eigen::MatrixXcd> mapX() {
        return {X_.data(), X_.rows(), X_.cols()};
    }
    Eigen::Map<Eigen::MatrixXcd> mapD() {
        return {D_.data(), D_.rows(), D_.cols()};
    }
    Eigen::Map<Eigen::VectorXcd> mapY() { return {y_.data(), y_.size()}; }
};

TEST_F(AugWrapperTest, NativeAndAugmentedENAgreeToMachinePrecision) {
    for (double lambda2 : {0.25, 0.5, 1.0}) {
        auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

        lars::CTENET_Solver native(Xm, Dm, ym, lambda2, /*normalize=*/false,
                                   /*intercept=*/false, /*verbose=*/false);
        native.executeStep(/*T_stop=*/0, /*early_stop=*/false);

        auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
        lars::CTENETAug_Solver aug(Xm2, Dm2, ym2, lambda2,
                                   /*normalize=*/false, /*intercept=*/false,
                                   /*verbose=*/false);
        aug.executeStep(/*T_stop=*/0, /*early_stop=*/false);

        EXPECT_EQ(native.getActions(), aug.getActions())
            << "lambda2 = " << lambda2;

        const Eigen::MatrixXcd bp_native = native.getBetaPathSparse().dense();
        const Eigen::MatrixXcd bp_aug = aug.getBetaPathSparse().dense();
        ASSERT_EQ(bp_native.rows(), bp_aug.rows());
        const Eigen::Index ncol = std::min(bp_native.cols(), bp_aug.cols());
        ASSERT_GE(ncol, 3);
        const double max_diff =
            (bp_native.leftCols(ncol) - bp_aug.leftCols(ncol))
                .cwiseAbs().maxCoeff();
        EXPECT_LT(max_diff, 1e-10)
            << "native vs augmented EN path diverges at lambda2 = "
            << lambda2;
    }
}

TEST_F(AugWrapperTest, Lambda2ZeroCollapsesToCTLASSO) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    lars::CTLASSO_Solver lasso(Xm, Dm, ym, /*normalize=*/false,
                               /*intercept=*/false, /*verbose=*/false);
    lasso.executeStep(/*T_stop=*/0, /*early_stop=*/false);
    const Eigen::MatrixXcd bp_lasso = lasso.getBetaPathSparse().dense();

    {
        auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
        lars::CTENETAug_Solver aug(Xm2, Dm2, ym2, /*lambda2=*/0.0,
                                   /*normalize=*/false, /*intercept=*/false,
                                   /*verbose=*/false);
        aug.executeStep(/*T_stop=*/0, /*early_stop=*/false);
        EXPECT_EQ(aug.getActions(), lasso.getActions());
        EXPECT_TRUE(aug.getBetaPathSparse().dense().isApprox(bp_lasso, 1e-12));
    }
    {
        auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
        lars::CTIENETAug_Solver aug(Xm2, Dm2, ym2, /*lambda2=*/0.0, groups_,
                                    /*normalize=*/false, /*intercept=*/false,
                                    /*verbose=*/false);
        aug.executeStep(/*T_stop=*/0, /*early_stop=*/false);
        EXPECT_EQ(aug.getActions(), lasso.getActions());
        EXPECT_TRUE(aug.getBetaPathSparse().dense().isApprox(bp_lasso, 1e-12));
    }
}

TEST_F(AugWrapperTest, LarsInnerNeverDrops) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    lars::CTENETAug_Solver aug(Xm, Dm, ym, /*lambda2=*/0.5,
                               /*normalize=*/false, /*intercept=*/false,
                               /*verbose=*/false, ctrex::ctsolvers::ScalingMode::ZSCORE,
                               /*use_lars_inner=*/true);
    aug.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    for (const auto& step : aug.getActions()) {
        for (int a : step) {
            EXPECT_GT(a, 0) << "pure-LARS inner must never emit drops";
        }
    }
    EXPECT_GT(aug.getNumSteps(), 0u);
}

TEST_F(AugWrapperTest, IENGroupValidationThrows) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

    // Wrong length
    Eigen::VectorXi bad_len(p_ - 1);
    bad_len.setZero();
    EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm, ym, 0.5, bad_len,
                                         false, false, false),
                 std::invalid_argument);

    // Negative id
    Eigen::VectorXi bad_neg = groups_;
    bad_neg(0) = -1;
    EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm, ym, 0.5, bad_neg,
                                         false, false, false),
                 std::invalid_argument);

    // Non-contiguous ids
    Eigen::VectorXi bad_gap = groups_;
    bad_gap(0) = 7;
    EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm, ym, 0.5, bad_gap,
                                         false, false, false),
                 std::invalid_argument);

    // Layer contract L % p != 0
    ct::MatrixXcd D_bad = D_.leftCols(num_dummies_ - 1);
    Eigen::Map<Eigen::MatrixXcd> Dm_bad(D_bad.data(), D_bad.rows(),
                                        D_bad.cols());
    EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm_bad, ym, 0.5, groups_,
                                         false, false, false),
                 std::invalid_argument);
}

TEST_F(AugWrapperTest, ANaNLambda2AndAMisshapenDesignAreRefused) {
    namespace fpc = ctrex::ctrex_utils::fp_classify;
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    for (const double bad : {fpc::quiet_nan(), -0.5}) {
        EXPECT_THROW(lars::CTENETAug_Solver(Xm, Dm, ym, bad, false, false, false), std::invalid_argument)
            << "lambda2 = " << bad;
        EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm, ym, bad, groups_, false, false, false),
                     std::invalid_argument) << "lambda2 = " << bad;
    }

    // y with one entry too few, D with one row too few
    ct::VectorXcd y_short = y_.head(n_ - 1);
    Eigen::Map<Eigen::VectorXcd> ym_short(y_short.data(), y_short.size());
    EXPECT_THROW(lars::CTENETAug_Solver(Xm, Dm, ym_short, 0.5, false, false, false), std::invalid_argument);
    EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm, ym_short, 0.5, groups_, false, false, false),
                 std::invalid_argument);
    ct::MatrixXcd D_short = D_.topRows(n_ - 1);
    Eigen::Map<Eigen::MatrixXcd> Dm_short(D_short.data(), D_short.rows(), D_short.cols());
    EXPECT_THROW(lars::CTENETAug_Solver(Xm, Dm_short, ym, 0.5, false, false, false), std::invalid_argument);
    EXPECT_THROW(lars::CTIENETAug_Solver(Xm, Dm_short, ym, 0.5, groups_, false, false, false),
                 std::invalid_argument);
}

TEST_F(AugWrapperTest, RestoreOnAWrapperChangesNothing) {
    // The wrappers standardize their own copies, never the caller's X and D, so
    // restore() has nothing to write back: no change and no read of empty
    // statistics (an Eigen assertion in Debug, a null read in Release).
    const ct::MatrixXcd X0 = X_, D0 = D_;
    auto sameBits = [](const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
        return std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
    };
    for (double lambda2 : {0.0, 0.5}) {
        auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
        lars::CTENETAug_Solver enet_aug(Xm, Dm, ym, lambda2, /*normalize=*/true);
        enet_aug.executeStep(/*T_stop=*/1, /*early_stop=*/true);
        enet_aug.restore(Xm, Dm, ym);
        EXPECT_TRUE(sameBits(X_, X0)) << "CTENETAug, lambda2 = " << lambda2;
        EXPECT_TRUE(sameBits(D_, D0)) << "CTENETAug, lambda2 = " << lambda2;

        lars::CTIENETAug_Solver ienet_aug(Xm, Dm, ym, lambda2, groups_, /*normalize=*/true);
        ienet_aug.executeStep(/*T_stop=*/1, /*early_stop=*/true);
        ienet_aug.restore(Xm, Dm, ym);
        EXPECT_TRUE(sameBits(X_, X0)) << "CTIENETAug, lambda2 = " << lambda2;
        EXPECT_TRUE(sameBits(D_, D0)) << "CTIENETAug, lambda2 = " << lambda2;
    }
}

TEST_F(AugWrapperTest, IENSmokeAndDiagnosticsSync) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    lars::CTIENETAug_Solver aug(Xm, Dm, ym, /*lambda2=*/0.5, groups_,
                                /*normalize=*/false, /*intercept=*/false,
                                /*verbose=*/false);
    aug.executeStep(/*T_stop=*/2, /*early_stop=*/true);

    EXPECT_EQ(aug.getCountActiveDummies(), 2u);
    EXPECT_GT(aug.getNumSteps(), 0u);
    EXPECT_EQ(aug.getRSS().size(), aug.getNumSteps() + 1);
    EXPECT_EQ(aug.getDoF().size(), aug.getNumSteps() + 1);
    EXPECT_EQ(aug.getActions().size(), aug.getNumSteps());

    // Active set reconstructable from the synced actions
    std::vector<std::size_t> active;
    for (const auto& step : aug.getActions()) {
        for (int a : step) {
            if (a > 0) {
                active.push_back(static_cast<std::size_t>(a - 1));
            } else if (a < 0) {
                auto it = std::find(active.begin(), active.end(),
                                    static_cast<std::size_t>(-a - 1));
                if (it != active.end()) { active.erase(it); }
            }
        }
    }
    EXPECT_EQ(active, aug.getActives());
}

TEST_F(AugWrapperTest, WrapperSerializationContinuesIdentically) {
    for (bool lars_inner : {false, true}) {
        auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
        lars::CTENETAug_Solver cold(Xm, Dm, ym, 0.5, false, false, false,
                                    ctrex::ctsolvers::ScalingMode::ZSCORE, lars_inner);
        cold.executeStep(/*T_stop=*/3, /*early_stop=*/true);

        auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
        lars::CTENETAug_Solver warm(Xm2, Dm2, ym2, 0.5, false, false, false,
                                    ctrex::ctsolvers::ScalingMode::ZSCORE, lars_inner);
        warm.executeStep(/*T_stop=*/1, /*early_stop=*/true);

        const std::string path = ::testing::TempDir() +
            "ctenet_aug_checkpoint_" + (lars_inner ? "lars" : "lasso") +
            ".bin";
        warm.save(path);

        auto Xm3 = mapX(); auto Dm3 = mapD();
        auto loaded = lars::CTENETAug_Solver::load(path, Xm3, Dm3);
        loaded.executeStep(/*T_stop=*/3, /*early_stop=*/true);

        EXPECT_EQ(loaded.getNumSteps(), cold.getNumSteps())
            << "inner = " << (lars_inner ? "CTLARS" : "CTLASSO");
        EXPECT_EQ(loaded.getActives(), cold.getActives());
        EXPECT_TRUE(loaded.getBetaPathSparse().dense().isApprox(
            cold.getBetaPathSparse().dense(), 1e-12));
    }

    // IEN wrapper round trip
    {
        auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
        lars::CTIENETAug_Solver cold(Xm, Dm, ym, 0.5, groups_,
                                     false, false, false);
        cold.executeStep(/*T_stop=*/3, /*early_stop=*/true);

        auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
        lars::CTIENETAug_Solver warm(Xm2, Dm2, ym2, 0.5, groups_,
                                     false, false, false);
        warm.executeStep(/*T_stop=*/1, /*early_stop=*/true);

        const std::string path =
            ::testing::TempDir() + "ctienet_aug_checkpoint.bin";
        warm.save(path);

        auto Xm3 = mapX(); auto Dm3 = mapD();
        auto loaded = lars::CTIENETAug_Solver::load(path, Xm3, Dm3);
        loaded.executeStep(/*T_stop=*/3, /*early_stop=*/true);

        EXPECT_EQ(loaded.getNumSteps(), cold.getNumSteps());
        EXPECT_EQ(loaded.getActives(), cold.getActives());
        EXPECT_EQ(loaded.getGroups(), cold.getGroups());
        EXPECT_TRUE(loaded.getBetaPathSparse().dense().isApprox(
            cold.getBetaPathSparse().dense(), 1e-12));
    }
}

} /* End of namespace ctrex::test::ctsolvers */
