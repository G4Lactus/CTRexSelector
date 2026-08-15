#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctsolvers/ctsolvers.hpp>

namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ctsolvers {

/**
 * @brief Native CT-IENET fixture: grouped complex design (three groups of
 * four, within-group correlation via shared factors), pre-standardized,
 * dummy block honoring the layer contract L % p == 0.
 *
 * The IEN oracle is the row-augmented twin: the native pathwise solver
 * and CTIENETAug_Solver run mathematically identical LARS systems (the
 * augmented Gram equals the IEN-modified Gram exactly), so their paths
 * must agree to machine precision — the same equivalence the real-valued
 * reference proves for TIENET vs TIENETAug.
 */
class CTIENETTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 12;
    static constexpr Eigen::Index num_dummies_ = 24;  // 2 layers of p

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    Eigen::VectorXi groups_;

    void SetUp() override {
        std::mt19937_64 rng(20260815u);
        std::normal_distribution<double> gauss(0.0, 1.0);
        auto draw = [&]() {
            return ct::Scalar(gauss(rng), gauss(rng)) / std::sqrt(2.0);
        };

        // Grouped design: three groups of four, within-group correlation
        // rho ~ 0.6 via a shared complex factor per group.
        groups_.resize(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            groups_(j) = static_cast<int>(j / 4);
        }

        X_.resize(n_, p_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            ct::Scalar factors[3] = {draw(), draw(), draw()};
            for (Eigen::Index j = 0; j < p_; ++j) {
                X_(i, j) = std::sqrt(0.6) * factors[groups_(j)] +
                           std::sqrt(0.4) * draw();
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
    }

    Eigen::Map<Eigen::MatrixXcd> mapX() {
        return {X_.data(), X_.rows(), X_.cols()};
    }
    Eigen::Map<Eigen::MatrixXcd> mapD() {
        return {D_.data(), D_.rows(), D_.cols()};
    }
    Eigen::Map<Eigen::VectorXcd> mapY() { return {y_.data(), y_.size()}; }
};

TEST_F(CTIENETTest, NativeAndAugmentedIENAgreeToMachinePrecision) {
    for (double lambda2 : {0.25, 0.5, 1.0}) {
        auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
        lars::CTIENET_Solver native(Xm, Dm, ym, lambda2, groups_,
                                    /*normalize=*/false, /*intercept=*/false,
                                    /*verbose=*/false);
        native.executeStep(/*T_stop=*/0, /*early_stop=*/false);

        auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
        lars::CTIENETAug_Solver aug(Xm2, Dm2, ym2, lambda2, groups_,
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
            << "native vs augmented IEN path diverges at lambda2 = "
            << lambda2;
    }
}

TEST_F(CTIENETTest, Lambda2ZeroCollapsesToCTLASSO) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    lars::CTLASSO_Solver lasso(Xm, Dm, ym, /*normalize=*/false,
                               /*intercept=*/false, /*verbose=*/false);
    lasso.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
    lars::CTIENET_Solver ien(Xm2, Dm2, ym2, /*lambda2=*/0.0, groups_,
                             /*normalize=*/false, /*intercept=*/false,
                             /*verbose=*/false);
    ien.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(ien.getActions(), lasso.getActions());
    EXPECT_TRUE(ien.getBetaPathSparse().dense().isApprox(
        lasso.getBetaPathSparse().dense(), 1e-10));
}

TEST_F(CTIENETTest, GroupValidationThrows) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();

    Eigen::VectorXi bad_len(p_ - 1);
    bad_len.setZero();
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, 0.5, bad_len,
                                      false, false, false),
                 std::invalid_argument);

    Eigen::VectorXi bad_neg = groups_;
    bad_neg(0) = -1;
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, 0.5, bad_neg,
                                      false, false, false),
                 std::invalid_argument);

    Eigen::VectorXi bad_gap = groups_;
    bad_gap(0) = 9;
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, 0.5, bad_gap,
                                      false, false, false),
                 std::invalid_argument);

    ct::MatrixXcd D_bad = D_.leftCols(num_dummies_ - 1);
    Eigen::Map<Eigen::MatrixXcd> Dm_bad(D_bad.data(), D_bad.rows(),
                                        D_bad.cols());
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm_bad, ym, 0.5, groups_,
                                      false, false, false),
                 std::invalid_argument);
}

TEST_F(CTIENETTest, TStopAndDummyAccounting) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    lars::CTIENET_Solver ien(Xm, Dm, ym, 0.5, groups_,
                             /*normalize=*/false, /*intercept=*/false,
                             /*verbose=*/false);
    ien.executeStep(/*T_stop=*/2, /*early_stop=*/true);

    EXPECT_EQ(ien.getCountActiveDummies(), 2u);
    EXPECT_GT(ien.getNumSteps(), 0u);

    const auto& rss = ien.getRSS();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }
}

TEST_F(CTIENETTest, SerializationAndWarmStartContinueIdentically) {
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    lars::CTIENET_Solver cold(Xm, Dm, ym, 0.5, groups_,
                              false, false, false);
    cold.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    auto Xm2 = mapX(); auto Dm2 = mapD(); auto ym2 = mapY();
    lars::CTIENET_Solver warm(Xm2, Dm2, ym2, 0.5, groups_,
                              false, false, false);
    warm.executeStep(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path =
        ::testing::TempDir() + "ctienet_checkpoint.bin";
    warm.save(path);

    Eigen::Map<Eigen::MatrixXcd> Xm3(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm3(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTIENET_Solver::load(path, Xm3, Dm3);
    loaded.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.getNumSteps(), cold.getNumSteps());
    EXPECT_EQ(loaded.getActives(), cold.getActives());
    EXPECT_EQ(loaded.getGroups(), cold.getGroups());
    EXPECT_TRUE(loaded.getBetaPathSparse().dense().isApprox(
        cold.getBetaPathSparse().dense(), 1e-12));
}

} /* End of namespace ctrex::test::ctsolvers */
