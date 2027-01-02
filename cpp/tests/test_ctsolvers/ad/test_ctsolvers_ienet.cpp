#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctsolvers::ad::ienet {

/**
 * @brief Native CT-IENET fixture: grouped complex design (three groups of
 * four, within-group correlation via shared factors), pre-standardized,
 * dummy block honoring the layer contract L % p == 0.
 *
 * The IEN oracle is the row-augmented twin: the native pathwise solver
 * and CTSolverIENETAug run mathematically identical LARS systems (the
 * augmented Gram equals the IEN-modified Gram exactly), so their paths
 * must agree to machine precision — the same equivalence the real-valued
 * reference proves for TIENET vs TIENETAug.
 */
class CTSolverIENETTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 12;
    static constexpr Eigen::Index num_dummies_ = 24;  // 2 layers of p

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    ct::VectorXi groups_;

    void SetUp() override {
        std::mt19937_64 rng(20260815u);
        rnd::Normal gauss;
        auto draw = [&]() {
            return fx::draw_complex(gauss, rng) / std::sqrt(2.0);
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
                      std::exp(ct::Scalar(0.0, std::numbers::pi * k / 3.0));
        }
        y_.resize(n_);
        ct::VectorXcd noise(n_);
        for (Eigen::Index i = 0; i < n_; ++i) { noise(i) = draw(); }
        y_ = X_ * beta + 0.5 * noise;

        scaler::ZScoreScaler().fit_transform_inplace(X_);
        scaler::ZScoreScaler().fit_transform_inplace(D_);
        scaler::center_y_inplace(y_);
    }

    Eigen::Map<ct::MatrixXcd> map_X() {
        return {X_.data(), X_.rows(), X_.cols()};
    }
    Eigen::Map<ct::MatrixXcd> map_D() {
        return {D_.data(), D_.rows(), D_.cols()};
    }
    Eigen::Map<ct::VectorXcd> map_y() { return {y_.data(), y_.size()}; }
};

TEST_F(CTSolverIENETTest, NativeAndAugmentedIENAgreeToMachinePrecision) {
    for (double lambda2 : {0.25, 0.5, 1.0}) {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        lars::CTSolverIENET native(Xm, Dm, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = lambda2});
        native.execute_step(/*T_stop=*/0, /*early_stop=*/false);

        auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
        lars::CTSolverIENETAug aug(Xm2, Dm2, ym2, groups_,
                                   {.normalize = false, .intercept = false, .lambda2 = lambda2});
        aug.execute_step(/*T_stop=*/0, /*early_stop=*/false);

        EXPECT_EQ(native.get_actions(), aug.get_actions())
            << "lambda2 = " << lambda2;

        const ct::MatrixXcd bp_native = native.get_beta_path().dense();
        const ct::MatrixXcd bp_aug = aug.get_beta_path().dense();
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

/** @brief At lambda2 = 0 the group penalty is gone, so the path is the one of CT-LARS. */
TEST_F(CTSolverIENETTest, AtLambda2ZeroThePathIsTheOneOfCTLARS) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    lars::CTSolverLARS lars_path(Xm, Dm, ym, {.normalize = false, .intercept = false});
    lars_path.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
    lars::CTSolverIENET ien(Xm2, Dm2, ym2, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.0});
    ien.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(ien.get_actions(), lars_path.get_actions());
    EXPECT_TRUE(ien.get_beta_path().dense().isApprox(
        lars_path.get_beta_path().dense(), 1e-10));
}

/** @brief get_beta() returns the naive coefficients. On orthonormal columns with a whole group active the penalty
 *  divides the mean of the group's coefficients by 1 + lambda2 and leaves their differences, so no single factor
 *  leads from them to the true ones. */
TEST_F(CTSolverIENETTest, GetBetaReturnsTheNaiveCoefficientsOfAGroup) {
    ct::MatrixXcd X = Eigen::HouseholderQR<ct::MatrixXcd>(X_).householderQ() * ct::MatrixXcd::Identity(n_, p_);
    ct::MatrixXcd D(n_, 0);
    ct::VectorXcd beta(p_);
    for (Eigen::Index j = 0; j < p_; ++j) {
        beta(j) = std::polar(1.0 + 0.07 * static_cast<double>(j), 0.2 * static_cast<double>(j));
    }
    ct::VectorXcd y = X * beta;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_), Dm(D.data(), n_, 0);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    for (const double lambda2 : {0.5, 3.0}) {
        lars::CTSolverIENET solver(Xm, Dm, ym, groups_,
                                   {.normalize = false, .intercept = false, .lambda2 = lambda2});
        solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        const ct::VectorXcd naive = solver.get_beta();
        for (Eigen::Index m = 0; m < 3; ++m) {
            const ct::VectorXcd group = naive.segment(4 * m, 4), truth = beta.segment(4 * m, 4);
            EXPECT_LT(std::abs(group.mean() - truth.mean() / (1.0 + lambda2)), 1e-12) << "lambda2 = " << lambda2;
            EXPECT_LT(((group.array() - group.mean()) - (truth.array() - truth.mean())).matrix().norm(), 1e-12)
                << "lambda2 = " << lambda2;
        }
    }
}

TEST_F(CTSolverIENETTest, GroupValidationThrows) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();

    ct::VectorXi bad_len(p_ - 1);
    bad_len.setZero();
    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, bad_len, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);

    ct::VectorXi bad_neg = groups_;
    bad_neg(0) = -1;
    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, bad_neg, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);

    ct::VectorXi bad_gap = groups_;
    bad_gap(0) = 9;
    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, bad_gap, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);

    ct::MatrixXcd D_bad = D_.leftCols(num_dummies_ - 1);
    Eigen::Map<ct::MatrixXcd> Dm_bad(D_bad.data(), D_bad.rows(),
                                        D_bad.cols());
    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm_bad, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);
}

TEST_F(CTSolverIENETTest, RefusedGroupsLeaveTheDesignUntouched) {
    // Raw design (fixture data scaled by 2.5 and shifted by 1 + i), so that a
    // writer's standardization would move every entry
    ct::MatrixXcd X = (2.5 * X_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd D = (2.5 * D_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd D_bad = D.leftCols(num_dummies_ - 1);  // L % p != 0
    const ct::MatrixXcd X0 = X, D0 = D, D_bad0 = D_bad;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
    Eigen::Map<ct::MatrixXcd> Dm_bad(D_bad.data(), D_bad.rows(), D_bad.cols());
    auto ym = map_y();
    auto same_bits = [](const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
        return std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
    };

    ct::VectorXi bad_len(p_ - 1);
    bad_len.setZero();
    ct::VectorXi bad_neg = groups_;
    bad_neg(0) = -1;
    ct::VectorXi bad_gap = groups_;
    bad_gap(0) = 9;

    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, bad_len, {.lambda2 = 0.5}), std::invalid_argument);
    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, bad_neg, {.lambda2 = 0.5}), std::invalid_argument);
    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, bad_gap, {.lambda2 = 0.5}), std::invalid_argument);
    EXPECT_TRUE(same_bits(X, X0)) << "refused groups left X standardized";
    EXPECT_TRUE(same_bits(D, D0)) << "refused groups left D standardized";

    EXPECT_THROW(lars::CTSolverIENET(Xm, Dm_bad, ym, groups_, {.lambda2 = 0.5}), std::invalid_argument);
    EXPECT_TRUE(same_bits(X, X0)) << "a refused layer count left X standardized";
    EXPECT_TRUE(same_bits(D_bad, D_bad0)) << "a refused layer count left D standardized";
}

TEST_F(CTSolverIENETTest, TStopAndDummyAccounting) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    lars::CTSolverIENET ien(Xm, Dm, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
    ien.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    EXPECT_EQ(ien.get_num_active_dummies(), 2u);
    EXPECT_GT(ien.get_num_steps(), 0u);

    const auto& rss = ien.get_rss();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }
}

TEST_F(CTSolverIENETTest, SerializationAndWarmStartContinueIdentically) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    lars::CTSolverIENET cold(Xm, Dm, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
    cold.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
    lars::CTSolverIENET warm(Xm2, Dm2, ym2, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
    warm.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path =
        ::testing::TempDir() + "ctienet_checkpoint.bin";
    warm.save(path);

    Eigen::Map<ct::MatrixXcd> Xm3(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm3(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTSolverIENET::load(path, Xm3, Dm3);
    loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.get_num_steps(), cold.get_num_steps());
    EXPECT_EQ(loaded.get_actives(), cold.get_actives());
    EXPECT_EQ(loaded.get_groups(), cold.get_groups());
    EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(
        cold.get_beta_path().dense(), 1e-12));
}

TEST_F(CTSolverIENETTest, RankBoundTakesTerminalStepAndStaysFinite) {
    // Rank bound: n = 16 rows against p + L = 30 columns. The data are centered, so the reader states
    // precentered, and the active set saturates at n - 1 + M = 25 with singleton groups. At the bound no
    // variable joins and the terminal Cmax/A step is taken: the entry roots of spanned columns are 0/0 there.

    // Without precentered the path of seed 27 reaches 26 actives on arm64 with Accelerate. So the test asks
    // for a finite path within the bound, not for an exact number of actives.

    // Oracles: the bound is reached, no variable leaves, every coefficient is finite, and before the
    // terminal step all actives share one level |z_j^H (y - Z b) - (lambda2 / p_m) sigma_g(j)|.
    constexpr Eigen::Index n = 16, p = 10, L = 20;
    std::mt19937_64 rng(27u);
    rnd::Normal gauss;
    auto draw = [&]() {
        return fx::draw_complex(gauss, rng) / std::sqrt(2.0);
    };

    ct::MatrixXcd X(n, p), D(n, L);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < p; ++j) { X(i, j) = draw(); }
        for (Eigen::Index j = 0; j < L; ++j) { D(i, j) = draw(); }
    }
    ct::VectorXcd y = ct::Scalar(3.0, 0.0) * X.col(0) -
                      ct::Scalar(2.0, 0.5) * X.col(1) +
                      ct::Scalar(1.0, -1.0) * X.col(2);
    for (Eigen::Index i = 0; i < n; ++i) { y(i) += 0.1 * draw(); }

    scaler::ZScoreScaler().fit_transform_inplace(X);
    scaler::ZScoreScaler().fit_transform_inplace(D);
    scaler::center_y_inplace(y);

    ct::VectorXi singleton_groups(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        singleton_groups(j) = static_cast<int>(j);
    }
    const double lambda2 = 0.5;

    ct::MatrixXcd X1 = X, D1 = D; ct::VectorXcd y1 = y;
    Eigen::Map<ct::MatrixXcd> Xm(X1.data(), n, p), Dm(D1.data(), n, L);
    Eigen::Map<ct::VectorXcd> ym(y1.data(), n);
    lars::CTSolverIENET native(Xm, Dm, ym, singleton_groups,
                               {.normalize = false, .intercept = false, .precentered = true, .lambda2 = lambda2});
    native.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    // Saturation reached (beyond the plain effective-n limit, so the
    // +M rank extension and the terminal branch were exercised). Every
    // step enters one variable, so the path has as many steps as actives.
    const std::size_t actives = native.get_actives().size();
    ASSERT_GE(actives, static_cast<std::size_t>(n) + 2u)
        << "rank bound not reached; retune the design seed";
    EXPECT_LE(actives, static_cast<std::size_t>(n - 1 + p)) << "at most n - 1 + M actives, M = p";
    EXPECT_EQ(native.get_num_steps(), actives) << "one entry per step, and no variable leaves";

    // Finite path
    namespace fpc = ctrex::utils::fp_classify;
    const ct::MatrixXcd bp = native.get_beta_path().dense();
    for (Eigen::Index c = 0; c < bp.cols(); ++c) {
        for (Eigen::Index r = 0; r < bp.rows(); ++r) {
            ASSERT_TRUE(fpc::isfinite(bp(r, c).real()) &&
                        fpc::isfinite(bp(r, c).imag()))
                << "non-finite path entry at (" << r << ", " << c << ")";
        }
    }

    // The largest and the smallest level |z_j^H (y - Z b) - (lambda2 / p_m) sigma_g(j)| of the actives at a knot
    ct::MatrixXcd Z(n, p + L);
    Z << X, D;
    const auto levels = [&](Eigen::Index k) {
        const ct::VectorXcd beta = bp.col(k);
        const ct::VectorXcd resid = y - Z * beta;
        ct::VectorXcd sigma = ct::VectorXcd::Zero(p);
        for (Eigen::Index j = 0; j < p + L; ++j) {
            sigma(j % p) += beta(j);  // dummies p+t share group t % p
        }
        double lo = std::numeric_limits<double>::max(), hi = 0.0;
        for (Eigen::Index j = 0; j < p + L; ++j) {
            if (std::abs(beta(j)) > 1e-12) {
                const double level = std::abs(Z.col(j).dot(resid) - lambda2 * sigma(j % p));
                lo = std::min(lo, level);
                hi = std::max(hi, level);
            }
        }
        return std::pair<double, double>(lo, hi);
    };

    // Equi-correlation invariant at every knot before the terminal step
    ASSERT_GT(bp.cols(), 4);
    for (Eigen::Index k = 1; k + 1 < bp.cols(); ++k) {
        const auto [lo, hi] = levels(k);
        EXPECT_LT((hi - lo) / std::max(hi, 1e-12), 1e-6)
            << "equi-correlation violated at knot " << k;
    }

    // The terminal step ends at level 0
    const double first_level = (Z.adjoint() * y).cwiseAbs().maxCoeff();
    EXPECT_LE(levels(bp.cols() - 1).second, 1e-10 * first_level) << "the terminal step was not taken";
}

} /* End of namespace ctrex::test::ctsolvers::ad::ienet */
