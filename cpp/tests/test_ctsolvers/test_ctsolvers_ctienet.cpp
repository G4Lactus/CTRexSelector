#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>

#include "../support/complex_draws.hpp"

namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;
namespace fx = ctrex::test::support;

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
        rnd::Normal gauss;
        auto draw = [&]() {
            return fx::drawComplex(gauss, rng) / std::sqrt(2.0);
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

TEST_F(CTIENETTest, ANaNOrNegativeLambda2IsRefused) {
    namespace fpc = ctrex::ctrex_utils::fp_classify;
    auto Xm = mapX(); auto Dm = mapD(); auto ym = mapY();
    for (const double bad : {fpc::quiet_nan(), -0.5, -std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, bad, groups_, /*normalize=*/false,
                                          /*intercept=*/false, /*verbose=*/false),
                     std::invalid_argument) << "lambda2 = " << bad;
    }
}

TEST_F(CTIENETTest, ARefusedArgumentLeavesTheDesignUntouched) {
    // Raw design (fixture data scaled by 2.5 and shifted by 1 + i), so that a
    // writer's standardization would move every entry
    namespace fpc = ctrex::ctrex_utils::fp_classify;
    ct::MatrixXcd X = (2.5 * X_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd D = (2.5 * D_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd D_bad = D.leftCols(num_dummies_ - 1);  // L % p != 0
    const ct::MatrixXcd X0 = X, D0 = D, D_bad0 = D_bad;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm_bad(D_bad.data(), D_bad.rows(), D_bad.cols());
    auto ym = mapY();
    auto sameBits = [](const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
        return std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
    };

    Eigen::VectorXi bad_len(p_ - 1);
    bad_len.setZero();
    Eigen::VectorXi bad_neg = groups_;
    bad_neg(0) = -1;
    Eigen::VectorXi bad_gap = groups_;
    bad_gap(0) = 9;

    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, fpc::quiet_nan(), groups_, true), std::invalid_argument);
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, -0.5, groups_, true), std::invalid_argument);
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, 0.5, bad_len, true), std::invalid_argument);
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, 0.5, bad_neg, true), std::invalid_argument);
    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm, ym, 0.5, bad_gap, true), std::invalid_argument);
    EXPECT_TRUE(sameBits(X, X0)) << "a refused argument left X standardized";
    EXPECT_TRUE(sameBits(D, D0)) << "a refused argument left D standardized";

    EXPECT_THROW(lars::CTIENET_Solver(Xm, Dm_bad, ym, 0.5, groups_, true), std::invalid_argument);
    EXPECT_TRUE(sameBits(X, X0)) << "a refused layer count left X standardized";
    EXPECT_TRUE(sameBits(D_bad, D_bad0)) << "a refused layer count left D standardized";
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

TEST_F(CTIENETTest, RankBoundTakesTerminalStepAndStaysFinite) {
    // Rank-bound regime (complex analogue of the reference 4af971a rank-
    // bound tests): n = 16 rows against p + L = 30 columns saturates the
    // active set at max_actives_ = effective_n + M with singleton groups
    // (= 25 here). At the bound, joining must be disabled and the terminal
    // Cmax/A step taken (R-lars gamhat semantics): entry roots of spanned
    // columns degenerate to 0/0 there, and fp noise could otherwise end the
    // path at a phantom breakpoint or produce garbage steps.
    //
    // Seed choice (portable draws, scan of seeds 1..60 on 2026-08-25): about
    // half of the seeds end in the known ~1e13 rank-bound endgame (a
    // pre-existing numerics observation, native and augmented alike), the
    // other half stay O(1). Seed 1: 25 actives, 56 steps, first drop at
    // knot 20. The terminal MAGNITUDE is not asserted: the endgame is
    // chaotic under last-ulp differences (seed 1 ends at 2.3 on
    // arm64/Accelerate and at 2e11 on x86_64/OpenBLAS with the same draws);
    // finiteness is the platform-stable oracle.
    //
    // Oracles (validated against the solver's conventions):
    // - saturation is actually reached (else the branch never runs),
    // - the path terminates well within the step budget,
    // - every path coefficient stays finite, with a moderate terminal
    //   magnitude on this well-conditioned seed,
    // - the IEN equi-correlation invariant |z_j^H (y - Z b) -
    //   (lambda2/p_m) sigma_{g(j)}| equal across actives holds at every
    //   knot UP TO THE FIRST DROP. (After a drop it cannot hold: a complex
    //   coefficient's modulus minimum along the step is generically
    //   nonzero, so the drop jumps the fit — inherent to complex-domain
    //   drop semantics, unlike real drops at exact zero crossings.)
    constexpr Eigen::Index n = 16, p = 10, L = 20;
    std::mt19937_64 rng(1u);
    rnd::Normal gauss;
    auto draw = [&]() {
        return fx::drawComplex(gauss, rng) / std::sqrt(2.0);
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

    scaler::scaleXInPlace(X);
    scaler::scaleXInPlace(D);
    scaler::centerYInPlace(y);

    Eigen::VectorXi singleton_groups(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        singleton_groups(j) = static_cast<int>(j);
    }
    const double lambda2 = 0.5;

    ct::MatrixXcd X1 = X, D1 = D; ct::VectorXcd y1 = y;
    Eigen::Map<Eigen::MatrixXcd> Xm(X1.data(), n, p), Dm(D1.data(), n, L);
    Eigen::Map<Eigen::VectorXcd> ym(y1.data(), n);
    lars::CTIENET_Solver native(Xm, Dm, ym, lambda2, singleton_groups,
                                /*normalize=*/false, /*intercept=*/false,
                                /*verbose=*/false);
    native.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    // Saturation reached (beyond the plain effective-n limit, so the
    // +M rank extension and the terminal branch were exercised), and the
    // path terminated well inside the step budget (8 * max_actives).
    const auto& actions = native.getActions();
    std::size_t actives = 0, max_actives_seen = 0;
    Eigen::Index first_drop_knot = -1;
    for (std::size_t s = 0; s < actions.size(); ++s) {
        for (int action : actions[s]) {
            if (action > 0) { ++actives; }
            else if (action < 0) {
                --actives;
                if (first_drop_knot < 0) {
                    first_drop_knot = static_cast<Eigen::Index>(s) + 1;
                }
            }
        }
        max_actives_seen = std::max(max_actives_seen, actives);
    }
    ASSERT_GE(max_actives_seen, static_cast<std::size_t>(n) + 2u)
        << "rank bound not reached; retune the design seed";
    EXPECT_LT(native.getNumSteps(), 200u) << "step-budget runaway";

    // Finite path (see the seed note above for why no magnitude bound).
    namespace fpc = ctrex::ctrex_utils::fp_classify;
    const Eigen::MatrixXcd bp = native.getBetaPathSparse().dense();
    for (Eigen::Index c = 0; c < bp.cols(); ++c) {
        for (Eigen::Index r = 0; r < bp.rows(); ++r) {
            ASSERT_TRUE(fpc::isfinite(bp(r, c).real()) &&
                        fpc::isfinite(bp(r, c).imag()))
                << "non-finite path entry at (" << r << ", " << c << ")";
        }
    }

    // Equi-correlation invariant at every knot before the first drop.
    ASSERT_GT(first_drop_knot, 3) << "drops start too early on this seed";
    ct::MatrixXcd Z(n, p + L);
    Z << X, D;
    for (Eigen::Index k = 1; k < std::min<Eigen::Index>(first_drop_knot,
                                                        bp.cols()); ++k) {
        const ct::VectorXcd beta = bp.col(k);
        const ct::VectorXcd resid = y - Z * beta;
        ct::VectorXcd sigma = ct::VectorXcd::Zero(p);
        for (Eigen::Index j = 0; j < p + L; ++j) {
            sigma(j % p) += beta(j);  // dummies p+t share group t % p
        }
        double lo = std::numeric_limits<double>::max(), hi = 0.0;
        for (Eigen::Index j = 0; j < p + L; ++j) {
            if (std::abs(beta(j)) > 1e-12) {
                const double level = std::abs(Z.col(j).dot(resid) -
                                              lambda2 * sigma(j % p));
                lo = std::min(lo, level);
                hi = std::max(hi, level);
            }
        }
        EXPECT_LT((hi - lo) / std::max(hi, 1e-12), 1e-6)
            << "equi-correlation violated at knot " << k;
    }
}

} /* End of namespace ctrex::test::ctsolvers */
