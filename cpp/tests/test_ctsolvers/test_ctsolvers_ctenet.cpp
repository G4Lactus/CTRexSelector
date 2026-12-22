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
namespace fpc = ctrex::ctrex_utils::fp_classify;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctsolvers {

/**
 * @brief CT-ENET fixture: AR(1)-correlated design (drops exercised),
 * pre-standardized, real-degenerate or complex.
 *
 * The EN oracle is the KKT system of the equivalent augmented lasso: with
 * the augmented design [d2*Z; d1*d2*I] and coefficients beta_aug (solver
 * coordinates; the exported path is beta_orig = beta_aug / d2), the
 * augmented residual is
 *   r_obs  = y - d2^2 * Z * beta_orig,
 *   r_coef = -d1 * d2^2 * beta_orig,
 * and the EN correlation C_j = (x_j^H r_obs + d1 * r_coef(j)) * d2. On
 * real-degenerate data every nonzero coefficient must sit at the maximal
 * |C| (equicorrelation) with sign(beta_j) == sign(C_j) — gated STRICTLY
 * under the drop-recovery semantics (adopted 2026-08-15).
 */
class CTENETTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 15;
    static constexpr Eigen::Index num_dummies_ = 15;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;

    void buildData(bool real_valued, unsigned seed) {
        std::mt19937_64 rng(seed);
        rnd::Normal gauss;
        const double rho = 0.7;
        const double innov = std::sqrt(1.0 - rho * rho);

        auto draw = [&]() {
            return real_valued
                ? ct::Scalar(gauss(rng), 0.0)
                : fx::drawComplex(gauss, rng) / std::sqrt(2.0);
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
        const double amps[5] = {2.0, -1.5, 1.0, -1.0, 0.8};
        for (int k = 0; k < 5; ++k) {
            beta(k) = real_valued
                ? ct::Scalar(amps[k], 0.0)
                : ct::Scalar(amps[k], 0.0) *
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

    lars::CTENET_Solver makeEnet(double lambda2) {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTENET_Solver(Xm, Dm, ym, lambda2, /*normalize=*/false,
                                   /*intercept=*/false, /*verbose=*/false);
    }

    lars::CTLASSO_Solver makeLasso() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTLASSO_Solver(Xm, Dm, ym, /*normalize=*/false,
                                    /*intercept=*/false, /*verbose=*/false);
    }

    ct::MatrixXcd fullDesign() const {
        ct::MatrixXcd Z(n_, p_ + num_dummies_);
        Z << X_, D_;
        return Z;
    }

};

TEST_F(CTENETTest, Lambda2ZeroCollapsesToCTLASSO) {
    buildData(/*real_valued=*/false, /*seed=*/777u);

    auto enet = makeEnet(0.0);
    enet.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    auto lasso = makeLasso();
    lasso.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(enet.getActions(), lasso.getActions());
    EXPECT_TRUE(enet.getBetaPathSparse().dense().isApprox(
        lasso.getBetaPathSparse().dense(), 1e-10));
    EXPECT_EQ(enet.getNumRemovals(), lasso.getNumRemovals());
}

TEST_F(CTENETTest, RealPathSatisfiesENKKT) {
    buildData(/*real_valued=*/true, /*seed=*/20260815u);

    const double lambda2 = 0.5;
    const double d1 = std::sqrt(lambda2);
    const double d2 = 1.0 / std::sqrt(1.0 + lambda2);

    auto solver = makeEnet(lambda2);
    solver.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    ASSERT_GE(solver.getNumRemovals(), 1u)
        << "fixture produced no drops; weak coverage of the EN drop path";

    const ct::MatrixXcd Z = fullDesign();
    const Eigen::MatrixXcd path = solver.getBetaPathSparse().dense();
    ASSERT_GE(path.cols(), 3);

    const double corr_tol = 1e-8;
    const double beta_tol = 1e-10;

    for (Eigen::Index k = 1; k < path.cols(); ++k) {
        const ct::VectorXcd beta_orig = path.col(k);
        EXPECT_LE(beta_orig.imag().cwiseAbs().maxCoeff(), 1e-12)
            << "step " << k;

        // Augmented-lasso residuals in original-path coordinates
        const ct::VectorXcd r_obs = y_ - d2 * d2 * (Z * beta_orig);
        const ct::VectorXcd r_coef = -d1 * d2 * d2 * beta_orig;
        const ct::VectorXcd C =
            d2 * (Z.adjoint() * r_obs + d1 * r_coef);

        const double Cmax = C.cwiseAbs().maxCoeff();
        if (Cmax <= 1e-10) { continue; }

        for (Eigen::Index j = 0; j < beta_orig.size(); ++j) {
            if (std::abs(beta_orig(j)) <= beta_tol) { continue; }
            EXPECT_NEAR(std::abs(C(j)), Cmax, corr_tol * std::max(1.0, Cmax))
                << "step " << k << " variable " << j;
            if (std::abs(C(j)) <= 1e-10) { continue; }
            // STRICT — no re-entry exemption (drop-recovery semantics)
            EXPECT_GT(beta_orig(j).real() * C(j).real(), 0.0)
                << "step " << k << " variable " << j
                << ": sign(beta) != sign(C) — EN KKT violated";
        }
    }
}

TEST_F(CTENETTest, ComplexENSmoke) {
    buildData(/*real_valued=*/false, /*seed=*/777u);

    auto solver = makeEnet(0.5);
    solver.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(solver.getCountActiveDummies(), 3u);
    EXPECT_GT(solver.getNumSteps(), 0u);

    // Lambda path convention: initial entry + one per step, non-increasing
    const auto& lambda = solver.getLambda();
    ASSERT_EQ(lambda.size(), solver.getNumSteps() + 1);
    for (std::size_t k = 1; k < lambda.size(); ++k) {
        EXPECT_LE(lambda[k], lambda[k - 1] + 1e-12) << "step " << k;
    }

    // RSS weakly decreasing; alpha in [0, 1]; L1 norm positive
    const auto& rss = solver.getRSS();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }
    EXPECT_GE(solver.getAlpha(), 0.0);
    EXPECT_LE(solver.getAlpha(), 1.0);
    EXPECT_GT(solver.getL1Norm(), 0.0);

    // Augmented residual exposed (n + p_total)
    EXPECT_EQ(solver.getResiduals().size(), n_ + p_ + num_dummies_);
}

TEST_F(CTENETTest, RidgeLiftsActiveSetCap) {
    buildData(/*real_valued=*/false, /*seed=*/777u);

    // With lambda2 > 0 the full-rank cap is p_total, not effective_n_;
    // on this small design the full path activates every column.
    auto solver = makeEnet(1.0);
    solver.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(solver.getActives().size(),
              static_cast<std::size_t>(p_ + num_dummies_) -
                  solver.getDroppedIndices().size());
}

TEST_F(CTENETTest, SerializationAndWarmStartContinueIdentically) {
    buildData(/*real_valued=*/false, /*seed=*/777u);

    auto cold = makeEnet(0.5);
    cold.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    auto warm = makeEnet(0.5);
    warm.executeStep(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path =
        ::testing::TempDir() + "ctenet_checkpoint.bin";
    warm.save(path);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTENET_Solver::load(path, Xm, Dm);
    loaded.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.getNumSteps(), cold.getNumSteps());
    EXPECT_EQ(loaded.getActives(), cold.getActives());
    EXPECT_TRUE(loaded.getBetaPathSparse().dense().isApprox(
        cold.getBetaPathSparse().dense(), 1e-12));
}

TEST_F(CTENETTest, CpTakesTheNoiseVarianceOnACTENETObject) {
    // getCp(sigma_hat_sq) must be callable on a CTENET_Solver object, whose
    // getCp() override must not hide the base overload; both forms are called.
    buildData(/*real_valued=*/false, /*seed=*/777u);
    auto solver = makeEnet(0.5);
    solver.executeStep(/*T_stop=*/2, /*early_stop=*/true);

    const std::vector<double> cp = solver.getCp(2.0);
    const ctrex::ctsolvers::CTSolver_Base& base = solver;
    EXPECT_EQ(cp, base.getCp(2.0));
    ASSERT_EQ(cp.size(), solver.getRSS().size());
    // Cp_k = RSS_k / sigma^2 - n + 2 DoF_k: the noise variance enters through the RSS alone
    const std::vector<double> cp_unit = solver.getCp(1.0);
    for (std::size_t k = 0; k < cp.size(); ++k) {
        EXPECT_NEAR(cp_unit[k] - cp[k], solver.getRSS()[k] / 2.0, 1e-9 * solver.getRSS()[k]) << "step " << k;
    }

    // The no-argument form on the same object is the CT-ENET override (R enet rule)
    EXPECT_EQ(solver.getCp().size(), solver.getRSS().size());
}

TEST_F(CTENETTest, ANaNOrNegativeLambda2IsRefused) {
    buildData(/*real_valued=*/false, /*seed=*/777u);
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    for (const double bad : {fpc::quiet_nan(), -0.5, -std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(lars::CTENET_Solver(Xm, Dm, ym, bad, /*normalize=*/false, /*intercept=*/false,
                                         /*verbose=*/false),
                     std::invalid_argument) << "lambda2 = " << bad;
    }
}

TEST_F(CTENETTest, ARefusedLambda2LeavesTheDesignUntouched) {
    // Raw design (fixture data scaled by 2.5 and shifted by 1 + i), so that a
    // writer's standardization would move every entry
    buildData(/*real_valued=*/false, /*seed=*/777u);
    ct::MatrixXcd X = (2.5 * X_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd D = (2.5 * D_.array() + ct::Scalar(1.0, 1.0)).matrix();
    const ct::MatrixXcd X0 = X, D0 = D;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    auto sameBits = [](const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
        return std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
    };

    for (const double bad : {fpc::quiet_nan(), -0.5}) {
        EXPECT_THROW(lars::CTENET_Solver(Xm, Dm, ym, bad, /*normalize=*/true), std::invalid_argument)
            << "lambda2 = " << bad;
        EXPECT_TRUE(sameBits(X, X0)) << "a refused lambda2 = " << bad << " left X standardized";
        EXPECT_TRUE(sameBits(D, D0)) << "a refused lambda2 = " << bad << " left D standardized";
    }
}

} /* End of namespace ctrex::test::ctsolvers */
