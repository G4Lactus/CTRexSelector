#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>

#include "../../support/complex_draws.hpp"

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace ct = ctrex::cutils::types;
namespace rnd = ctrex::cutils::random;
namespace fpc = ctrex::cutils::fp_classify;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctsolvers {

/**
 * @brief CT-ENET fixture: AR(1)-correlated design, pre-standardized,
 * real-degenerate or complex.
 *
 * The oracle is the LARS path of the augmented system: with
 * the augmented design [d2*Z; d1*d2*I] and coefficients beta_aug (solver
 * coordinates; the exported path is beta_orig = beta_aug / d2), the
 * augmented residual is
 *   r_obs  = y - d2^2 * Z * beta_orig,
 *   r_coef = -d1 * d2^2 * beta_orig,
 * and the EN correlation C_j = (x_j^H r_obs + d1 * r_coef(j)) * d2. Every
 * nonzero coefficient must sit at the maximal |C| (equal moduli), and no
 * variable leaves the active set.
 */
class CTENETTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 15;
    static constexpr Eigen::Index num_dummies_ = 15;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;

    void build_data(bool real_valued, unsigned seed) {
        std::mt19937_64 rng(seed);
        rnd::Normal gauss;
        const double rho = 0.7;
        const double innov = std::sqrt(1.0 - rho * rho);

        auto draw = [&]() {
            return real_valued
                ? ct::Scalar(gauss(rng), 0.0)
                : fx::draw_complex(gauss, rng) / std::sqrt(2.0);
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

        scaler::scale_X_in_place(X_);
        scaler::scale_X_in_place(D_);
        scaler::center_y_in_place(y_);
    }

    lars::CTSolverENET make_enet(double lambda2) {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverENET(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = lambda2});
    }

    lars::CTSolverLARS make_lars() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverLARS(Xm, Dm, ym, {.normalize = false, .intercept = false});
    }

    ct::MatrixXcd full_design() const {
        ct::MatrixXcd Z(n_, p_ + num_dummies_);
        Z << X_, D_;
        return Z;
    }

};

/** @brief At lambda2 = 0 the augmented system is the data, so the path is the one of CT-LARS. */
TEST_F(CTENETTest, AtLambda2ZeroThePathIsTheOneOfCTLARS) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto enet = make_enet(0.0);
    enet.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    auto lars_path = make_lars();
    lars_path.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(enet.get_actions(), lars_path.get_actions());
    EXPECT_TRUE(enet.get_beta_path().dense().isApprox(
        lars_path.get_beta_path().dense(), 1e-10));
    EXPECT_EQ(enet.get_num_removals(), 0u);
}

/** @brief CT-ENET follows the LARS path of the ridge-augmented system on complex data: one variable enters per
 *  step, none leaves, and after every step the active columns share the largest correlation modulus. */
TEST_F(CTENETTest, VariablesOnlyEnterAndTheActiveColumnsKeepOneLevel) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    const ct::MatrixXcd Z = full_design();

    for (const double lambda2 : {0.05, 0.5}) {
        const double d1 = std::sqrt(lambda2);
        const double d2 = 1.0 / std::sqrt(1.0 + lambda2);

        auto solver = make_enet(lambda2);
        solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);

        EXPECT_EQ(solver.get_num_removals(), 0u) << "lambda2 = " << lambda2;
        std::size_t entered = 0;
        for (const auto& step : solver.get_actions()) {
            ASSERT_EQ(step.size(), 1u) << "lambda2 = " << lambda2;
            EXPECT_GT(step.front(), 0) << "a variable left the active set, lambda2 = " << lambda2;
            ++entered;
        }
        EXPECT_EQ(entered, solver.get_actives().size());

        const Eigen::MatrixXcd path = solver.get_beta_path().dense();
        ASSERT_GE(path.cols(), 3);
        // The last step ends at correlation 0, so the level is compared up to the step before it
        for (Eigen::Index k = 1; k + 1 < path.cols(); ++k) {
            const ct::VectorXcd beta_orig = path.col(k);
            // The residual of the augmented system in the coordinates of the exported path
            const ct::VectorXcd r_obs = y_ - d2 * d2 * (Z * beta_orig);
            const ct::VectorXcd r_coef = -d1 * d2 * d2 * beta_orig;
            const ct::VectorXcd C = d2 * (Z.adjoint() * r_obs + d1 * r_coef);
            const double Cmax = C.cwiseAbs().maxCoeff();
            for (Eigen::Index j = 0; j < beta_orig.size(); ++j) {
                if (beta_orig(j) == ct::Scalar(0.0, 0.0)) { continue; }
                EXPECT_NEAR(std::abs(C(j)), Cmax, 1e-8 * std::max(1.0, Cmax))
                    << "lambda2 = " << lambda2 << ", step " << k << ", variable " << j;
            }
        }
    }
}

TEST_F(CTENETTest, ComplexENSmoke) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto solver = make_enet(0.5);
    solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(solver.get_num_active_dummies(), 3u);
    EXPECT_GT(solver.get_num_steps(), 0u);

    // Lambda path convention: initial entry + one per step, non-increasing
    const auto& lambda = solver.get_lambda();
    ASSERT_EQ(lambda.size(), solver.get_num_steps() + 1);
    for (std::size_t k = 1; k < lambda.size(); ++k) {
        EXPECT_LE(lambda[k], lambda[k - 1] + 1e-12) << "step " << k;
    }

    // RSS weakly decreasing; alpha in [0, 1]; L1 norm positive
    const auto& rss = solver.get_rss();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }
    EXPECT_GE(solver.get_alpha(), 0.0);
    EXPECT_LE(solver.get_alpha(), 1.0);
    EXPECT_GT(solver.get_l1_norm(), 0.0);

    // Augmented residual exposed (n + p_total)
    EXPECT_EQ(solver.get_residuals().size(), n_ + p_ + num_dummies_);
}

TEST_F(CTENETTest, RidgeLiftsActiveSetCap) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    // With lambda2 > 0 the full-rank cap is p_total, not effective_n_;
    // on this small design the full path activates every column.
    auto solver = make_enet(1.0);
    solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(solver.get_actives().size(),
              static_cast<std::size_t>(p_ + num_dummies_) -
                  solver.get_dropped_indices().size());
}

TEST_F(CTENETTest, SerializationAndWarmStartContinueIdentically) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto cold = make_enet(0.5);
    cold.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    auto warm = make_enet(0.5);
    warm.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path =
        ::testing::TempDir() + "ctenet_checkpoint.bin";
    warm.save(path);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTSolverENET::load(path, Xm, Dm);
    loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.get_num_steps(), cold.get_num_steps());
    EXPECT_EQ(loaded.get_actives(), cold.get_actives());
    EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(
        cold.get_beta_path().dense(), 1e-12));
}

TEST_F(CTENETTest, CpTakesTheNoiseVarianceOnACTENETObject) {
    // get_cp(sigma_hat_sq) must be callable on a CTSolverENET object, whose
    // get_cp() override must not hide the base overload; both forms are called.
    build_data(/*real_valued=*/false, /*seed=*/777u);
    auto solver = make_enet(0.5);
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    const std::vector<double> cp = solver.get_cp(2.0);
    const ctrex::ctsolvers::ad::CTSolverBase& base = solver;
    EXPECT_EQ(cp, base.get_cp(2.0));
    ASSERT_EQ(cp.size(), solver.get_rss().size());
    // Cp_k = RSS_k / sigma^2 - n + 2 DoF_k: the noise variance enters through the RSS alone
    const std::vector<double> cp_unit = solver.get_cp(1.0);
    for (std::size_t k = 0; k < cp.size(); ++k) {
        EXPECT_NEAR(cp_unit[k] - cp[k], solver.get_rss()[k] / 2.0, 1e-9 * solver.get_rss()[k]) << "step " << k;
    }

    // The no-argument form on the same object is the CT-ENET override (R enet rule)
    EXPECT_EQ(solver.get_cp().size(), solver.get_rss().size());
}

TEST_F(CTENETTest, ANaNOrNegativeLambda2IsRefused) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    for (const double bad : {fpc::quiet_nan(), -0.5, -std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(lars::CTSolverENET(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = bad}),
                     std::invalid_argument) << "lambda2 = " << bad;
    }
}

TEST_F(CTENETTest, ARefusedLambda2LeavesTheDesignUntouched) {
    // Raw design (fixture data scaled by 2.5 and shifted by 1 + i), so that a
    // writer's standardization would move every entry
    build_data(/*real_valued=*/false, /*seed=*/777u);
    ct::MatrixXcd X = (2.5 * X_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd D = (2.5 * D_.array() + ct::Scalar(1.0, 1.0)).matrix();
    const ct::MatrixXcd X0 = X, D0 = D;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    auto same_bits = [](const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
        return std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
    };

    for (const double bad : {fpc::quiet_nan(), -0.5}) {
        EXPECT_THROW(lars::CTSolverENET(Xm, Dm, ym, {.lambda2 = bad}), std::invalid_argument)
            << "lambda2 = " << bad;
        EXPECT_TRUE(same_bits(X, X0)) << "a refused lambda2 = " << bad << " left X standardized";
        EXPECT_TRUE(same_bits(D, D0)) << "a refused lambda2 = " << bad << " left D standardized";
    }
}

} /* End of namespace ctrex::test::ctsolvers */
