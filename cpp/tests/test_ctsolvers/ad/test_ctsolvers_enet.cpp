#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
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
namespace fpc = ctrex::utils::fp_classify;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctsolvers::ad::enet {

/**
 * @brief CT-ENET fixture: AR(1)-correlated design, pre-standardized,
 * real-degenerate or complex.
 *
 * The oracle is the LARS path of the augmented system: with
 * the augmented design [d2*Z; d1*d2*I] and the naive coefficients
 * b_j = beta_j / (1 + lambda2 / ||z_j||^2) of the exported path beta, the
 * augmented residual is
 *   r_obs  = y - Z * b,
 *   r_coef = -d1 * b,
 * and the EN correlation C_j = (x_j^H r_obs + d1 * r_coef(j)) * d2. Every
 * nonzero coefficient must sit at the maximal |C| (equal moduli), and no
 * variable leaves the active set.
 */
class CTSolverENETTest : public ::testing::Test {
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

    lars::CTSolverENET make_enet(double lambda2) {
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverENET(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = lambda2});
    }

    lars::CTSolverLARS make_lars() {
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverLARS(Xm, Dm, ym, {.normalize = false, .intercept = false});
    }

    ct::MatrixXcd full_design() const {
        ct::MatrixXcd Z(n_, p_ + num_dummies_);
        Z << X_, D_;
        return Z;
    }

    /** @brief The naive coefficients of a solver on these columns: the exported ones without their correction
     *  1 + lambda2 / ||z_j||^2. */
    ct::VectorXcd naive(const ct::VectorXcd& beta, double lambda2) const {
        const ct::VectorXd squared_norms = full_design().colwise().squaredNorm().transpose();
        return beta.array() / (1.0 + lambda2 / squared_norms.array()).cast<ct::Scalar>();
    }

};

/** @brief At lambda2 = 0 the augmented system is the data, so the path is the one of CT-LARS. */
TEST_F(CTSolverENETTest, AtLambda2ZeroThePathIsTheOneOfCTLARS) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto enet = make_enet(0.0);
    enet.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    auto lars_path = make_lars();
    lars_path.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    EXPECT_EQ(enet.get_actions(), lars_path.get_actions());
    EXPECT_TRUE(enet.get_beta_path().dense().isApprox(
        lars_path.get_beta_path().dense(), 1e-10));
}

/** @brief CT-ENET follows the LARS path of the ridge-augmented system on complex data: one variable enters per
 *  step, none leaves, and after every step the active columns share the largest correlation modulus. */
TEST_F(CTSolverENETTest, VariablesOnlyEnterAndTheActiveColumnsKeepOneLevel) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    const ct::MatrixXcd Z = full_design();

    for (const double lambda2 : {0.05, 0.5}) {
        const double d1 = std::sqrt(lambda2);
        const double d2 = 1.0 / std::sqrt(1.0 + lambda2);

        auto solver = make_enet(lambda2);
        solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);

        std::size_t entered = 0;
        for (const auto& step : solver.get_actions()) {
            ASSERT_EQ(step.size(), 1u) << "lambda2 = " << lambda2;
            EXPECT_GT(step.front(), 0) << "a variable left the active set, lambda2 = " << lambda2;
            ++entered;
        }
        EXPECT_EQ(entered, solver.get_actives().size());

        const ct::MatrixXcd path = solver.get_beta_path().dense();
        ASSERT_GE(path.cols(), 3);
        // The last step ends at correlation 0, so the level is compared up to the step before it
        for (Eigen::Index k = 1; k + 1 < path.cols(); ++k) {
            const ct::VectorXcd beta_orig = path.col(k);
            // The residual of the augmented system
            const ct::VectorXcd b = naive(beta_orig, lambda2);
            const ct::VectorXcd r_obs = y_ - Z * b;
            const ct::VectorXcd r_coef = -d1 * b;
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

TEST_F(CTSolverENETTest, ComplexENSmoke) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto solver = make_enet(0.5);
    solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(solver.get_num_active_dummies(), 3u);
    EXPECT_GT(solver.get_num_steps(), 0u);

    // Lambda path: one knot per step, non-increasing
    const auto& lambda = solver.get_lambda();
    ASSERT_EQ(lambda.size(), solver.get_num_steps());
    for (std::size_t k = 1; k < lambda.size(); ++k) {
        EXPECT_LE(lambda[k], lambda[k - 1] + 1e-12) << "step " << k;
    }

    // RSS weakly decreasing; alpha in [0, 1]
    const auto& rss = solver.get_rss();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }
    EXPECT_GE(solver.get_alpha(), 0.0);
    EXPECT_LE(solver.get_alpha(), 1.0);

    // The residuals of the n data rows: their squared norm is the RSS of the last step
    ASSERT_EQ(solver.get_residuals().size(), n_);
    EXPECT_NEAR(solver.get_residuals().squaredNorm(), rss.back(), 1e-12 * rss.back());
}

/** @brief RSS and get_residuals() belong to the fit of the naive elastic net: the residuals of the n data rows
 *  are y - Z * b with the naive coefficients b, after a few steps and along the full path. get_beta() holds the
 *  corrected coefficients, whose own fit lies off these residuals. The columns have norm 2. */
TEST_F(CTSolverENETTest, TheResidualsBelongToTheNaiveFit) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    for (ct::MatrixXcd* M : {&X_, &D_}) { *M = 2.0 * M->colwise().normalized(); }
    const ct::MatrixXcd Z = full_design();
    for (const double lambda2 : {0.1, 1.0}) {
        for (const std::size_t T_stop : {std::size_t{3}, std::size_t{0}}) {
            auto solver = make_enet(lambda2);
            solver.execute_step(T_stop, /*early_stop=*/T_stop != 0);
            const std::string where = "lambda2 " + std::to_string(lambda2) + ", T_stop " + std::to_string(T_stop);
            const ct::VectorXcd residuals = solver.get_residuals();
            ASSERT_EQ(residuals.size(), n_) << where;
            const ct::VectorXcd beta = solver.get_beta(-1);
            EXPECT_LT((residuals - (y_ - Z * naive(beta, lambda2))).norm(), 1e-12 * y_.norm()) << where;
            EXPECT_GT((residuals - (y_ - Z * beta)).norm(), 1e-3 * y_.norm()) << where;
            EXPECT_NEAR(residuals.squaredNorm(), solver.get_rss().back(), 1e-12 * solver.get_rss().front()) << where;
        }
    }
}

/** @brief get_lambda() holds one knot per step, the level at its start, as CT-LARS does: none before a step,
 *  the largest correlation first, the knots of CT-LARS at lambda2 = 0, and one per step along a full path. */
TEST_F(CTSolverENETTest, TheLambdaPathHoldsOneKnotPerStep) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto untouched = make_enet(0.5);
    EXPECT_TRUE(untouched.get_lambda().empty());
    EXPECT_EQ(untouched.get_alpha(), 1.0);

    // The first knot: the largest correlation modulus of the columns with y, at every lambda2
    const double lambda2 = 0.5;
    auto first = make_enet(lambda2);
    first.execute_step(/*T_stop=*/1, /*early_stop=*/true);
    const double level = (full_design().adjoint() * y_).cwiseAbs().maxCoeff();
    ASSERT_FALSE(first.get_lambda().empty());
    EXPECT_NEAR(first.get_lambda().front(), level, 1e-12 * level);

    // At lambda2 = 0 the path is the one of CT-LARS, knot for knot
    auto plain = make_enet(0.0);
    auto lars_path = make_lars();
    plain.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    lars_path.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    ASSERT_EQ(plain.get_num_steps(), lars_path.get_num_steps());
    ASSERT_EQ(plain.get_lambda().size(), lars_path.get_lambda().size());
    for (std::size_t k = 0; k < lars_path.get_lambda().size(); ++k) {
        EXPECT_NEAR(plain.get_lambda()[k], lars_path.get_lambda()[k], 1e-10 * lars_path.get_lambda().front()) << k;
    }

    // A full path: every step has its knot, the knots fall, and the path ends at level 0
    auto full = make_enet(0.05);
    full.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    const std::vector<double>& knots = full.get_lambda();
    EXPECT_EQ(knots.size(), full.get_num_steps());
    EXPECT_EQ(full.get_rss().size(), full.get_num_steps() + 1);
    for (std::size_t k = 1; k < knots.size(); ++k) { EXPECT_LE(knots[k], knots[k - 1]) << "step " << k; }
    EXPECT_LT(full.get_alpha(), 1e-8);
}

/** @brief get_alpha() reads the current lambda1, which is kept apart from the knots: after k steps it is the
 *  level that the path reached, the knot of step k + 1, and not the knot at the start of step k. */
TEST_F(CTSolverENETTest, AlphaReadsTheCurrentLambda1) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    for (const double lambda2 : {0.05, 0.5}) {
        // The knots of the full path, and runs that stop at T dummies after k steps
        auto full = make_enet(lambda2);
        full.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        const std::vector<double> knots = full.get_lambda();
        std::size_t stops_checked = 0;
        for (const std::size_t T_stop : {1u, 2u, 3u, 5u, 8u}) {
            auto stopped = make_enet(lambda2);
            stopped.execute_step(T_stop, /*early_stop=*/true);
            const std::size_t k = stopped.get_num_steps();
            ASSERT_GE(k, 1u);
            if (k >= knots.size()) { continue; }
            ++stops_checked;
            EXPECT_NEAR(stopped.get_alpha(), knots[k] / (knots[k] + lambda2), 1e-9)
                << "lambda2 = " << lambda2 << ", T_stop = " << T_stop;
            EXPECT_GT(knots[k - 1] / (knots[k - 1] + lambda2) - stopped.get_alpha(), 1e-6)
                << "not the last knot, lambda2 = " << lambda2 << ", T_stop = " << T_stop;
        }
        EXPECT_GE(stops_checked, 4u) << "lambda2 = " << lambda2;
    }
}

/** @brief Mallows' Cp of CT-ENET follows the rule of the solver base: the residual variance of the last
 *  step with free degrees, also where the number of columns exceeds the rows, and at lambda2 = 0 the Cp of
 *  CT-LARS. */
TEST_F(CTSolverENETTest, CpFollowsTheRuleOfTheBase) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    auto solver = make_enet(0.5);
    solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    const auto& rss = solver.get_rss();
    const auto& dof = solver.get_dof();
    const auto n = static_cast<double>(n_);
    const double residual_variance = rss.back() / (n - static_cast<double>(dof.back()));
    const std::vector<double> cp = solver.get_cp();
    ASSERT_EQ(cp.size(), rss.size());
    for (std::size_t k = 0; k < cp.size(); ++k) {
        const double expected = rss[k] / residual_variance - n + 2.0 * static_cast<double>(dof[k]);
        EXPECT_NEAR(cp[k], expected, 1e-9 * (1.0 + std::abs(expected))) << "step " << k;
    }

    // More columns than rows: the rule of the base still gives numbers (30 columns, 20 rows)
    X_.conservativeResize(20, Eigen::NoChange);
    D_.conservativeResize(20, Eigen::NoChange);
    y_.conservativeResize(20);
    auto wide = make_enet(0.5);
    wide.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    for (const double value : wide.get_cp()) { EXPECT_TRUE(fpc::isfinite(value)); }

    build_data(/*real_valued=*/false, /*seed=*/777u);
    auto plain = make_enet(0.0);
    auto lars_path = make_lars();
    plain.execute_step(/*T_stop=*/3, /*early_stop=*/true);
    lars_path.execute_step(/*T_stop=*/3, /*early_stop=*/true);
    const std::vector<double> cp_plain = plain.get_cp();
    const std::vector<double> cp_lars = lars_path.get_cp();
    ASSERT_EQ(cp_plain.size(), cp_lars.size());
    for (std::size_t k = 0; k < cp_lars.size(); ++k) {
        EXPECT_NEAR(cp_plain[k], cp_lars[k], 1e-8 * (1.0 + std::abs(cp_lars[k]))) << "step " << k;
    }
}

TEST_F(CTSolverENETTest, RidgeLiftsActiveSetCap) {
    // 20 rows and 30 columns: at lambda2 = 0 no more columns are active than the design has rows, and the ridge
    // lifts that bound to the number of columns, so the full path goes on beyond the rows.
    build_data(/*real_valued=*/false, /*seed=*/777u);
    constexpr Eigen::Index rows = 20;
    X_ = X_.topRows(rows).eval();
    D_ = D_.topRows(rows).eval();
    y_ = y_.head(rows).eval();
    scaler::ZScoreScaler().fit_transform_inplace(X_);
    scaler::ZScoreScaler().fit_transform_inplace(D_);
    scaler::center_y_inplace(y_);

    auto without_ridge = make_enet(0.0);
    without_ridge.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    EXPECT_LE(without_ridge.get_actives().size(), static_cast<std::size_t>(rows));

    auto with_ridge = make_enet(1.0);
    with_ridge.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    EXPECT_GT(with_ridge.get_actives().size(), static_cast<std::size_t>(rows));
}

TEST_F(CTSolverENETTest, SerializationAndWarmStartContinueIdentically) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto cold = make_enet(0.5);
    cold.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    auto warm = make_enet(0.5);
    warm.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path =
        ::testing::TempDir() + "ctenet_checkpoint.bin";
    warm.save(path);

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTSolverENET::load(path, Xm, Dm);
    loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.get_num_steps(), cold.get_num_steps());
    EXPECT_EQ(loaded.get_actives(), cold.get_actives());
    EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(
        cold.get_beta_path().dense(), 1e-12));

    // The archive keeps the knots and the current lambda1 apart: a loaded solver reports both as saved,
    // and the continued run ends with the knots and the alpha of the run in one piece
    auto reloaded = lars::CTSolverENET::load(path, Xm, Dm);
    EXPECT_EQ(reloaded.get_lambda(), warm.get_lambda());
    EXPECT_EQ(reloaded.get_alpha(), warm.get_alpha());
    ASSERT_EQ(loaded.get_lambda().size(), cold.get_lambda().size());
    for (std::size_t k = 0; k < cold.get_lambda().size(); ++k) {
        EXPECT_NEAR(loaded.get_lambda()[k], cold.get_lambda()[k], 1e-12 * cold.get_lambda().front()) << k;
    }
    EXPECT_NEAR(loaded.get_alpha(), cold.get_alpha(), 1e-12);
}

TEST_F(CTSolverENETTest, CpTakesTheNoiseVarianceOnACTENETObject) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    auto solver = make_enet(0.5);
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    const std::vector<double> cp = solver.get_cp(2.0);
    ASSERT_EQ(cp.size(), solver.get_rss().size());
    // Cp_k = RSS_k / sigma^2 - n + 2 DoF_k: the noise variance enters through the RSS alone
    const std::vector<double> cp_unit = solver.get_cp(1.0);
    for (std::size_t k = 0; k < cp.size(); ++k) {
        EXPECT_NEAR(cp_unit[k] - cp[k], solver.get_rss()[k] / 2.0, 1e-9 * solver.get_rss()[k]) << "step " << k;
    }

    // The form without an argument has one entry per step as well
    EXPECT_EQ(solver.get_cp().size(), solver.get_rss().size());
}

} /* End of namespace ctrex::test::ctsolvers::ad::enet */
