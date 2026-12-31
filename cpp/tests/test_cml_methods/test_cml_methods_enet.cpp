#include <gtest/gtest.h>

#include <complex>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cutils/types/ctrex_types.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../support/complex_draws.hpp"

namespace ms = ctrex::cml_methods::model_selection;
namespace ridge = ctrex::cml_methods::ridge_regression;
namespace ct = ctrex::cutils::types;
namespace rnd = ctrex::cutils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ml_methods {

namespace {

// Fill an (n x p) complex matrix with independent CN(0,1)-ish entries.
ct::MatrixXcd random_complex(Eigen::Index n, Eigen::Index p, unsigned seed) {
    std::mt19937 gen(seed);
    rnd::Normal nd;
    ct::MatrixXcd M(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            M(i, j) = fx::draw_complex(nd, gen);
        }
    }
    return M;
}

// Center each column and scale it to unit population SD (sqrt(||xc||^2/n)).
void standardize_columns(ct::MatrixXcd& X) {
    const double inv_n = 1.0 / static_cast<double>(X.rows());
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        X.col(j).array() -= X.col(j).mean();
        const double sd = std::sqrt(X.col(j).squaredNorm() * inv_n);
        if (sd > 1e-12) { X.col(j) /= sd; }
    }
}

// Center and scale a complex vector to unit population SD.
void standardize_vector(ct::VectorXcd& y) {
    const double inv_n = 1.0 / static_cast<double>(y.size());
    y.array() -= y.mean();
    const double sd = std::sqrt(y.squaredNorm() * inv_n);
    if (sd > 1e-12) { y /= sd; }
}

}  // namespace

// ---------------------------------------------------------------------------
// alpha = 0 (ridge) reduces to the closed form of Ridge.
// With standardize=false, intercept=false, and y pre-standardized (y_scale=1),
// the CCD fixed point is (X^H X / n + lambda I) beta = X^H y / n, which is the
// system of Ridge::solve() with the penalty n * lambda.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, RidgeAlphaZeroMatchesClosedForm) {
    ct::MatrixXcd X = random_complex(40, 8, 11);
    standardize_columns(X);
    ct::VectorXcd y = random_complex(40, 1, 22).col(0);
    standardize_vector(y);

    const double lambda = 0.7;
    ct::VectorXd grid(1);
    grid(0) = lambda;

    // Tight CD tolerance: the closed-form comparison at 1e-7 must test the
    // fixed point, not the default stopping rule (max coordinate change
    // 1e-7 leaves ~1e-6 residual error on some instances).
    ms::ElasticNet en;
    en.fit(X, y, grid, /*alpha=*/0.0, /*standardize=*/false,
           /*intercept=*/false, /*max_iter=*/100000, /*tol=*/1e-12);

    const double n = static_cast<double>(X.rows());
    const ct::VectorXcd expected = ridge::Ridge::solve(X, y, n * lambda);

    EXPECT_TRUE(en.get_coef().col(0).isApprox(expected, 1e-7))
        << "CCD ridge deviates from the closed form of Ridge.";
}

// ---------------------------------------------------------------------------
// Complex KKT stationarity of the lasso solution (alpha = 1). In standardized
// space with y_scale = 1, the penalty l1 = lambda; active coords satisfy
// x_j^H r / n = l1 * (beta_j / |beta_j|) and inactive obey |x_j^H r / n| <= l1.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, LassoKKTStationarity) {
    ct::MatrixXcd X = random_complex(60, 12, 33);
    standardize_columns(X);
    // y from a sparse complex signal + noise, then standardized.
    ct::VectorXcd y = X.col(0) * ct::Scalar(1.5, -0.5) +
                      X.col(4) * ct::Scalar(-1.0, 1.0);
    y += 0.1 * random_complex(60, 1, 44).col(0);
    standardize_vector(y);

    const double n = static_cast<double>(X.rows());
    const double lambda_max = (X.adjoint() * y).cwiseAbs().maxCoeff() / n;
    const double lambda = 0.25 * lambda_max;
    ct::VectorXd grid(1);
    grid(0) = lambda;

    ms::ElasticNet en;
    en.fit(X, y, grid, /*alpha=*/1.0, /*standardize=*/false,
           /*intercept=*/false);

    const ct::VectorXcd beta = en.get_coef().col(0);
    const ct::VectorXcd r = y - X * beta;

    int num_active = 0;
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        const ct::Scalar c_j = X.col(j).dot(r) / n;  // x_j^H r / n
        const double mag = std::abs(beta(j));
        if (mag > 1e-6) {
            ++num_active;
            const ct::Scalar expected = lambda * (beta(j) / mag);
            EXPECT_LT(std::abs(c_j - expected), 1e-5)
                << "Active KKT stationarity violated at j = " << j;
        } else {
            EXPECT_LE(std::abs(c_j), lambda + 1e-6)
                << "Inactive KKT bound violated at j = " << j;
        }
    }
    EXPECT_GT(num_active, 0) << "Expected at least one active coordinate.";
}

// ---------------------------------------------------------------------------
// The lasso path starts empty at lambda_max and grows; the true signal becomes
// active; dev_ratio is a fraction in [0, 1] and non-decreasing along the path.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, LassoPathEmptyThenGrows) {
    ct::MatrixXcd X = random_complex(80, 15, 55);
    ct::VectorXcd y = X.col(2) * ct::Scalar(2.0, 1.0) +
                      X.col(9) * ct::Scalar(-1.5, 0.5);
    y += 0.05 * random_complex(80, 1, 66).col(0);

    ms::ElasticNet en;
    en.fit(X, y, /*alpha=*/1.0);  // auto grid, standardize + intercept

    // First lambda (largest): essentially the empty model.
    EXPECT_LT(en.get_coef().col(0).cwiseAbs().maxCoeff(), 1e-6);

    // Last fitted lambda: the true signal coordinates are active.
    const Eigen::Index last = en.get_coef().cols() - 1;
    EXPECT_GT(std::abs(en.get_coef()(2, last)), 1e-3);
    EXPECT_GT(std::abs(en.get_coef()(9, last)), 1e-3);

    const ct::VectorXd dr = en.get_dev_ratio();
    for (Eigen::Index l = 0; l < dr.size(); ++l) {
        EXPECT_GE(dr(l), -1e-9);
        EXPECT_LE(dr(l), 1.0 + 1e-9);
        if (l > 0) { EXPECT_GE(dr(l), dr(l - 1) - 1e-9); }
    }
}

// ---------------------------------------------------------------------------
// Validation and degenerate-input handling.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, ValidationAndDegenerateThrows) {
    ct::MatrixXcd X = random_complex(20, 5, 77);
    ct::VectorXcd y = random_complex(20, 1, 88).col(0);

    ms::ElasticNet en;

    ct::VectorXcd y_bad = random_complex(19, 1, 99).col(0);
    EXPECT_THROW(en.fit(X, y_bad), std::invalid_argument);       // size mismatch
    EXPECT_THROW(en.fit(X, y, 1.5), std::invalid_argument);      // alpha > 1
    EXPECT_THROW(en.fit(X, y, -0.1), std::invalid_argument);     // alpha < 0

    ct::VectorXd empty_grid(0);
    EXPECT_THROW(en.fit(X, y, empty_grid), std::invalid_argument);

    // Constant y with an intercept -> degenerate lambda_max anchor.
    ct::VectorXcd y_const = ct::VectorXcd::Constant(20, ct::Scalar(3.0, -1.0));
    EXPECT_THROW(en.fit(X, y_const, 1.0), std::runtime_error);
}

// ---------------------------------------------------------------------------
// A column without variation is not swept: at alpha = 1 its update would be 0 / 0.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, AColumnWithoutVariationKeepsTheCoefficientZero) {
    ct::MatrixXcd X = random_complex(30, 4, 5);
    const ct::VectorXcd y = X.col(0) + 0.1 * random_complex(30, 1, 6).col(0);
    X.col(2).setConstant(ct::Scalar(2.0, -1.0));
    ct::VectorXd grid(2);
    grid << 0.5, 0.1;
    for (const double alpha : {0.0, 0.5, 1.0}) {
        SCOPED_TRACE(alpha);
        ms::ElasticNet en;
        en.fit(X, y, grid, alpha);
        EXPECT_TRUE(en.get_converged());
        EXPECT_EQ(en.get_coef().row(2).cwiseAbs().maxCoeff(), 0.0);
        EXPECT_GT(std::abs(en.get_coef()(0, 1)), 0.5);
    }
}

// ---------------------------------------------------------------------------
// CV is deterministic under a fixed seed and lambda.1se >= lambda.min.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, DeterministicAndSelectsLambda) {
    ct::MatrixXcd X = random_complex(50, 6, 123);
    ct::VectorXcd y = X.col(1) * ct::Scalar(1.0, 1.0);
    y += 0.2 * random_complex(50, 1, 321).col(0);

    ms::ElasticNetCV cv_a, cv_b;
    cv_a.fit(X, y, /*alpha=*/0.0, /*n_folds=*/5, /*n_lambda=*/40,
             /*lambda_min_ratio=*/-1.0, /*seed=*/7);
    cv_b.fit(X, y, 0.0, 5, 40, -1.0, /*seed=*/7);

    EXPECT_TRUE(cv_a.get_cv_mse().isApprox(cv_b.get_cv_mse(), 1e-12));
    EXPECT_EQ(cv_a.get_index_min(), cv_b.get_index_min());
    EXPECT_EQ(cv_a.get_index_1se(), cv_b.get_index_1se());

    // Descending grid: 1SE index <= min index, so its lambda is >= lambda.min.
    EXPECT_LE(cv_a.get_index_1se(), cv_a.get_index_min());
    EXPECT_GE(cv_a.get_cv_1se(), cv_a.get_cv_min() - 1e-12);
}

TEST(ElasticNetCVTest, ValidationThrows) {
    ct::MatrixXcd X = random_complex(20, 5, 202);
    ct::VectorXcd y = random_complex(20, 1, 303).col(0);

    ms::ElasticNetCV cv;
    ct::VectorXcd y_bad = random_complex(19, 1, 404).col(0);
    EXPECT_THROW(cv.fit(X, y_bad), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 0.0, /*n_folds=*/1), std::invalid_argument);
    EXPECT_THROW(cv.fit(X, y, 0.0, /*n_folds=*/25), std::invalid_argument);
    EXPECT_THROW(cv.get_cv_min(), std::logic_error);  // not fitted
}

// ---------------------------------------------------------------------------
// A design without columns is refused before the automatic grid takes the
// largest entry of an empty vector, and a NaN alpha is refused.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, RefusesADesignWithoutColumnsAndANaNAlpha) {
    const ct::MatrixXcd no_columns(20, 0);
    const ct::VectorXcd y = random_complex(20, 1, 505).col(0);
    ms::ElasticNet en;
    EXPECT_THROW(en.fit(no_columns, y), std::invalid_argument);
    ct::VectorXd grid(2);
    grid << 1.0, 0.1;
    EXPECT_THROW(en.fit(no_columns, y, grid), std::invalid_argument);

    const ct::MatrixXcd X = random_complex(20, 5, 506);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(en.fit(X, y, nan), std::invalid_argument);
    EXPECT_THROW(en.fit(X, y, grid, nan), std::invalid_argument);
}

TEST(ElasticNetCVTest, RefusesADesignWithoutColumnsAndANaNAlpha) {
    const ct::MatrixXcd no_columns(20, 0);
    const ct::VectorXcd y = random_complex(20, 1, 507).col(0);
    ms::ElasticNetCV cv;
    EXPECT_THROW(cv.fit(no_columns, y), std::invalid_argument);

    const ct::MatrixXcd X = random_complex(20, 5, 508);
    EXPECT_THROW(cv.fit(X, y, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// A refit that throws after its checks leaves no fit behind: get_cv_min() refuses
// as before a first fit and no index of the earlier fit reads the new grid.
// A refit that its checks refuse changes nothing. A training fold below two
// rows is refused before the fold fits, with the text of ElasticNetCV.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, ARefitThatThrowsLeavesNoEarlierFit) {
    const ct::MatrixXcd X = random_complex(30, 6, 41);
    const ct::VectorXcd y = X * random_complex(6, 1, 42).col(0) + 0.3 * random_complex(30, 1, 43).col(0);
    // y orthogonal to every centered column (Hermitian products): degenerate grid anchor after the checks
    ct::MatrixXcd X_orth(4, 2);
    X_orth.col(0) << 1.0, 1.0, -1.0, -1.0;
    X_orth.col(1) << 1.0, -1.0, -1.0, 1.0;
    X_orth *= ct::Scalar(0.6, 0.8);
    ct::VectorXcd y_orth(4);
    y_orth << 1.0, -1.0, 1.0, -1.0;
    y_orth *= ct::Scalar(0.0, 1.0);

    ms::ElasticNetCV enet;
    enet.fit(X, y, 0.5, 5, 40);
    const double kept = enet.get_cv_min();
    const Eigen::Index kept_index = enet.get_index_min();
    try {
        enet.fit(X.topRows(3), y.head(3), 0.5, 2);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()), "ElasticNetCV: fit(): the smallest training fold, n - ceil(n / n_folds) "
                                         "rows, must have >= 2 rows. Got: n = 3, n_folds = 2, so 1.");
    }
    EXPECT_EQ(enet.get_cv_min(), kept);  // refused by the checks: the earlier fit stands
    EXPECT_EQ(enet.get_index_min(), kept_index);

    EXPECT_THROW(enet.fit(X_orth, y_orth, 0.5, 2, 3), std::runtime_error);
    EXPECT_THROW(enet.get_cv_min(), std::logic_error);
    EXPECT_THROW(enet.get_cv_1se(), std::logic_error);
    EXPECT_EQ(enet.get_lambdas().size(), 0);
    EXPECT_EQ(enet.get_cv_mse().size(), 0);
    EXPECT_EQ(enet.get_cv_sem().size(), 0);
    EXPECT_EQ(enet.get_index_min(), 0);
    EXPECT_EQ(enet.get_index_1se(), 0);

    enet.fit(X, y, 0.5, 5, 40);  // a later fit stands on its own
    EXPECT_EQ(enet.get_cv_min(), kept);
}

// ---------------------------------------------------------------------------
// One sweep is the smallest limit. A refit without a sweep is refused and the
// earlier fit stands.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, ARefitWithoutASweepLeavesTheEarlierFit) {
    const ct::MatrixXcd X = random_complex(30, 5, 511);
    const ct::VectorXcd y = X.col(1) + 0.3 * random_complex(30, 1, 512).col(0);
    ct::VectorXd grid(2);
    grid << 0.5, 0.1;
    ms::ElasticNet en;
    en.fit(X, y, grid, 1.0, true, true, /*max_iter=*/1);
    const ct::MatrixXcd kept = en.get_coef();
    EXPECT_GT(std::abs(kept(1, 1)), 0.5) << "one sweep moves the coefficients";
    EXPECT_THROW(en.fit(X, y, grid, 1.0, true, true, /*max_iter=*/0), std::invalid_argument);
    EXPECT_THROW(en.fit(X, y, 1.0, 20, -1.0, true, true, /*max_iter=*/0), std::invalid_argument);
    EXPECT_TRUE(en.get_coef().cwiseEqual(kept).all());

    ms::ElasticNetCV cv;
    cv.fit(X, y, 0.0, 5, 20);
    const double kept_min = cv.get_cv_min();
    EXPECT_THROW(cv.fit(X, y, 0.0, 5, 20, -1.0, 0, true, true, /*max_iter=*/0), std::invalid_argument);
    EXPECT_EQ(cv.get_cv_min(), kept_min);
}

// ---------------------------------------------------------------------------
// predict() refuses a design with another number of columns than the fit, with
// both counts, also before a first fit.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, PredictRefusesAnotherNumberOfColumns) {
    const ct::MatrixXcd X = random_complex(30, 6, 611);
    const ct::VectorXcd y = X.col(2) + 0.3 * random_complex(30, 1, 612).col(0);
    const auto refusal_of = [](const ms::ElasticNet& en, const ct::MatrixXcd& X_new) -> std::string {
        try {
            en.predict(X_new);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(no std::invalid_argument)";
    };
    const std::string text = "ElasticNet: predict(): X_new must have one column per coefficient of the fit. Got: ";

    ms::ElasticNet en;
    EXPECT_EQ(refusal_of(en, X), text + "6 columns and 0 coefficients.");
    en.fit(X, y, 1.0, 20);
    EXPECT_EQ(refusal_of(en, X.leftCols(4)), text + "4 columns and 6 coefficients.");
    EXPECT_EQ(refusal_of(en, random_complex(5, 9, 613)), text + "9 columns and 6 coefficients.");
    const ct::MatrixXcd predictions = en.predict(X.topRows(7));
    EXPECT_EQ(predictions.rows(), 7);
    EXPECT_EQ(predictions.cols(), en.get_coef().cols());
}

// ---------------------------------------------------------------------------
// The ridge solver refuses a NaN lambda.
// ---------------------------------------------------------------------------
TEST(RidgeTest, RefusesANaNLambda) {
    const ct::MatrixXcd X = random_complex(20, 5, 509);
    const ct::VectorXcd y = random_complex(20, 1, 510).col(0);
    EXPECT_THROW(ridge::Ridge::solve(X, y, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
    EXPECT_THROW(ridge::Ridge::solve(X, y, -1.0), std::invalid_argument);
    EXPECT_NO_THROW(ridge::Ridge::solve(X, y, 0.0));
}

}  // namespace ctrex::test::ml_methods
