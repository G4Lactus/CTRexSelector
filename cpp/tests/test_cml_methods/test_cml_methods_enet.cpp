#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cutils/types/ctrex_types.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../support/complex_draws.hpp"

namespace ms = ctrex::ml_methods::model_selection;
namespace ridge = ctrex::ml_methods::ridge;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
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

// The text of the std::invalid_argument that a fit throws, or "(accepted)".
template <class Fit>
std::string refusal_of(Fit&& fit) {
    try {
        fit();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(accepted)";
}

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr double inf_value = std::numeric_limits<double>::infinity();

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

// fit_grid() is the second name of the overload of fit() that takes a grid: the same path, bit for bit.
TEST(ElasticNetTest, FitGridIsTheOverloadWithAGrid) {
    const ct::MatrixXcd X = random_complex(30, 6, 51);
    const ct::VectorXcd y = X.col(1) + 0.2 * random_complex(30, 1, 52).col(0);
    const ct::VectorXd grid = (ct::VectorXd(3) << 0.05, 0.4, 0.1).finished();

    ms::ElasticNet by_overload, by_name;
    by_overload.fit(X, y, grid, /*alpha=*/0.5, /*standardize=*/false);
    by_name.fit_grid(X, y, grid, /*alpha=*/0.5, /*standardize=*/false);

    EXPECT_EQ(by_name.get_lambdas(), by_overload.get_lambdas());
    EXPECT_EQ(by_name.get_coef(), by_overload.get_coef());
    EXPECT_EQ(by_name.get_intercepts(), by_overload.get_intercepts());
    EXPECT_GT(by_name.get_coef().norm(), 0.0);
}

// fit() of the four elastic nets and fit_grid() return the object itself, so a chained call gives the numbers of
// separate calls, bit for bit.
TEST(ElasticNetTest, FitReturnsTheObjectInAllFourClasses) {
    const ct::MatrixXcd X = random_complex(30, 6, 61);
    const ct::VectorXcd y = X.col(1) + 0.2 * random_complex(30, 1, 62).col(0);
    const ct::VectorXd grid = (ct::VectorXd(3) << 0.4, 0.1, 0.05).finished();
    const ct::VectorXi groups = (ct::VectorXi(6) << 0, 0, 0, 1, 1, 1).finished();

    ms::ElasticNet path;
    EXPECT_EQ(&path.fit(X, y, /*alpha=*/0.5, /*n_lambda=*/20), &path);
    EXPECT_EQ(&path.fit(X, y, grid, /*alpha=*/0.5), &path);
    EXPECT_EQ(&path.fit_grid(X, y, grid, /*alpha=*/0.5), &path);
    ms::ElasticNetCV cv;
    EXPECT_EQ(&cv.fit(X, y, /*alpha=*/0.0, /*n_folds=*/5, /*n_lambda=*/20), &cv);
    ms::InformedElasticNet informed;
    EXPECT_EQ(&informed.fit(X, y, /*lambda2=*/0.5, groups, grid), &informed);
    ms::InformedElasticNetCV informed_cv;
    EXPECT_EQ(&informed_cv.fit(X, y, groups, /*n_folds=*/5, /*n_lambda2=*/6, /*lambda2_ratio=*/1e3, /*n_lambda1=*/6),
              &informed_cv);

    // The objects above hold the last of their separate calls. The chains start from new objects.
    ms::ElasticNet path_chained;
    EXPECT_EQ(path_chained.fit(X, y, 0.5, 20).fit_grid(X, y, grid, 0.5).get_coef(), path.get_coef());
    EXPECT_EQ(path_chained.get_intercepts(), path.get_intercepts());
    EXPECT_GT(path.get_coef().norm(), 0.0);
    ms::ElasticNetCV cv_chained;
    EXPECT_EQ(cv_chained.fit(X, y, 0.0, 5, 20).get_cv_1se(), cv.get_cv_1se());
    EXPECT_EQ(cv_chained.get_cv_mse(), cv.get_cv_mse());
    ms::InformedElasticNet informed_chained;
    EXPECT_EQ(informed_chained.fit(X, y, 0.5, groups, grid).get_coef(), informed.get_coef());
    EXPECT_GT(informed.get_coef().norm(), 0.0);
    ms::InformedElasticNetCV informed_cv_chained;
    EXPECT_EQ(informed_cv_chained.fit(X, y, groups, 5, 6, 1e3, 6).get_cv_1se(), informed_cv.get_cv_1se());
    EXPECT_EQ(informed_cv_chained.get_cv_mse_full(), informed_cv.get_cv_mse_full());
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

    enet.fit(X, y, 0.5, 5, 40, -1.0, 0, true, true, /*max_iter=*/1);
    EXPECT_GT(enet.get_num_nonconverged(), 0);
    EXPECT_THROW(enet.fit(X_orth, y_orth, 0.5, 2, 3), std::runtime_error);
    EXPECT_EQ(enet.get_num_nonconverged(), 0);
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
// An automatic grid has two values or more and descends to a positive one, and
// a tolerance is positive and finite. Another argument is refused with its
// value, and the earlier fit stands.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, TheAutomaticGridAndTheToleranceAreChecked) {
    const ct::MatrixXcd X = random_complex(30, 5, 711);
    const ct::VectorXcd y = X.col(1) + 0.3 * random_complex(30, 1, 712).col(0);
    ms::ElasticNet en;
    ms::ElasticNetCV cv;
    en.fit(X, y, 0.0, 2);
    cv.fit(X, y, 0.0, 5, 2);
    const ct::MatrixXcd kept = en.get_coef();
    const double kept_min = cv.get_cv_min();
    EXPECT_EQ(cv.get_lambdas().size(), 2);

    for (const Eigen::Index values : {1, 0, -3}) {
        const std::string text = "n_lambda must be >= 2. Got: " + std::to_string(values);
        EXPECT_EQ(refusal_of([&] { en.fit(X, y, 0.0, values); }), "ElasticNet: " + text);
        EXPECT_EQ(refusal_of([&] { cv.fit(X, y, 0.0, 5, values); }), "ElasticNetCV: fit(): " + text);
    }
    for (const auto& [ratio, got] : {std::pair{0.0, "0"}, std::pair{1.0, "1"}, std::pair{10.0, "10"},
                                     std::pair{nan_value, "NaN"}, std::pair{inf_value, "Inf"},
                                     std::pair{0x1p-1023, "1.1125369292536007e-308"}}) {
        const std::string text = std::string("lambda_min_ratio must be in (0, 1) and at least ") +
                                 "2.2250738585072014e-308, or negative for the automatic one. Got: " + got;
        EXPECT_EQ(refusal_of([&] { en.fit(X, y, 0.0, 20, ratio); }), "ElasticNet: " + text);
        EXPECT_EQ(refusal_of([&] { cv.fit(X, y, 0.0, 5, 20, ratio); }), "ElasticNetCV: fit(): " + text);
    }
    ct::VectorXd grid(1);
    grid << 0.5;
    for (const auto& [tol, got] : {std::pair{0.0, "0"}, std::pair{-1e-7, "-1e-07"}, std::pair{nan_value, "NaN"},
                                   std::pair{inf_value, "Inf"}}) {
        const std::string text = std::string("tol must be positive and finite. Got: ") + got;
        EXPECT_EQ(refusal_of([&] { en.fit(X, y, 0.0, 20, -1.0, true, true, 100, tol); }), "ElasticNet: " + text);
        EXPECT_EQ(refusal_of([&] { en.fit(X, y, grid, 0.0, true, true, 100, tol); }), "ElasticNet: " + text);
        EXPECT_EQ(refusal_of([&] { cv.fit(X, y, 0.0, 5, 20, -1.0, 0, true, true, 100, tol); }),
                  "ElasticNetCV: fit(): " + text);
    }
    EXPECT_TRUE(en.get_coef().cwiseEqual(kept).all());
    EXPECT_EQ(cv.get_cv_min(), kept_min);

    // A negative ratio stands for the automatic one, and a grid of the caller may hold one value
    ms::ElasticNet by_default;
    by_default.fit(X, y, 0.0, 20);
    en.fit(X, y, 0.0, 20, -3.0);
    EXPECT_TRUE(en.get_lambdas().cwiseEqual(by_default.get_lambdas()).all());
    EXPECT_EQ(refusal_of([&] { en.fit(X, y, grid, 0.0); }), "(accepted)");
    EXPECT_EQ(refusal_of([&] { en.fit(X, y, 0.0, 20, 0x1p-1022); }), "(accepted)") << "the smallest ratio";
}

// ---------------------------------------------------------------------------
// The CV counts the fits that stopped at max_iter, on the full data and on every
// fold. The folds follow the documented rule: a seeded shuffle, dealt in turn.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, CountsTheFitsWithoutConvergence) {
    const int n_folds = 4;
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{30, 6}, {12, 20}}) {
        const ct::MatrixXcd X = random_complex(n, p, 721);
        const ct::VectorXcd y = X.col(1) - X.col(3) + 0.3 * random_complex(n, 1, 722).col(0);
        for (const bool intercept : {true, false}) {
            ms::ElasticNetCV cv;  // refitted, so a count of the earlier fit must not stay
            EXPECT_EQ(cv.get_num_nonconverged(), 0) << "before a fit";
            for (const int max_iter : {1, 6, 100000}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", intercept " + std::to_string(intercept) + ", max_iter " +
                             std::to_string(max_iter));
                cv.fit(X, y, 0.0, n_folds, 20, 1e-3, /*seed=*/3, true, intercept, max_iter);

                ms::ElasticNet fit;
                fit.fit(X, y, 0.0, 20, 1e-3, true, intercept, max_iter);
                Eigen::Index expected = fit.get_num_nonconverged();
                std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
                std::iota(order.begin(), order.end(), Eigen::Index{0});
                std::mt19937 rng(3);
                rnd::shuffle(order.begin(), order.end(), rng);
                for (int f = 0; f < n_folds; ++f) {
                    std::vector<Eigen::Index> train;
                    for (Eigen::Index i = 0; i < n; ++i) {
                        if (i % n_folds != f) { train.push_back(order[static_cast<std::size_t>(i)]); }
                    }
                    std::sort(train.begin(), train.end());
                    fit.fit(X(train, Eigen::placeholders::all), y(train), cv.get_lambdas(), 0.0, true, intercept,
                            max_iter);
                    expected += fit.get_num_nonconverged();
                }
                EXPECT_EQ(cv.get_num_nonconverged(), expected);
                if (max_iter == 1) { EXPECT_EQ(expected, (n_folds + 1) * cv.get_lambdas().size()); }
                if (max_iter == 6) { EXPECT_GT(expected, 0); }
                if (max_iter == 100000) { EXPECT_EQ(expected, 0); }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// No test of the classes holds a unit: X or y times 2^-60 gives the same path
// and the same pick, where lambda carries the units of y.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, TheUnitsOfXAndYMoveNoPick) {
    const double tiny = 0x1p-60;
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{40, 12}, {14, 30}}) {
        const ct::MatrixXcd X = random_complex(n, p, 731);
        const ct::VectorXcd y = X.col(1) - X.col(3) + 0.5 * random_complex(n, 1, 732).col(0);
        const ct::MatrixXcd X_tiny = tiny * X;
        const ct::VectorXcd y_tiny = tiny * y;
        for (const bool intercept : {true, false}) {
            for (const double alpha : {0.0, 1.0}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", intercept " + std::to_string(intercept) + ", alpha " +
                             std::to_string(alpha));
                ms::ElasticNetCV cv, cv_X, cv_y;
                cv.fit(X, y, alpha, 4, 40, 1e-3, 5, true, intercept);
                cv_X.fit(X_tiny, y, alpha, 4, 40, 1e-3, 5, true, intercept);
                cv_y.fit(X, y_tiny, alpha, 4, 40, 1e-3, 5, true, intercept);
                EXPECT_NEAR(cv_X.get_cv_1se(), cv.get_cv_1se(), 1e-9 * cv.get_cv_1se());
                EXPECT_NEAR(cv_X.get_cv_min(), cv.get_cv_min(), 1e-9 * cv.get_cv_min());
                EXPECT_NEAR(cv_y.get_cv_1se() / tiny, cv.get_cv_1se(), 1e-9 * cv.get_cv_1se());
                EXPECT_NEAR(cv_y.get_cv_min() / tiny, cv.get_cv_min(), 1e-9 * cv.get_cv_min());

                // Columns that are not scaled carry their unit into lambda, once for the lasso and twice for the ridge
                ct::VectorXd grid(1);
                grid << 0.1;
                const ct::VectorXd grid_tiny = grid * (alpha == 0.0 ? tiny * tiny : tiny);
                ms::ElasticNet en, en_X;
                en.fit(X, y, grid, alpha, /*standardize=*/false, intercept);
                en_X.fit(X_tiny, y, grid_tiny, alpha, /*standardize=*/false, intercept);
                EXPECT_GT(en.get_coef().cwiseAbs().maxCoeff(), 0.1);
                EXPECT_TRUE((tiny * en_X.get_coef()).isApprox(en.get_coef(), 1e-12));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// With an intercept a constant column keeps the coefficient 0 and a constant y
// anchors no grid, whatever their units. What centering leaves of them is
// rounding, which is large beside a large mean.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, WhatIsConstantIsSeenInEveryUnit) {
    const std::string refusal = "ElasticNet: fit(): the lambda grid anchor is degenerate, because y is constant or "
                                "(nearly) orthogonal to X.";
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{40, 6}, {12, 20}}) {
        ct::MatrixXcd X = random_complex(n, p, 741);
        const ct::VectorXcd y = X.col(0) + 0.1 * random_complex(n, 1, 742).col(0);
        ct::VectorXd grid(2);
        grid << 0.5, 0.05;
        for (const double unit : {0x1p-60, 1.0, 1e9}) {
            SCOPED_TRACE("n = " + std::to_string(n) + ", unit " + std::to_string(unit));
            X.col(2).setConstant(unit * ct::Scalar(0.1, 0.7));
            for (const bool standardize : {true, false}) {
                for (const double alpha : {0.0, 1.0}) {
                    ms::ElasticNet en;
                    en.fit(X, y, grid, alpha, standardize);
                    EXPECT_EQ(en.get_coef().row(2).cwiseAbs().maxCoeff(), 0.0);
                    EXPECT_GT(std::abs(en.get_coef()(0, 1)), 0.1);
                }
            }
            const ct::VectorXcd constant = ct::VectorXcd::Constant(n, unit * ct::Scalar(0.1, 0.7));
            ms::ElasticNetCV cv;
            try {
                cv.fit(X, constant, 0.0, 4, 10);
                ADD_FAILURE() << "a constant y must be refused";
            } catch (const std::runtime_error& e) {
                EXPECT_EQ(std::string(e.what()), refusal);
            }
            EXPECT_NO_THROW(cv.fit(X, constant, 0.0, 4, 10, -1.0, 0, true, /*intercept=*/false));
        }

        // A y of the scale 1 around the mean 1e9 is not constant: the intercept takes the mean, and the pick stays
        ms::ElasticNetCV cv, cv_far;
        cv.fit(X, y, 0.0, 4, 50, 1e-3);
        cv_far.fit(X, (y.array() + ct::Scalar(1e9, 0.0)).matrix(), 0.0, 4, 50, 1e-3);
        EXPECT_NEAR(cv_far.get_cv_1se(), cv.get_cv_1se(), 1e-5 * cv.get_cv_1se());
    }

    // The largest lambda of a y in small units times a small ratio has no positive value left
    const ct::MatrixXcd X = random_complex(20, 4, 743);
    const ct::VectorXcd y = 1e-100 * X.col(0);
    ms::ElasticNet en;
    EXPECT_EQ(refusal_of([&] { en.fit(X, y, 1.0, 10, 1e-300); }).rfind(
                  "ElasticNet: fit(): the smallest lambda of the grid underflows to 0.", 0), 0u);
}

// ---------------------------------------------------------------------------
// The intercept takes the mean of a column, also one of 1e9 deviations: the
// column keeps its coefficient, and the CV its pick.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, AColumnWithALargeMeanKeepsItsCoefficient) {
    ct::VectorXd grid(2);
    grid << 0.5, 0.05;
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{40, 6}, {12, 20}}) {
        const ct::MatrixXcd X = random_complex(n, p, 751);
        const ct::VectorXcd y = X.col(0) + X.col(3) + 0.3 * random_complex(n, 1, 752).col(0);
        ct::MatrixXcd far = X;
        far.col(0).array() += ct::Scalar(1e9, 0.0);
        for (const bool standardize : {true, false}) {
            for (const double alpha : {0.0, 1.0}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", standardize " + std::to_string(standardize) + ", alpha " +
                             std::to_string(alpha));
                ms::ElasticNet en, en_far;
                en.fit(X, y, grid, alpha, standardize);
                en_far.fit(far, y, grid, alpha, standardize);
                EXPECT_GT(std::abs(en.get_coef()(0, 1)), 0.1);
                EXPECT_TRUE(en_far.get_coef().isApprox(en.get_coef(), 1e-5));
            }
        }
        ms::ElasticNetCV cv, cv_far;
        cv.fit(X, y, 0.0, 4, 50, 1e-3);
        cv_far.fit(far, y, 0.0, 4, 50, 1e-3);
        EXPECT_NEAR(cv_far.get_cv_1se(), cv.get_cv_1se(), 1e-5 * cv.get_cv_1se());
    }
}

// ---------------------------------------------------------------------------
// A y that is orthogonal to every column up to rounding anchors no grid. That
// needs n > p, because p > n random columns span every y.
// ---------------------------------------------------------------------------
TEST(ElasticNetCVTest, AResponseOrthogonalUpToRoundingIsRefused) {
    const Eigen::Index n = 40, p = 6;
    for (const bool intercept : {true, false}) {
        ct::MatrixXcd span(n, p + 1);
        span << ct::MatrixXcd::Ones(n, 1), random_complex(n, p, 761);
        const ct::MatrixXcd X = span.rightCols(p);
        const ct::MatrixXcd basis = Eigen::HouseholderQR<ct::MatrixXcd>(span).householderQ() *
                                    ct::MatrixXcd::Identity(n, p + 1);
        ct::VectorXcd y = random_complex(n, 1, 762).col(0);
        for (int round = 0; round < 3; ++round) { y -= (basis * (basis.adjoint() * y)).eval(); }
        ASSERT_GT((X.adjoint() * y).cwiseAbs().maxCoeff(), 0.0) << "rounding is left";
        ms::ElasticNetCV cv;
        EXPECT_THROW(cv.fit(X, y, 0.0, 4, 10, -1.0, 0, true, intercept), std::runtime_error);
        ms::ElasticNet en;
        EXPECT_THROW(en.fit(X, y, 1.0, 10, -1.0, true, intercept), std::runtime_error);
    }
}

// ---------------------------------------------------------------------------
// The mean of equal numbers rounds, and what centering then leaves of a
// constant y is no response: every coefficient is exactly 0.
// ---------------------------------------------------------------------------
TEST(ElasticNetTest, AConstantResponseWhoseMeanRoundsIsConstant) {
    ct::VectorXd grid(1);
    grid << 1e-3;
    int rounded = 0;
    for (Eigen::Index n = 3; n <= 60; ++n) {
        const ct::MatrixXcd X = random_complex(n, 4, 771);
        const ct::VectorXcd y = ct::VectorXcd::Constant(n, ct::Scalar(0.1, 0.7));
        if ((y.array() - y.mean()).matrix().norm() > 0.0) { ++rounded; }
        ms::ElasticNet en;
        en.fit(X, y, grid, /*alpha=*/0.0);
        EXPECT_EQ(en.get_coef().cwiseAbs().maxCoeff(), 0.0) << "n = " << n;
        EXPECT_THROW(en.fit(X, y, 0.0, 10), std::runtime_error) << "n = " << n;
    }
    EXPECT_GT(rounded, 5);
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
