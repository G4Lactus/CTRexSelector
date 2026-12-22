#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include <ctrex_utils/datageneration/utils_datagen.hpp>
#include <ctrex_ml_methods/model_selection/ridge_cv.hpp>
#include <ctrex_ml_methods/ridge_regression/ridge.hpp>

namespace ridge = ctrex::ctrex_ml_methods::ridge_regression;
namespace ms = ctrex::ctrex_ml_methods::model_selection;
namespace datagen = ctrex::ctrex_utils::datageneration::datagen;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ml_methods {

class ComplexRidgeTest : public ::testing::Test {
protected:
    datagen::SyntheticCCGData tall_;   // n > p
    datagen::SyntheticCCGData wide_;   // n < p

    void SetUp() override {
        tall_ = datagen::generate_ccg_data(60, 10, 3);
        wide_ = datagen::generate_ccg_data(20, 50, 5);
    }
};

TEST_F(ComplexRidgeTest, PrimalSolvesNormalEquations) {
    const double lambda = 0.5;
    const ct::VectorXcd beta = ridge::RidgeSolver::solve(tall_.X, tall_.y, lambda);

    // Check (X^H X + lambda I) beta == X^H y
    ct::MatrixXcd A = tall_.X.adjoint() * tall_.X;
    A.diagonal().array() += ct::Scalar(lambda, 0.0);
    const ct::VectorXcd lhs = A * beta;
    const ct::VectorXcd rhs = tall_.X.adjoint() * tall_.y;
    EXPECT_TRUE(lhs.isApprox(rhs, 1e-8));
}

TEST_F(ComplexRidgeTest, DualMatchesPrimalInWideRegime) {
    const double lambda = 0.3;
    // Dual path (n < p) taken by solve(); compare against explicit primal
    const ct::VectorXcd beta_dual =
        ridge::RidgeSolver::solve(wide_.X, wide_.y, lambda);

    ct::MatrixXcd A = wide_.X.adjoint() * wide_.X;
    A.diagonal().array() += ct::Scalar(lambda, 0.0);
    const ct::VectorXcd beta_primal =
        A.ldlt().solve(wide_.X.adjoint() * wide_.y);

    EXPECT_TRUE(beta_dual.isApprox(beta_primal, 1e-8));
}

TEST_F(ComplexRidgeTest, LargeLambdaShrinksToZero) {
    const ct::VectorXcd beta =
        ridge::RidgeSolver::solve(tall_.X, tall_.y, 1e9);
    EXPECT_LT(beta.cwiseAbs().maxCoeff(), 1e-4);
}

TEST_F(ComplexRidgeTest, LambdaGridMatchesRDefinition) {
    const auto grid = ms::lambdaGrid(tall_.X, tall_.y, 1e-3, 100);

    ASSERT_EQ(grid.size(), 101);
    // Ascending
    for (Eigen::Index i = 1; i < grid.size(); ++i) {
        EXPECT_GT(grid(i), grid(i - 1));
    }
    // Largest value = max_j |x_j^H y| / n
    const double lambda_0 =
        (tall_.X.adjoint() * tall_.y).cwiseAbs().maxCoeff() /
        double(tall_.y.size());
    EXPECT_NEAR(grid(grid.size() - 1), lambda_0, 1e-12 * lambda_0);
    // Smallest value = epsilon * lambda_0
    EXPECT_NEAR(grid(0), 1e-3 * lambda_0, 1e-9 * lambda_0);
}

TEST_F(ComplexRidgeTest, LambdaCVSelectsReasonably) {
    const auto result = ms::lambdaCV(tall_.X, tall_.y, 1e-3, 50, 5, 42);

    ASSERT_EQ(result.lambdas.size(), 51);
    ASSERT_EQ(result.cv_errors.size(), 51);
    EXPECT_GT(result.best_lambda, 0.0);
    // 1-SE lambda is at least as large as the CV minimizer
    EXPECT_GE(result.lambda_1se, result.best_lambda);
    // All errors positive
    EXPECT_GT(result.cv_errors.minCoeff(), 0.0);
}

TEST_F(ComplexRidgeTest, FoldAssignmentIsBalanced) {
    const auto folds = ms::makeFoldAssignment(23, 5, 1);
    std::vector<int> hist(6, 0);
    for (int f : folds) {
        ASSERT_GE(f, 1);
        ASSERT_LE(f, 5);
        hist[static_cast<std::size_t>(f)]++;
    }
    // rep(1:5, length.out = 23): folds 1-3 get 5, folds 4-5 get 4
    for (int k = 1; k <= 5; ++k) {
        EXPECT_GE(hist[static_cast<std::size_t>(k)], 4);
        EXPECT_LE(hist[static_cast<std::size_t>(k)], 5);
    }
}

/** @brief lambdaGrid refuses a design without columns (no largest correlation) and a NaN epsilon. */
TEST_F(ComplexRidgeTest, LambdaGridRefusesADesignWithoutColumnsAndANaNEpsilon) {
    const ct::MatrixXcd no_columns(tall_.X.rows(), 0);
    EXPECT_THROW(ms::lambdaGrid(no_columns, tall_.y, 1e-3, 10), std::invalid_argument);
    EXPECT_THROW(ms::lambdaCV(no_columns, tall_.y, 1e-3, 10, 5, 1), std::invalid_argument);

    EXPECT_THROW(ms::lambdaGrid(tall_.X, tall_.y, std::numeric_limits<double>::quiet_NaN(), 10),
                 std::invalid_argument);
    EXPECT_THROW(ms::lambdaGrid(tall_.X, tall_.y, 0.0, 10), std::invalid_argument);
    EXPECT_THROW(ms::lambdaGrid(tall_.X, tall_.y, 1.0, 10), std::invalid_argument);
}

/** @brief makeFoldAssignment refuses fewer than 2 folds and more folds than rows; n folds for n rows is valid. */
TEST_F(ComplexRidgeTest, FoldAssignmentRefusesAFoldCountOutOfRange) {
    EXPECT_THROW(ms::makeFoldAssignment(10, 0, 1), std::invalid_argument);
    EXPECT_THROW(ms::makeFoldAssignment(10, 1, 1), std::invalid_argument);
    EXPECT_THROW(ms::makeFoldAssignment(10, -3, 1), std::invalid_argument);
    EXPECT_THROW(ms::makeFoldAssignment(10, 11, 1), std::invalid_argument);
    EXPECT_THROW(ms::makeFoldAssignment(0, 2, 1), std::invalid_argument);

    const auto folds = ms::makeFoldAssignment(10, 10, 1);
    std::vector<int> sorted(folds);
    std::sort(sorted.begin(), sorted.end());
    for (int k = 0; k < 10; ++k) {
        EXPECT_EQ(sorted[static_cast<std::size_t>(k)], k + 1);
    }
}

/** @brief The lambdaCV overload with a fold count refuses it before any fold is built. */
TEST_F(ComplexRidgeTest, LambdaCVRefusesAFoldCountOutOfRange) {
    const auto n = static_cast<int>(tall_.X.rows());
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, 1e-3, 10, 0, 1), std::invalid_argument);
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, 1e-3, 10, 1, 1), std::invalid_argument);
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, 1e-3, 10, n + 1, 1), std::invalid_argument);
    EXPECT_NO_THROW(ms::lambdaCV(tall_.X, tall_.y, 1e-3, 10, n, 1));
}

/** @brief A user-supplied fold vector is refused when it is empty, too short or too long, or holds an id below 1. */
TEST_F(ComplexRidgeTest, LambdaCVRefusesAMalformedFoldVector) {
    const auto n = static_cast<std::size_t>(tall_.X.rows());
    const std::vector<int> valid = ms::makeFoldAssignment(tall_.X.rows(), 5, 3);
    ASSERT_EQ(valid.size(), n);
    EXPECT_NO_THROW(ms::lambdaCV(tall_.X, tall_.y, valid, 1e-3, 10));

    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, std::vector<int>{}, 1e-3, 10), std::invalid_argument);
    // no rows and no fold ids: the length matches, the empty vector is refused before its largest id is read
    const ct::MatrixXcd no_rows(0, 3);
    const ct::VectorXcd no_entries(0);
    EXPECT_THROW(ms::lambdaCV(no_rows, no_entries, std::vector<int>{}, 1e-3, 10), std::invalid_argument);
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, std::vector<int>(valid.begin(), valid.end() - 1), 1e-3, 10),
                 std::invalid_argument);
    std::vector<int> longer(valid);
    longer.push_back(1);
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, longer, 1e-3, 10), std::invalid_argument);

    std::vector<int> with_zero(valid);
    with_zero[7] = 0;
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, with_zero, 1e-3, 10), std::invalid_argument);
    std::vector<int> with_negative(valid);
    with_negative[0] = -2;
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, with_negative, 1e-3, 10), std::invalid_argument);
}

/** @brief A fold vector with one fold, more folds than rows, or an unused id (an empty validation fold) is refused. */
TEST_F(ComplexRidgeTest, LambdaCVRefusesAFoldVectorWithAnEmptyOrMissingFold) {
    const auto n = static_cast<std::size_t>(tall_.X.rows());

    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, std::vector<int>(n, 1), 1e-3, 10), std::invalid_argument);

    std::vector<int> beyond_rows = ms::makeFoldAssignment(tall_.X.rows(), 5, 3);
    beyond_rows[4] = static_cast<int>(n) + 1;
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, beyond_rows, 1e-3, 10), std::invalid_argument);

    // ids 1 and 3 only: fold 2 has no row, so its validation error would be 0 / 0
    std::vector<int> gap(n);
    for (std::size_t i = 0; i < n; ++i) {
        gap[i] = (i % 2 == 0) ? 1 : 3;
    }
    EXPECT_THROW(ms::lambdaCV(tall_.X, tall_.y, gap, 1e-3, 10), std::invalid_argument);
}

} /* End of namespace ctrex::test::ml_methods */
