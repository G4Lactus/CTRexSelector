#include <gtest/gtest.h>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ridge = ctrex::ml_methods::ridge;
namespace datagen = ctrex::utils::datageneration::datagen;
namespace ct = ctrex::utils::types;

namespace ctrex::test::ml_methods {

class ComplexRidgeTest : public ::testing::Test {
protected:
    datagen::SyntheticData tall_;   // n > p
    datagen::SyntheticData wide_;   // n < p

    void SetUp() override {
        tall_ = datagen::generate_data(60, 10, 3);
        wide_ = datagen::generate_data(20, 50, 5);
    }
};

TEST_F(ComplexRidgeTest, PrimalSolvesNormalEquations) {
    const double lambda = 0.5;
    const ct::VectorXcd beta = ridge::Ridge::solve(tall_.X, tall_.y, lambda);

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
        ridge::Ridge::solve(wide_.X, wide_.y, lambda);

    ct::MatrixXcd A = wide_.X.adjoint() * wide_.X;
    A.diagonal().array() += ct::Scalar(lambda, 0.0);
    const ct::VectorXcd beta_primal =
        A.ldlt().solve(wide_.X.adjoint() * wide_.y);

    EXPECT_TRUE(beta_dual.isApprox(beta_primal, 1e-8));
}

TEST_F(ComplexRidgeTest, LargeLambdaShrinksToZero) {
    const ct::VectorXcd beta =
        ridge::Ridge::solve(tall_.X, tall_.y, 1e9);
    EXPECT_LT(beta.cwiseAbs().maxCoeff(), 1e-4);
}

} /* End of namespace ctrex::test::ml_methods */
