#include <gtest/gtest.h>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_ml_methods/pca/pca.hpp>
#include <ctrex_ml_methods/svd/svd.hpp>

namespace svd = ctrex::ctrex_ml_methods::svd;
namespace pca = ctrex::ctrex_ml_methods::pca;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ml_methods {

class ComplexSVDTest : public ::testing::Test {
protected:
    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(40, 12);
        dg::generate_dummies(X_, 40, 12, 21);
    }
};

TEST_F(ComplexSVDTest, ReconstructionAndUnitarity) {
    const auto result = svd::SVDSolver::compute(X_);

    ASSERT_EQ(result.S.size(), 12);
    // Reconstruction X = U S V^H
    const ct::MatrixXcd reconstruction =
        result.U * result.S.asDiagonal() * result.V.adjoint();
    EXPECT_TRUE(reconstruction.isApprox(X_, 1e-9));

    // Thin factors have unitary columns
    EXPECT_TRUE((result.U.adjoint() * result.U)
                    .isApprox(ct::MatrixXcd::Identity(12, 12), 1e-9));
    EXPECT_TRUE((result.V.adjoint() * result.V)
                    .isApprox(ct::MatrixXcd::Identity(12, 12), 1e-9));

    // Singular values non-negative descending
    for (Eigen::Index i = 1; i < result.S.size(); ++i) {
        EXPECT_LE(result.S(i), result.S(i - 1));
    }
    EXPECT_GE(result.S(result.S.size() - 1), 0.0);
}

TEST_F(ComplexSVDTest, JacobiAndBDCAgreeOnSingularValues) {
    const auto small = svd::SVDSolver::compute(X_, /*jacobi_threshold=*/100);
    const auto large = svd::SVDSolver::compute(X_, /*jacobi_threshold=*/1);
    EXPECT_TRUE(small.S.isApprox(large.S, 1e-9));
}

TEST_F(ComplexSVDTest, PCADecorrelatesAndExplainsVariance) {
    const auto result = pca::PCA::compute(X_);

    // Scores are column-centered
    for (Eigen::Index j = 0; j < result.Z.cols(); ++j) {
        EXPECT_NEAR(std::abs(result.Z.col(j).mean()), 0.0, 1e-10);
    }

    // Total explained variance equals total (complex) variance of Xc
    ct::MatrixXcd Xc = X_;
    for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
        Xc.col(j).array() -= Xc.col(j).mean();
    }
    const double total_variance = Xc.squaredNorm() / double(X_.rows() - 1);
    EXPECT_NEAR(result.explained_variance.sum(), total_variance, 1e-8);

    // Component truncation keeps the leading components
    const auto reduced = pca::PCA::compute(X_, 3);
    EXPECT_EQ(reduced.Z.cols(), 3);
    EXPECT_EQ(reduced.V.cols(), 3);
    EXPECT_TRUE(reduced.explained_variance.isApprox(
        result.explained_variance.head(3), 1e-9));
}

} /* End of namespace ctrex::test::ml_methods */
