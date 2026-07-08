#include <gtest/gtest.h>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>

namespace stats = ctrex::ctrex_ml_methods::stats;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ml_methods {

class ComplexMomentsTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 6;

    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(n_, p_);
        dg::generate_dummies(X_, n_, p_, 11);
        // Non-zero means so centered vs uncentered moments differ
        X_.array() += ct::Scalar(0.7, -0.3);
    }
};

TEST_F(ComplexMomentsTest, HermitianSecondMomentMatchesDefinition) {
    const ct::MatrixXcd M = stats::hermitianSecondMoment(X_);

    // Hermitian symmetry and definition X^H X / (n - 1) on UNCENTERED data
    EXPECT_TRUE(M.isApprox(M.adjoint()));
    const ct::MatrixXcd expected = (X_.adjoint() * X_) / double(n_ - 1);
    EXPECT_TRUE(M.isApprox(expected));

    // Real, positive diagonal
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_NEAR(M(j, j).imag(), 0.0, 1e-12);
        EXPECT_GT(M(j, j).real(), 0.0);
    }
}

TEST_F(ComplexMomentsTest, CenteredCovarianceDiffersWithNonZeroMeans) {
    const ct::MatrixXcd M = stats::hermitianSecondMoment(X_);
    const ct::MatrixXcd C = stats::complexCovariance(X_);
    EXPECT_TRUE(C.isApprox(C.adjoint()));
    EXPECT_FALSE(M.isApprox(C, 1e-6));
}

TEST_F(ComplexMomentsTest, CorrelationHasUnitDiagonalAndBoundedModulus) {
    const auto corr = stats::complexCorrelation(stats::hermitianSecondMoment(X_));

    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_NEAR(corr(j, j).real(), 1.0, 1e-12);
        EXPECT_NEAR(corr(j, j).imag(), 0.0, 1e-12);
    }
    // |rho| <= 1 (Cauchy-Schwarz)
    EXPECT_LE(corr.cwiseAbs().maxCoeff(), 1.0 + 1e-10);
}

TEST_F(ComplexMomentsTest, DistanceMatrixProperties) {
    const ct::MatrixXd dist = stats::correlationDistanceMatrix(X_);

    EXPECT_TRUE(dist.isApprox(dist.transpose()));
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_DOUBLE_EQ(dist(j, j), 0.0);
    }
    EXPECT_GE(dist.minCoeff(), -1e-12);
    EXPECT_LE(dist.maxCoeff(), 1.0 + 1e-12);

    // A perfectly correlated pair (phase rotation only) has distance ~0
    ct::MatrixXcd X2 = X_;
    X2.col(1) = X2.col(0) * ct::Scalar(0.0, 2.0);  // scaled + 90 deg rotation
    const ct::MatrixXd dist2 = stats::correlationDistanceMatrix(X2);
    EXPECT_NEAR(dist2(0, 1), 0.0, 1e-10);
}

} /* End of namespace ctrex::test::ml_methods */
