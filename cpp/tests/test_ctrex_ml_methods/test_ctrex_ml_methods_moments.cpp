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

TEST_F(ComplexMomentsTest, DenormalizedMomentMatchesRawMoment) {
    // The rank-2 Gram correction must reproduce the raw second moment
    // exactly (up to rounding) from the normalized working matrix plus the
    // per-column affine parameters — without materializing the raw matrix.
    ct::VectorXcd means(p_);
    ct::VectorXd scales(p_);
    ct::MatrixXcd X_work = X_;
    for (Eigen::Index j = 0; j < p_; ++j) {
        means(j) = X_work.col(j).mean();
        X_work.col(j).array() -= means(j);
        scales(j) = X_work.col(j).norm();
        X_work.col(j) /= scales(j);
    }

    const ct::MatrixXcd from_working =
        stats::hermitianSecondMomentDenormalized(X_work, means, scales);
    const ct::MatrixXcd from_raw = stats::hermitianSecondMoment(X_);
    EXPECT_TRUE(from_working.isApprox(from_raw, 1e-12));

    // Zero means (no centering): pure diagonal rescaling of the working
    // moment.
    const ct::MatrixXcd no_center = stats::hermitianSecondMomentDenormalized(
        X_work, ct::VectorXcd::Zero(p_), scales);
    const ct::MatrixXcd expected =
        scales.asDiagonal() * stats::hermitianSecondMoment(X_work) *
        scales.asDiagonal();
    EXPECT_TRUE(no_center.isApprox(expected, 1e-12));
}

TEST_F(ComplexMomentsTest, CorrelationRejectsZeroVarianceColumn) {
    // A zero column makes the correlation 0/0; the NaNs used to propagate
    // silently into the clustering distance (the demo-07 crash class). This
    // is exactly what centering does to a constant column.
    ct::MatrixXcd X_dead = X_;
    X_dead.col(2).setZero();
    EXPECT_THROW(
        stats::complexCorrelation(stats::hermitianSecondMoment(X_dead)),
        std::invalid_argument);
    EXPECT_THROW(stats::correlationDistanceMatrix(X_dead),
                 std::invalid_argument);

    // A centered CONSTANT column is the canonical way to produce the zero
    // column: guard fires on it too.
    ct::MatrixXcd X_const = X_;
    X_const.col(4).setConstant(ct::Scalar(0.25, 0.0));
    X_const.col(4).array() -= X_const.col(4).mean();
    EXPECT_THROW(stats::correlationDistanceMatrix(X_const),
                 std::invalid_argument);
}

} /* End of namespace ctrex::test::ml_methods */
