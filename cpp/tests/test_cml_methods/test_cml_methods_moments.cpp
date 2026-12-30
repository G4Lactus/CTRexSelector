#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/stats/complex_moments.hpp>

namespace stats = ctrex::cml_methods::stats;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace ct = ctrex::cutils::types;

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
    const ct::MatrixXcd M = stats::hermitian_second_moment(X_);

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
    const ct::MatrixXcd M = stats::hermitian_second_moment(X_);
    const ct::MatrixXcd C = stats::complex_covariance(X_);
    EXPECT_TRUE(C.isApprox(C.adjoint()));
    EXPECT_FALSE(M.isApprox(C, 1e-6));

    // The definition: (X - mean)^H (X - mean) / (n - 1)
    const ct::MatrixXcd centered = X_.rowwise() - X_.colwise().mean();
    EXPECT_TRUE(C.isApprox((centered.adjoint() * centered) / double(n_ - 1), 1e-12));
}

TEST_F(ComplexMomentsTest, CorrelationHasUnitDiagonalAndBoundedModulus) {
    const auto corr = stats::complex_corr(stats::hermitian_second_moment(X_));

    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_NEAR(corr(j, j).real(), 1.0, 1e-12);
        EXPECT_NEAR(corr(j, j).imag(), 0.0, 1e-12);
    }
    // |rho| <= 1 (Cauchy-Schwarz)
    EXPECT_LE(corr.cwiseAbs().maxCoeff(), 1.0 + 1e-10);
}

TEST_F(ComplexMomentsTest, DistanceMatrixProperties) {
    const ct::MatrixXd dist = stats::corr_distance_matrix(X_);

    EXPECT_TRUE(dist.isApprox(dist.transpose()));
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_DOUBLE_EQ(dist(j, j), 0.0);
    }
    EXPECT_GE(dist.minCoeff(), -1e-12);
    EXPECT_LE(dist.maxCoeff(), 1.0 + 1e-12);

    // A perfectly correlated pair (phase rotation only) has distance ~0
    ct::MatrixXcd X2 = X_;
    X2.col(1) = X2.col(0) * ct::Scalar(0.0, 2.0);  // scaled + 90 deg rotation
    const ct::MatrixXd dist2 = stats::corr_distance_matrix(X2);
    EXPECT_NEAR(dist2(0, 1), 0.0, 1e-10);
}

TEST_F(ComplexMomentsTest, CorrelationRejectsZeroVarianceColumn) {
    // A zero column makes the correlation 0/0; the NaNs used to propagate
    // silently into the clustering distance (the demo-07 crash class). This
    // is exactly what centering does to a constant column.
    ct::MatrixXcd X_dead = X_;
    X_dead.col(2).setZero();
    EXPECT_THROW(
        stats::complex_corr(stats::hermitian_second_moment(X_dead)),
        std::invalid_argument);
    EXPECT_THROW(stats::corr_distance_matrix(X_dead),
                 std::invalid_argument);

    // A centered CONSTANT column is the canonical way to produce the zero
    // column: guard fires on it too.
    ct::MatrixXcd X_const = X_;
    X_const.col(4).setConstant(ct::Scalar(0.25, 0.0));
    X_const.col(4).array() -= X_const.col(4).mean();
    EXPECT_THROW(stats::corr_distance_matrix(X_const),
                 std::invalid_argument);

    // A constant whose mean is not exact leaves a rounding residue and no zero column. It is refused as well.
    for (const ct::Scalar constant : {ct::Scalar(0.1, 0.0), ct::Scalar(0.3, 0.0), ct::Scalar(1.0 / 3.0, 0.7),
                                      ct::Scalar(1.6, 1.2)}) {
        ct::MatrixXcd X_residue = X_;
        X_residue.col(4).setConstant(constant);
        X_residue.col(4).array() -= X_residue.col(4).mean();
        EXPECT_THROW(stats::corr_distance_matrix(X_residue), std::invalid_argument) << constant;
    }

    // A variance that is not finite is refused as well
    ct::MatrixXcd cov = stats::hermitian_second_moment(X_);
    cov(1, 1) = ct::Scalar(std::numeric_limits<double>::infinity(), 0.0);
    EXPECT_THROW(stats::complex_corr(cov), std::invalid_argument);
    cov(1, 1) = ct::Scalar(std::numeric_limits<double>::quiet_NaN(), 0.0);
    EXPECT_THROW(stats::complex_corr(cov), std::invalid_argument);

    // The text names the column and both causes of a small variance
    try {
        stats::complex_corr(stats::hermitian_second_moment(X_dead));
        ADD_FAILURE() << "a zero column must be refused";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(),
                     "complex_corr: column 2 (0-based) has a variance that is not finite or at most 1e-12 times "
                     "the largest one, so its correlation is not reliable. A constant column leaves such a "
                     "variance after centering, and so does a column in units a million times smaller than the "
                     "others. Drop the column or bring it to the scale of the others.");
    }
}

TEST_F(ComplexMomentsTest, AColumnInOtherUnitsKeepsItsCorrelationsDownToTheFloor) {
    // A correlation does not depend on the units of a column. The guard cannot tell a column in small units from
    // the residue of a centered constant column, so it refuses a variance at or below 1e-12 times the largest.
    const ct::MatrixXcd corr = stats::complex_corr(stats::hermitian_second_moment(X_));
    const ct::MatrixXd dist = stats::corr_distance_matrix(X_);
    for (const double factor : {1e-3, 1e-5, 1e3}) {
        ct::MatrixXcd X_units = X_;
        X_units.col(2) *= factor;
        ct::MatrixXcd corr_units;
        ASSERT_NO_THROW(corr_units = stats::complex_corr(stats::hermitian_second_moment(X_units)))
            << "factor " << factor;
        EXPECT_LE((corr_units - corr).cwiseAbs().maxCoeff(), 1e-12) << "factor " << factor;
        EXPECT_LE((stats::corr_distance_matrix(X_units) - dist).cwiseAbs().maxCoeff(), 1e-12)
            << "factor " << factor;
    }
    for (const double factor : {1e-7, 1e-30}) {
        ct::MatrixXcd X_units = X_;
        X_units.col(2) *= factor;
        EXPECT_THROW(stats::corr_distance_matrix(X_units), std::invalid_argument) << "factor " << factor;
    }
}

} /* End of namespace ctrex::test::ml_methods */
