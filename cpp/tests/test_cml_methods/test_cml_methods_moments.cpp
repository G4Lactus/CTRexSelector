#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace stats = ctrex::ml_methods::stats;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;

namespace ctrex::test::ml_methods {

class ComplexMomentsTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 6;

    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(n_, p_);
        dummygen::generate_dummies(X_, n_, p_, 11);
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
    // A zero column makes the correlation 0/0, and without the refusal the NaNs
    // would propagate silently into the clustering distance. This is exactly
    // what centering does to a constant column.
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

/** @brief The correlation is one division by the root of the product of the two variances, bit for bit. The product of
 *  the two roots has other last bits, and it stands where the product leaves the range of a double alone. */
TEST_F(ComplexMomentsTest, AnOrdinaryCorrelationIsDividedByTheRootOfTheProduct) {
    int other_bits = 0;
    for (const double units : {1e-60, 1.0, 1e60}) {
        ct::MatrixXcd X = units * X_;
        X.col(2) *= 0.01;
        const ct::MatrixXcd cov = stats::hermitian_second_moment(X);
        const ct::VectorXd vars = cov.diagonal().real();
        const ct::MatrixXcd corr = stats::complex_corr(cov);
        for (Eigen::Index j = 0; j < p_; ++j) {
            for (Eigen::Index i = 0; i < p_; ++i) {
                const ct::Scalar expected = cov(i, j) / std::sqrt(vars(i) * vars(j));
                EXPECT_EQ(corr(i, j), expected) << "units " << units << ", " << i << ", " << j;
                const ct::Scalar of_two_roots = cov(i, j) / (std::sqrt(vars(i)) * std::sqrt(vars(j)));
                other_bits += of_two_roots != expected;
            }
        }
    }
    EXPECT_GT(other_bits, 0) << "the data tell the two expressions apart";
}

/** @brief A refusal names the columns by the numbers that the caller gives, one per column, and refuses another
 *  count of them. */
TEST_F(ComplexMomentsTest, ARefusalNamesTheColumnByTheGivenNumber) {
    ct::MatrixXcd X = X_;
    X.col(2) *= 1e-9;
    const ct::MatrixXcd cov = stats::hermitian_second_moment(X);
    const auto text_of = [&](const std::vector<Eigen::Index>& numbers) -> std::string {
        try {
            (void)stats::complex_corr(cov, numbers);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(no refusal)";
    };
    EXPECT_EQ(text_of({}).rfind("complex_corr: column 2 (0-based) has a ", 0), 0U) << text_of({});
    EXPECT_EQ(text_of({5, 9, 14, 20, 21, 40}).rfind("complex_corr: column 14 (0-based) has a ", 0), 0U);
    EXPECT_EQ(text_of({14}), "complex_corr: column_indices must be empty or have one entry per column of cov. Got: 1 "
                             "entries and 6 columns.");
    EXPECT_THROW(stats::corr_distance_matrix(X_, {0, 1, 2, 3, 4, 5, 6}), std::invalid_argument);
    EXPECT_NO_THROW(stats::corr_distance_matrix(X_, {5, 9, 14, 20, 21, 40}));
}

/** @brief The coherence does not depend on the units of the whole design. The product of two variances leaves the
 *  range of a double from norms near 1e-80 and 1e80 on, and the coherence does not. */
TEST_F(ComplexMomentsTest, TheCorrHoldsWhereTheProductOfTwoVariancesDoesNot) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{8, 20}, {80, 6}}) {
        for (const bool real_valued : {false, true}) {
            ct::MatrixXcd X(n, p);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 13);
            if (real_valued) { X = X.real().cast<ct::Scalar>().eval(); }
            const ct::MatrixXd dist = stats::corr_distance_matrix(X);
            for (const double units : {1e-150, 1e-120, 1e-81, 1e-79, 1e-70, 1e70, 1e79, 1e120, 1e150}) {
                const ct::MatrixXcd scaled = units * X;
                const ct::MatrixXd of_units = stats::corr_distance_matrix(scaled);
                EXPECT_LE((of_units - dist).cwiseAbs().maxCoeff(), 1e-14)
                    << "units " << units << ", n = " << n << (real_valued ? ", real" : ", complex");
            }
        }
    }
}

} /* End of namespace ctrex::test::ml_methods */
