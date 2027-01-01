#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace bufreg = ctrex::utils::buffer_registry;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;
namespace ct = ctrex::utils::types;

namespace ctrex::test::ml_methods {

class ComplexScalerTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 10;

    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(n_, p_);
        dummygen::generate_dummies(X_, n_, p_, 7);
        // Give the columns non-trivial means and scales
        for (Eigen::Index j = 0; j < p_; ++j) {
            X_.col(j) = X_.col(j) * ct::Scalar(2.0 + double(j), -1.0)
                        + ct::VectorXcd::Constant(n_, ct::Scalar(1.0, 3.0));
        }
    }
};

TEST_F(ComplexScalerTest, CentersAndScalesToUnitStd) {
    scaler::scale_X_inplace(X_);

    for (Eigen::Index j = 0; j < p_; ++j) {
        // Zero complex mean
        EXPECT_NEAR(std::abs(X_.col(j).mean()), 0.0, 1e-12);
        // Unit magnitude-based std: sum |x|^2 = n - 1
        EXPECT_NEAR(X_.col(j).squaredNorm(), double(n_ - 1), 1e-9);
    }
}

TEST_F(ComplexScalerTest, NearConstantColumnIsProtected) {
    X_.col(2).setConstant(ct::Scalar(5.0, -5.0));
    scaler::scale_X_inplace(X_);

    // The near-constant column becomes the constant eps * sqrt(n)
    const double expected = ct::epsilon * std::sqrt(double(n_));
    for (Eigen::Index i = 0; i < n_; ++i) {
        EXPECT_DOUBLE_EQ(X_(i, 2).real(), expected);
        EXPECT_DOUBLE_EQ(X_(i, 2).imag(), 0.0);
    }
}

/** @brief The constant column is found whatever its value is: the mean of equal numbers is rounded, and centering
 *  leaves its residue, which is no column to scale. */
TEST_F(ComplexScalerTest, AConstantColumnWithARoundedMeanIsProtected) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{30, 100}, {100, 10}, {1000, 10}}) {
        const double expected = ct::epsilon * std::sqrt(static_cast<double>(n));
        for (const ct::Scalar value : {ct::Scalar(1234.567, 0.1), ct::Scalar(0.1, 0.0), ct::Scalar(1.0 / 3.0, 0.7),
                                       ct::Scalar(-7e5, 3e-3), ct::Scalar(1e-30, 3e-31), ct::Scalar(0.0, 0.0)}) {
            ct::MatrixXcd X(n, p);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 7);
            X.col(3).setConstant(value);
            scaler::scale_X_inplace(X);
            EXPECT_EQ(X.col(3), ct::VectorXcd::Constant(n, ct::Scalar(expected, 0.0))) << value << ", n = " << n;
            EXPECT_NEAR(X.col(4).squaredNorm(), static_cast<double>(n - 1), 1e-9) << value << ", n = " << n;
        }
    }
}

/** @brief The test of the constant column is relative and the one of the selectors under center = true: a column in
 *  small units is scaled as in any other, and of two columns next to the bound both take the same one. */
TEST_F(ComplexScalerTest, TheConstantColumnTestIsTheOneOfTheSelectors) {
    for (const double units : {1e-100, 1e-20, 1.0, 1e20, 1e100}) {
        for (const double sd : {0.5, 2.0}) {
            // Mean 1 and deviations of about half and twice the bound times the mean, in the given units
            ct::MatrixXcd X(n_, 1);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n_), 1, 21);
            X = units * (ct::MatrixXcd::Ones(n_, 1) + sd * dn::constant_column_ratio * X);
            bool refused = false;
            try {
                (void)dn::validate_X(X, /*center=*/true);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            EXPECT_EQ(refused, sd < 1.0) << "units " << units << ", sd " << sd;
            scaler::scale_X_inplace(X);
            if (refused) {
                EXPECT_LE(X.col(0).norm(), 1e-13) << "units " << units;
            } else {
                EXPECT_NEAR(X.col(0).squaredNorm(), static_cast<double>(n_ - 1), 1e-9) << "units " << units;
            }

            ct::MatrixXcd ordinary = units * X_;
            scaler::scale_X_inplace(ordinary);
            for (Eigen::Index j = 0; j < p_; ++j) {
                EXPECT_NEAR(ordinary.col(j).squaredNorm(), static_cast<double>(n_ - 1), 1e-9) << "units " << units;
            }
        }
    }
}

/** @brief A column that varies is scaled also where its raw squared norm overflows and the one of its deviations does
 *  not. The infinite raw norm says nothing about them. */
TEST_F(ComplexScalerTest, AVaryingColumnWhoseRawNormOverflowsIsScaled) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{20, 30}, {100, 3}}) {
        ct::MatrixXcd X(n, p);
        dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 5);
        X = 3e153 * (ct::MatrixXcd::Ones(n, p) + 1e-3 * X);
        ASSERT_GT(X.col(0).squaredNorm(), std::numeric_limits<double>::max()) << "n = " << n;
        scaler::scale_X_inplace(X);
        for (Eigen::Index j = 0; j < p; ++j) {
            EXPECT_NEAR(X.col(j).squaredNorm(), static_cast<double>(n - 1), 1e-9) << "n = " << n << ", column " << j;
        }
    }
}

TEST_F(ComplexScalerTest, CenterY) {
    ct::VectorXcd y(4);
    y << ct::Scalar(1.0, 1.0), ct::Scalar(3.0, -1.0),
         ct::Scalar(-2.0, 2.0), ct::Scalar(2.0, 2.0);

    const ct::Scalar mean = scaler::center_y_inplace(y);
    EXPECT_NEAR(std::abs(mean - ct::Scalar(1.0, 1.0)), 0.0, 1e-15);
    EXPECT_NEAR(std::abs(y.mean()), 0.0, 1e-15);
}

/** @brief The in-place scalers refuse memory that a live writer holds and write nothing then: the whole
 *  matrix, a block that overlaps the held columns and a column of them. The blocks on both sides are scaled,
 *  and so is everything once the holder is gone. */
TEST_F(ComplexScalerTest, TheInPlaceScalersRefuseMemoryThatAWriterHolds) {
    const ct::MatrixXcd before = X_;
    const std::string held = " shares memory with a matrix that a live CT-Rex selector or CT-solver holds";
    {
        // A writer holds the columns 2 to 7, as a selector or a solver does on its design
        const std::size_t six_columns = static_cast<std::size_t>(6 * n_) * sizeof(ct::Scalar);
        const bufreg::BufferClaim holder(X_.data() + 2 * n_, six_columns, "holder");

        // The whole matrix starts in front of the held columns and reaches into them
        try {
            scaler::scale_X_inplace(X_);
            ADD_FAILURE() << "a held matrix was scaled in place";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("scale_X_inplace: X" + held, 0), 0u) << e.what();
        }
        auto overlap = X_.middleCols(6, 3);  // columns 6 to 8
        EXPECT_THROW(scaler::scale_X_inplace(overlap), std::logic_error);
        auto column = X_.col(3);
        try {
            scaler::center_y_inplace(column);
            ADD_FAILURE() << "a column of a held matrix was centered in place";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("center_y_inplace: y" + held, 0), 0u) << e.what();
        }
        EXPECT_EQ((X_ - before).cwiseAbs().maxCoeff(), 0.0);  // no refusal wrote anything

        // The columns in front of the held ones and behind them are scaled
        auto in_front = X_.leftCols(2);  // columns 0 and 1
        EXPECT_NO_THROW(scaler::scale_X_inplace(in_front));
        auto behind = X_.col(8);
        EXPECT_NO_THROW(scaler::scale_X_inplace(behind));
        EXPECT_NEAR(X_.col(1).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
        EXPECT_NEAR(X_.col(8).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
        EXPECT_EQ((X_.middleCols(2, 6) - before.middleCols(2, 6)).cwiseAbs().maxCoeff(), 0.0);

        // An expression without direct access to its memory cannot be asked and is scaled
        auto reversed = X_.rightCols(1).reverse();
        EXPECT_NO_THROW(scaler::scale_X_inplace(reversed));
    }

    // The holder is gone
    EXPECT_NO_THROW(scaler::scale_X_inplace(X_));
    EXPECT_NEAR(X_.col(3).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
    auto column = X_.col(3);
    EXPECT_NO_THROW(scaler::center_y_inplace(column));
}

} /* End of namespace ctrex::test::ml_methods */
