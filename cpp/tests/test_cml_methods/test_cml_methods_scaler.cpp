#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>

namespace bufreg = ctrex::cutils::buffer_registry;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ml_methods {

class ComplexScalerTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 10;

    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(n_, p_);
        dg::generate_dummies(X_, n_, p_, 7);
        // Give the columns non-trivial means and scales
        for (Eigen::Index j = 0; j < p_; ++j) {
            X_.col(j) = X_.col(j) * ct::Scalar(2.0 + double(j), -1.0)
                        + ct::VectorXcd::Constant(n_, ct::Scalar(1.0, 3.0));
        }
    }
};

TEST_F(ComplexScalerTest, CentersAndScalesToUnitStd) {
    scaler::scale_X_in_place(X_);

    for (Eigen::Index j = 0; j < p_; ++j) {
        // Zero complex mean
        EXPECT_NEAR(std::abs(X_.col(j).mean()), 0.0, 1e-12);
        // Unit magnitude-based std: sum |x|^2 = n - 1
        EXPECT_NEAR(X_.col(j).squaredNorm(), double(n_ - 1), 1e-9);
    }
}

TEST_F(ComplexScalerTest, NearConstantColumnIsProtected) {
    X_.col(2).setConstant(ct::Scalar(5.0, -5.0));
    scaler::scale_X_in_place(X_);

    // R behavior: the near-constant column becomes the constant eps * sqrt(n)
    const double expected = ct::epsilon * std::sqrt(double(n_));
    for (Eigen::Index i = 0; i < n_; ++i) {
        EXPECT_DOUBLE_EQ(X_(i, 2).real(), expected);
        EXPECT_DOUBLE_EQ(X_(i, 2).imag(), 0.0);
    }
}

TEST_F(ComplexScalerTest, CenterY) {
    ct::VectorXcd y(4);
    y << ct::Scalar(1.0, 1.0), ct::Scalar(3.0, -1.0),
         ct::Scalar(-2.0, 2.0), ct::Scalar(2.0, 2.0);

    const ct::Scalar mean = scaler::center_y_in_place(y);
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
            scaler::scale_X_in_place(X_);
            ADD_FAILURE() << "a held matrix was scaled in place";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("scale_X_in_place: X" + held, 0), 0u) << e.what();
        }
        auto overlap = X_.middleCols(6, 3);  // columns 6 to 8
        EXPECT_THROW(scaler::scale_X_in_place(overlap), std::logic_error);
        auto column = X_.col(3);
        try {
            scaler::center_y_in_place(column);
            ADD_FAILURE() << "a column of a held matrix was centered in place";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("center_y_in_place: y" + held, 0), 0u) << e.what();
        }
        EXPECT_EQ((X_ - before).cwiseAbs().maxCoeff(), 0.0);  // no refusal wrote anything

        // The columns in front of the held ones and behind them are scaled
        auto in_front = X_.leftCols(2);  // columns 0 and 1
        EXPECT_NO_THROW(scaler::scale_X_in_place(in_front));
        auto behind = X_.col(8);
        EXPECT_NO_THROW(scaler::scale_X_in_place(behind));
        EXPECT_NEAR(X_.col(1).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
        EXPECT_NEAR(X_.col(8).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
        EXPECT_EQ((X_.middleCols(2, 6) - before.middleCols(2, 6)).cwiseAbs().maxCoeff(), 0.0);

        // An expression without direct access to its memory cannot be asked and is scaled
        auto reversed = X_.rightCols(1).reverse();
        EXPECT_NO_THROW(scaler::scale_X_in_place(reversed));
    }

    // The holder is gone
    EXPECT_NO_THROW(scaler::scale_X_in_place(X_));
    EXPECT_NEAR(X_.col(3).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
    auto column = X_.col(3);
    EXPECT_NO_THROW(scaler::center_y_in_place(column));
}

} /* End of namespace ctrex::test::ml_methods */
