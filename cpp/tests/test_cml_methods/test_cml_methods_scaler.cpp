#include <gtest/gtest.h>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>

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

} /* End of namespace ctrex::test::ml_methods */
