#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>

#include <ctrex_utils/fp_classify/fp_classify.hpp>

namespace fpc = ctrex::ctrex_utils::fp_classify;

namespace ctrex::test::utils {

TEST(FpClassifyTest, RealClassification) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    EXPECT_TRUE(fpc::isnan(nan));
    EXPECT_FALSE(fpc::isnan(1.0));
    EXPECT_FALSE(fpc::isnan(inf));

    EXPECT_TRUE(fpc::isinf(inf));
    EXPECT_TRUE(fpc::isinf(-inf));
    EXPECT_FALSE(fpc::isinf(nan));
    EXPECT_FALSE(fpc::isinf(0.0));

    EXPECT_TRUE(fpc::isfinite(0.0));
    EXPECT_TRUE(fpc::isfinite(-123.45));
    EXPECT_FALSE(fpc::isfinite(nan));
    EXPECT_FALSE(fpc::isfinite(inf));
}

TEST(FpClassifyTest, ComplexClassificationIsComponentWise) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    EXPECT_TRUE(fpc::isnan(std::complex<double>(nan, 0.0)));
    EXPECT_TRUE(fpc::isnan(std::complex<double>(0.0, nan)));
    EXPECT_FALSE(fpc::isnan(std::complex<double>(1.0, 2.0)));

    EXPECT_TRUE(fpc::isinf(std::complex<double>(inf, 0.0)));
    EXPECT_TRUE(fpc::isinf(std::complex<double>(0.0, -inf)));
    EXPECT_FALSE(fpc::isinf(std::complex<double>(1.0, 2.0)));

    EXPECT_TRUE(fpc::isfinite(std::complex<double>(1.0, -1.0)));
    EXPECT_FALSE(fpc::isfinite(std::complex<double>(nan, 0.0)));
    EXPECT_FALSE(fpc::isfinite(std::complex<double>(0.0, inf)));
}

TEST(FpClassifyTest, AllFiniteVectors) {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    Eigen::VectorXd v = Eigen::VectorXd::Ones(5);
    EXPECT_TRUE(fpc::allFinite(v));
    v(3) = nan;
    EXPECT_FALSE(fpc::allFinite(v));

    Eigen::VectorXcd w = Eigen::VectorXcd::Ones(5);
    EXPECT_TRUE(fpc::allFinite(w));
    w(2) = std::complex<double>(0.0, nan);
    EXPECT_FALSE(fpc::allFinite(w));
}

} /* End of namespace ctrex::test::utils */
