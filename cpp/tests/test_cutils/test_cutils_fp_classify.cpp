#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#include <cutils/fp_classify/fp_classify.hpp>

namespace fpc = ctrex::cutils::fp_classify;

namespace ctrex::test::utils {

namespace {

/** @brief Returns the double whose IEEE 754 bit pattern is @p bits. */
double from_bits(std::uint64_t bits) {
    return std::bit_cast<double>(bits);
}

/** @brief Returns @p x read back through a volatile, so arithmetic on it runs at run time. */
double opaque(double x) {
    volatile double stored = x;
    return stored;
}

/** @brief Checks the real and the complex overloads (either component) against the expected class. */
void expect_class(double x, bool expect_nan, bool expect_inf) {
    const bool expect_finite = !expect_nan && !expect_inf;
    EXPECT_EQ(fpc::isnan(x), expect_nan);
    EXPECT_EQ(fpc::isinf(x), expect_inf);
    EXPECT_EQ(fpc::isfinite(x), expect_finite);
    for (const std::complex<double> z : {std::complex<double>(x, 1.0), std::complex<double>(-1.0, x)}) {
        EXPECT_EQ(fpc::isnan(z), expect_nan);
        EXPECT_EQ(fpc::isinf(z), expect_inf);
        EXPECT_EQ(fpc::isfinite(z), expect_finite);
    }
    Eigen::VectorXd v = Eigen::VectorXd::Ones(3);
    v(1) = x;
    EXPECT_EQ(fpc::all_finite(v), expect_finite);
    Eigen::VectorXcd w = Eigen::VectorXcd::Ones(3);
    w(2) = std::complex<double>(0.5, x);
    EXPECT_EQ(fpc::all_finite(w), expect_finite);
}

} // namespace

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
    EXPECT_TRUE(fpc::all_finite(v));
    v(3) = nan;
    EXPECT_FALSE(fpc::all_finite(v));

    Eigen::VectorXcd w = Eigen::VectorXcd::Ones(5);
    EXPECT_TRUE(fpc::all_finite(w));
    w(2) = std::complex<double>(0.0, nan);
    EXPECT_FALSE(fpc::all_finite(w));
}

/** @brief NaN (quiet, negative, signaling, full payload), both infinities and edge finites from bit patterns. */
TEST(FpClassifyTest, ClassifiesValuesBuiltFromBitPatterns) {
    struct BitCase {
        std::uint64_t bits;
        bool nan;
        bool inf;
    };
    const BitCase cases[] = {
        {0x7FF8'0000'0000'0000u, true, false},   // quiet NaN
        {0xFFF8'0000'0000'0000u, true, false},   // quiet NaN, sign bit set
        {0x7FF0'0000'0000'0001u, true, false},   // signaling NaN, smallest payload
        {0x7FFF'FFFF'FFFF'FFFFu, true, false},   // NaN, full payload
        {0x7FF0'0000'0000'0000u, false, true},   // +infinity
        {0xFFF0'0000'0000'0000u, false, true},   // -infinity
        {0x7FEF'FFFF'FFFF'FFFFu, false, false},  // largest finite
        {0xFFEF'FFFF'FFFF'FFFFu, false, false},  // lowest finite
        {0x0000'0000'0000'0001u, false, false},  // smallest subnormal
        {0x8000'0000'0000'0000u, false, false},  // -0.0
    };
    for (const BitCase& c : cases) {
        SCOPED_TRACE(testing::Message() << "bits 0x" << std::hex << c.bits);
        expect_class(from_bits(c.bits), c.nan, c.inf);
    }
}

/** @brief NaN and both infinities produced by run-time arithmetic, real and complex. */
TEST(FpClassifyTest, ClassifiesValuesMadeByArithmetic) {
    const double zero = opaque(0.0);
    const double largest = opaque(std::numeric_limits<double>::max());

    const double pos_inf = 1.0 / zero;
    const double neg_inf = -1.0 / zero;
    expect_class(pos_inf, false, true);
    expect_class(neg_inf, false, true);
    expect_class(largest * 2.0, false, true);
    expect_class(-largest * 2.0, false, true);

    expect_class(zero / zero, true, false);
    expect_class(pos_inf - pos_inf, true, false);
    expect_class(zero * neg_inf, true, false);
    expect_class(std::sqrt(opaque(-1.0)), true, false);

    expect_class(largest, false, false);
    expect_class(largest / 2.0, false, false);

    // Complex arithmetic: the product with a real scalar acts on each component.
    const std::complex<double> overflow = std::complex<double>(largest, 1.0) * 2.0;
    EXPECT_TRUE(fpc::isinf(overflow));
    EXPECT_FALSE(fpc::isnan(overflow));
    EXPECT_FALSE(fpc::isfinite(overflow));

    const std::complex<double> mixed = std::complex<double>(zero, 1.0) * pos_inf;  // (NaN, +inf)
    EXPECT_TRUE(fpc::isnan(mixed));
    EXPECT_TRUE(fpc::isinf(mixed));
    EXPECT_FALSE(fpc::isfinite(mixed));

    const std::complex<double> neg_imag = std::complex<double>(1.0, -1.0) * pos_inf;  // (+inf, -inf)
    EXPECT_TRUE(fpc::isinf(neg_imag));
    EXPECT_FALSE(fpc::isnan(neg_imag));
    EXPECT_FALSE(fpc::isfinite(neg_imag));

    Eigen::VectorXcd w = Eigen::VectorXcd::Constant(4, std::complex<double>(1.0, -2.0));
    EXPECT_TRUE(fpc::all_finite(w));
    w(3) = std::complex<double>(1.0, -2.0) / zero;
    EXPECT_FALSE(fpc::all_finite(w));
}

} /* End of namespace ctrex::test::utils */
