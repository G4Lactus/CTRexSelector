// The text of a number inside a message (number_text.hpp): the shortest decimal text that reads back as the
// same double, in the classic locale, and a complex value as a pair of such texts.

#include <gtest/gtest.h>

#include <complex>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

#include <cutils/number_text.hpp>

namespace ctrex::test::utils {

using ctrex::cutils::text::number;

TEST(NumberTextTest, ShortValuesStayShort) {
    EXPECT_EQ(number(0.1), "0.1");
    EXPECT_EQ(number(0.0), "0");
    EXPECT_EQ(number(-0.5), "-0.5");
    EXPECT_EQ(number(2.0), "2");
    EXPECT_EQ(number(1e-12), "1e-12");
    EXPECT_EQ(number(1.5e300), "1.5e+300");
}

TEST(NumberTextTest, DigitsThatSixDecimalsLose) {
    // std::to_string gives "1.000000" and "0.000000" for these two
    EXPECT_EQ(number(1.0000001), "1.0000001");
    EXPECT_EQ(number(1e-9), "1e-09");
}

TEST(NumberTextTest, EveryTextReadsBackAsTheSameDouble) {
    const double values[] = {1.0 / 3.0, 0.1 + 0.2, 1.0 + std::numeric_limits<double>::epsilon(),
                             std::numeric_limits<double>::min(), std::numeric_limits<double>::max(),
                             std::numeric_limits<double>::denorm_min(), -123456.789012345678};
    for (const double value : values) {
        const std::string text = number(value);
        EXPECT_EQ(std::strtod(text.c_str(), nullptr), value) << text;
        EXPECT_LE(text.size(), 24u) << text;
    }
    EXPECT_EQ(number(1.0 / 3.0), "0.3333333333333333");
    EXPECT_EQ(number(0.1 + 0.2), "0.30000000000000004");
}

TEST(NumberTextTest, TheLargestAndTheSmallestDouble) {
    // A text of 15 digits for the largest double lies beyond it. One standard library reads such a text as
    // infinity and another one as the largest double, so the round trip alone took the short text there.
    const double largest = std::numeric_limits<double>::max();
    EXPECT_EQ(number(largest), "1.7976931348623157e+308");
    EXPECT_EQ(number(-largest), "-1.7976931348623157e+308");
    EXPECT_EQ(number(std::numeric_limits<double>::min()), "2.2250738585072014e-308");
    // A subnormal number reads back, where one standard library reports the underflow as a failed read
    EXPECT_EQ(number(std::numeric_limits<double>::denorm_min()), "4.94065645841247e-324");
}

TEST(NumberTextTest, ValuesThatAreNotFinite) {
    EXPECT_EQ(number(std::numeric_limits<double>::quiet_NaN()), "NaN");
    EXPECT_EQ(number(-std::numeric_limits<double>::quiet_NaN()), "NaN");
    EXPECT_EQ(number(std::numeric_limits<double>::infinity()), "Inf");
    EXPECT_EQ(number(-std::numeric_limits<double>::infinity()), "-Inf");
}

/** @brief A numeric punctuation with a decimal comma, so the test needs no locale of the system. */
struct DecimalComma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

TEST(NumberTextTest, TheGlobalLocaleDoesNotChangeTheText) {
    const std::locale before = std::locale::global(std::locale(std::locale::classic(), new DecimalComma));
    // A stream of the program writes the comma now, and number() does not
    std::ostringstream plain;
    plain << 0.25;
    const std::string text = number(0.25);
    const std::string tiny = number(1e-12);
    const std::string pair = number(std::complex<double>(0.25, -1.5));
    std::locale::global(before);
    EXPECT_EQ(plain.str(), "0,25");
    EXPECT_EQ(text, "0.25");
    EXPECT_EQ(tiny, "1e-12");
    EXPECT_EQ(pair, "(0.25, -1.5)");
}

TEST(NumberTextTest, AComplexValueReadsAsAPair) {
    EXPECT_EQ(number(std::complex<double>(1.0, 2.0)), "(1, 2)");
    EXPECT_EQ(number(std::complex<double>(-0.5, 1.0000001)), "(-0.5, 1.0000001)");
    EXPECT_EQ(number(std::complex<double>(0.0, -1e-12)), "(0, -1e-12)");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(number(std::complex<double>(nan, 1.0)), "(NaN, 1)");
    EXPECT_EQ(number(std::complex<double>(2.0, -inf)), "(2, -Inf)");
    // A real argument takes the real form, also an integer
    EXPECT_EQ(number(3), "3");
}

}  // namespace ctrex::test::utils
