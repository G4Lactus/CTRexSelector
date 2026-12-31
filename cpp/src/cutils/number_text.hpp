// =================================================================================
// number_text.hpp
// =================================================================================
#ifndef CUTILS_NUMBER_TEXT_HPP
#define CUTILS_NUMBER_TEXT_HPP
// =================================================================================
/**
 * @file number_text.hpp
 *
 * @brief The text of a number inside an error or a warning of the library.
 */
// =================================================================================

#include <cmath>
#include <complex>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

#include <cutils/fp_classify/fp_classify.hpp>

// =================================================================================

namespace ctrex::cutils::text {

// =================================================================================

/**
 * @brief Returns the shortest decimal text that reads back as the same double, in the classic locale:
 * "0.1" for 0.1, "1.0000001" for 1.0000001 (std::to_string: "1.000000"), "0.3333333333333333" for a
 * third. The values that are not finite read "NaN", "Inf" and "-Inf". Port of the reference's number().
 */
[[nodiscard]] inline std::string number(double value) {
    namespace fpc = ctrex::cutils::fp_classify;
    if (fpc::isnan(value)) { return "NaN"; }
    if (fpc::isinf(value)) { return value > 0.0 ? "Inf" : "-Inf"; }
    std::string text;
    for (int digits = 15; digits <= 17; ++digits) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(digits) << value;
        text = out.str();
        std::istringstream in(text);
        in.imbue(std::locale::classic());
        double back = 0.0;
        in >> back;
        // A text beyond the largest double fails to read, and one standard library then gives the
        // largest double back. So a failed read counts below 1 alone, where it is an underflow to a
        // subnormal number that another standard library reports.
        if (back == value && (!in.fail() || std::abs(value) < 1.0)) { break; }
    }
    return text;
}

/** @brief Returns a complex value as "(re, im)", each part as number() writes a double. */
[[nodiscard]] inline std::string number(const std::complex<double>& value) {
    return "(" + number(value.real()) + ", " + number(value.imag()) + ")";
}

// =================================================================================

} /* End of namespace ctrex::cutils::text */

// =================================================================================
#endif /* End of CUTILS_NUMBER_TEXT_HPP */
