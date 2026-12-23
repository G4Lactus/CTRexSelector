// =================================================================================
// fp_classify.hpp
// =================================================================================
#ifndef CUTILS_FP_CLASSIFY_FP_CLASSIFY_HPP
#define CUTILS_FP_CLASSIFY_FP_CLASSIFY_HPP
// =================================================================================
/**
 * @file fp_classify.hpp
 *
 * @brief Floating-point classification helpers that work under -ffast-math.
 *
 * @details
 *  -ffast-math implies -ffinite-math-only, which lets the compiler assume all
 *  FP values are finite. Under recent Clang versions this causes even
 *  __builtin_isnan / __builtin_isinf / __builtin_isfinite to emit
 *  -Wnan-infinity-disabled warnings (and technically constitutes UB).
 *
 *  These helpers instead inspect IEEE 754 bit patterns directly via
 *  std::memcpy — well-defined type-punning in C++20 — and use only integer
 *  arithmetic. No <cmath> classification functions are needed.
 *
 *  The bit test alone is not immune: under -ffinite-math-only Clang 17+ tags
 *  every FP parameter `nofpclass(nan inf)`, and the test folds to a constant
 *  (isfinite(+inf) == true for an infinity handed in by a caller).
 *  detail::to_bits therefore reads the argument back through a `volatile`
 *  first; the loaded value carries no class assumption (one store, one load).
 *
 *  IEEE 754 double layout (64-bit):
 *    bit 63      : sign
 *    bits 62..52 : exponent (11 bits)
 *    bits 51..0  : mantissa (52 bits)
 *
 *  Bit-pattern rules (magnitude = bits & 0x7FFF'FFFF'FFFF'FFFF):
 *    NaN    : magnitude  > 0x7FF0'0000'0000'0000  (exp=all-ones, mantissa≠0)
 *    ±Inf   : magnitude == 0x7FF0'0000'0000'0000  (exp=all-ones, mantissa=0)
 *    Finite : exponent field != all-ones
 *
 *  Complex extension (CTRexSelector-specific): a std::complex<double> value is
 *  classified component-wise — NaN if either component is NaN, infinite if
 *  either component is ±Inf, finite only if both components are finite.
 */
// =================================================================================

#include <complex>
#include <cstdint>
#include <cstring>
#include <Eigen/Dense>

// =================================================================================

namespace ctrex::cutils::fp_classify {

// =================================================================================

namespace detail {

/**
 * @brief Reinterpret a double as its raw uint64 bit pattern (well-defined via memcpy).
 *
 * @details The value is read back through a volatile first, so the
 * -ffinite-math-only class assumption on the parameter (nofpclass) cannot
 * fold the classification (see the file header).
 */
[[nodiscard]] inline std::uint64_t to_bits(double x) noexcept {
    volatile double opaque = x;
    const double value = opaque;
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

} // namespace detail

// =================================================================================

/** @brief True if @p x is NaN. Safe under -ffast-math / -ffinite-math-only. */
[[nodiscard]] inline bool isnan(double x) noexcept {
    return (detail::to_bits(x) & 0x7FFF'FFFF'FFFF'FFFFu) > 0x7FF0'0000'0000'0000u;
}

/** @brief True if @p x is ±Inf. Safe under -ffast-math / -ffinite-math-only. */
[[nodiscard]] inline bool isinf(double x) noexcept {
    return (detail::to_bits(x) & 0x7FFF'FFFF'FFFF'FFFFu) == 0x7FF0'0000'0000'0000u;
}

/** @brief True if @p x is finite (not NaN and not ±Inf). Safe under -ffast-math. */
[[nodiscard]] inline bool isfinite(double x) noexcept {
    return (detail::to_bits(x) & 0x7FF0'0000'0000'0000u) != 0x7FF0'0000'0000'0000u;
}

/**
 * @brief A quiet-NaN VALUE that survives -ffast-math.
 *
 * @details std::numeric_limits<double>::quiet_NaN() is unusable as a sentinel
 * under -ffast-math: the compiler may constant-fold expressions involving it
 * to arbitrary bits. Routing the bit pattern through a volatile forces the
 * exact pattern into memory. Pair with fp_classify::isnan for detection
 * (std::isnan constant-folds to false under -ffinite-math-only).
 */
[[nodiscard]] inline double quiet_nan() noexcept {
    static volatile std::uint64_t bits = 0x7FF8'0000'0000'0000u;
    double x;
    std::uint64_t b = bits;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

// =================================================================================
// Complex overloads (component-wise classification)
// =================================================================================

/** @brief True if either component of @p z is NaN. Safe under -ffast-math. */
[[nodiscard]] inline bool isnan(const std::complex<double>& z) noexcept {
    return isnan(z.real()) || isnan(z.imag());
}

/** @brief True if either component of @p z is ±Inf. Safe under -ffast-math. */
[[nodiscard]] inline bool isinf(const std::complex<double>& z) noexcept {
    return isinf(z.real()) || isinf(z.imag());
}

/** @brief True if both components of @p z are finite. Safe under -ffast-math. */
[[nodiscard]] inline bool isfinite(const std::complex<double>& z) noexcept {
    return isfinite(z.real()) && isfinite(z.imag());
}

// =================================================================================
// Vector helpers
// =================================================================================

/** @brief True if every element of @p v is finite. Safe under -ffast-math. */
[[nodiscard]] inline bool all_finite(const Eigen::VectorXd& v) noexcept {
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        if (!isfinite(v(i))) return false;
    }
    return true;
}

/** @brief True if every element of @p v is finite (both components). */
[[nodiscard]] inline bool all_finite(const Eigen::VectorXcd& v) noexcept {
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        if (!isfinite(v(i))) return false;
    }
    return true;
}

// =================================================================================
} /* End of namespace ctrex::cutils::fp_classify */

#endif /* CUTILS_FP_CLASSIFY_FP_CLASSIFY_HPP */
