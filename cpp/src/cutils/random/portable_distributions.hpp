// ===================================================================================
// portable_distributions.hpp
// ===================================================================================
#ifndef CUTILS_RANDOM_PORTABLE_DISTRIBUTIONS_HPP
#define CUTILS_RANDOM_PORTABLE_DISTRIBUTIONS_HPP
// ===================================================================================
/**
 * @file portable_distributions.hpp
 *
 * @brief Platform-independent distribution transforms over standard engines.
 *
 * @details The C++ standard fixes the bit stream of std::mt19937 and
 * std::mt19937_64 exactly, but leaves the ALGORITHMS of
 * std::normal_distribution, std::uniform_real_distribution,
 * std::uniform_int_distribution and std::shuffle to the implementation:
 * libstdc++ (Linux), libc++ (macOS) and the MSVC STL turn the same engine
 * state into different numbers. Every seeded draw of the library therefore
 * goes through the transforms of this header, which are specified down to
 * the operation:
 *
 * - uniform01(): 53-bit uniform in [0, 1) — two 32-bit engine outputs
 *   combined as in MT19937's genrand_res53 (27 + 26 bits), or the top 53
 *   bits of one 64-bit output. Exact in double arithmetic.
 * - uniform_real(): a + (b - a) * uniform01().
 * - uniform_index(): unbiased rejection sampling on one 64-bit word.
 * - normal_pair(): Marsaglia polar method (one std::log per accepted pair;
 *   std::sqrt is IEEE-exact).
 * - shuffle(): Fisher-Yates over uniform_index().
 *
 * The integer paths are bit-exact everywhere. The real-valued paths agree
 * across platforms up to the last bits: those of the platform's std::log
 * (and of std::cos / std::sin where a caller applies them to a uniform
 * phase), and those of a product and a sum that a compiler fuses into one
 * FMA. They stand in separate statements, which is enough for a compiler
 * that contracts within a statement alone. GCC fuses across statements on a
 * target with FMA. Seeded sequences are therefore the SAME NUMBERS to
 * ~1e-16 on every platform, not structurally different sequences.
 *
 * Works with any engine whose min() is 0 and whose max() is 2^32 - 1 or
 * 2^64 - 1 (std::mt19937, std::mt19937_64).
 */
// ===================================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ===================================================================================

// Embedded into namespace ctrex::utils::random
namespace ctrex::utils::random {

// ===================================================================================

namespace detail {

/** @brief Returns true for engines with the full 32-bit output range. */
template <class Engine>
constexpr bool is_32bit_engine() {
    return Engine::min() == 0 &&
           static_cast<std::uint64_t>(Engine::max()) == 0xFFFFFFFFull;
}


/** @brief Returns true for engines with the full 64-bit output range. */
template <class Engine>
constexpr bool is_64bit_engine() {
    return Engine::min() == 0 &&
           static_cast<std::uint64_t>(Engine::max()) == 0xFFFFFFFFFFFFFFFFull;
}


/** @brief Rejects engines whose output range is neither 2^32 nor 2^64. */
template <class Engine>
constexpr void check_engine() {
    static_assert(is_32bit_engine<Engine>() || is_64bit_engine<Engine>(),
                  "portable_distributions: the engine must produce a full "
                  "32-bit or 64-bit output range (std::mt19937 / "
                  "std::mt19937_64)");
}


/**
 * @brief Returns one 64-bit word from the engine.
 *
 * @details 64-bit engines contribute one output; 32-bit engines two
 * (first draw = high word, second draw = low word).
 */
template <class Engine>
inline std::uint64_t draw64(Engine& gen) {
    check_engine<Engine>();
    if constexpr (is_64bit_engine<Engine>()) {
        return static_cast<std::uint64_t>(gen());
    } else {
        const std::uint64_t hi = static_cast<std::uint32_t>(gen());
        const std::uint64_t lo = static_cast<std::uint32_t>(gen());
        return (hi << 32) | lo;
    }
}

} /* End of namespace detail */


// ============================================
// Uniform Transforms
// ============================================

/** @brief 2^-53: the spacing of the 53-bit uniform grid. */
inline constexpr double two_pow_minus_53 = 1.0 / 9007199254740992.0;

/** @brief 2^26: weight of the high 27-bit word in the two-draw combination. */
inline constexpr double two_pow_26 = 67108864.0;


/**
 * @brief Returns a uniform double in [0, 1) on the 53-bit grid.
 *
 * @details 32-bit engines: two outputs, truncated to 27 and 26 bits and
 * combined as (a * 2^26 + b) * 2^-53 (MT19937 genrand_res53). 64-bit
 * engines: the top 53 bits of one output times 2^-53. Both are exact in
 * double arithmetic; FMA contraction cannot change an exact result.
 *
 * @param gen Random engine (std::mt19937 or std::mt19937_64).
 *
 * @return double Uniform value in [0, 1).
 */
template <class Engine>
inline double uniform01(Engine& gen) {
    detail::check_engine<Engine>();
    if constexpr (detail::is_64bit_engine<Engine>()) {
        const std::uint64_t top53 = static_cast<std::uint64_t>(gen()) >> 11;
        return static_cast<double>(top53) * two_pow_minus_53;
    } else {
        const double a = static_cast<double>(static_cast<std::uint32_t>(gen()) >> 5);
        const double b = static_cast<double>(static_cast<std::uint32_t>(gen()) >> 6);
        return (a * two_pow_26 + b) * two_pow_minus_53;
    }
}


/**
 * @brief Returns a uniform double in [a, b) as a + (b - a) * uniform01().
 *
 * @details The product and the sum are separate statements, see the head of
 * this file.
 *
 * @param gen Random engine.
 * @param a Lower bound (inclusive).
 * @param b Upper bound (exclusive up to rounding at the extremes).
 *
 * @return double Uniform value in [a, b).
 */
template <class Engine>
inline double uniform_real(Engine& gen, double a, double b) {
    const double span = (b - a) * uniform01(gen);
    return a + span;
}


/**
 * @brief Returns a uniform index in [0, n) by unbiased rejection sampling.
 *
 * @details One 64-bit word per attempt; words below 2^64 mod n are
 * rejected, so the result is exactly uniform. n == 1 returns 0 without
 * consuming engine output.
 *
 * @param gen Random engine.
 * @param n Number of indices (must be >= 1).
 *
 * @return std::size_t Index in [0, n).
 *
 * @throws std::invalid_argument if n == 0.
 */
template <class Engine>
inline std::size_t uniform_index(Engine& gen, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("uniform_index: n must be >= 1. Got: 0");
    }
    if (n == 1) { return 0; }
    const std::uint64_t bound = static_cast<std::uint64_t>(n);
    const std::uint64_t thresh = (0ull - bound) % bound;  // 2^64 mod n
    for (;;) {
        const std::uint64_t x = detail::draw64(gen);
        if (x >= thresh) {
            return static_cast<std::size_t>(x % bound);
        }
    }
}


/**
 * @brief Fisher-Yates shuffle driven by uniform_index().
 *
 * @details Replacement for std::shuffle, whose draws are implementation-
 * defined. Iterates i = n - 1 .. 1 and swaps position i with a uniform
 * position in [0, i].
 *
 * @param first Begin of the range (random-access iterator).
 * @param last End of the range.
 * @param gen Random engine.
 */
template <class RandomIt, class Engine>
inline void shuffle(RandomIt first, RandomIt last, Engine& gen) {
    using difference_type =
        typename std::iterator_traits<RandomIt>::difference_type;
    const difference_type n = last - first;
    for (difference_type i = n - 1; i > 0; --i) {
        const auto j = static_cast<difference_type>(
            uniform_index(gen, static_cast<std::size_t>(i) + 1));
        using std::swap;
        swap(first[i], first[j]);
    }
}


/**
 * @brief Uniform [a, b) functor with the call syntax of a std distribution.
 */
class UniformReal {
public:
    /**
     * @brief Construct with the bounds.
     *
     * @throws std::invalid_argument if a bound is not finite (NaN included) or a > b.
     */
    UniformReal(double a, double b) : a_(a), b_(b) {
        namespace fpc = ctrex::utils::fp_classify;
        if (!fpc::isfinite(a) || !fpc::isfinite(b) || a > b) {
            throw std::invalid_argument("UniformReal: the bounds must be finite with a <= b. Got: a = " +
                                        ctrex::utils::text::number(a) + ", b = " + ctrex::utils::text::number(b));
        }
    }

    /** @brief Returns one uniform value in [a, b). */
    template <class Engine>
    double operator()(Engine& gen) const { return uniform_real(gen, a_, b_); }

private:
    double a_;
    double b_;
};


// ============================================
// Normal Transforms
// ============================================

/**
 * @brief Returns two independent N(0, 1) values (Marsaglia polar method).
 *
 * @details Draws (v1, v2) uniform in (-1, 1)^2 until 0 < s = v1^2 + v2^2 < 1,
 * then returns (v1, v2) * sqrt(-2 log(s) / s). The squares and their sum
 * are separate statements (see the head of this file). std::log is the only
 * libm call, std::sqrt is IEEE-exact.
 *
 * @param gen Random engine.
 *
 * @return std::pair<double, double> Two independent standard normals.
 */
template <class Engine>
inline std::pair<double, double> normal_pair(Engine& gen) {
    for (;;) {
        const double v1 = 2.0 * uniform01(gen) - 1.0;
        const double v2 = 2.0 * uniform01(gen) - 1.0;
        const double v1sq = v1 * v1;
        const double v2sq = v2 * v2;
        const double s = v1sq + v2sq;
        if (s >= 1.0 || s == 0.0) { continue; }
        const double f = std::sqrt(-2.0 * std::log(s) / s);
        return {v1 * f, v2 * f};
    }
}


/**
 * @brief Scalar N(0, 1) functor with the call syntax of a std distribution.
 *
 * @details Each normal_pair() serves two calls: the first returns z1 and
 * caches z2, the second returns the cached z2. The draw order is therefore
 * fully determined by the call sequence.
 */
class Normal {
public:
    /** @brief Returns one standard normal value. */
    template <class Engine>
    double operator()(Engine& gen) {
        if (has_cached_) {
            has_cached_ = false;
            return cached_;
        }
        const auto [z1, z2] = normal_pair(gen);
        cached_ = z2;
        has_cached_ = true;
        return z1;
    }

private:
    double cached_ = 0.0;
    bool has_cached_ = false;
};

// ===================================================================================

} /* End of namespace ctrex::utils::random */

#endif /* CUTILS_RANDOM_PORTABLE_DISTRIBUTIONS_HPP */
