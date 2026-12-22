// ===================================================================================
// complex_draws.hpp
// ===================================================================================
#ifndef CTREX_TESTS_SUPPORT_COMPLEX_DRAWS_HPP
#define CTREX_TESTS_SUPPORT_COMPLEX_DRAWS_HPP
// ===================================================================================
/**
 * @file complex_draws.hpp
 *
 * @brief One complex test value from two draws of a real distribution, real part first.
 *
 * @details The two arguments of Scalar(dist(gen), dist(gen)) are evaluated in an
 * unspecified order: GCC on x86_64 draws the imaginary part first, Clang and GCC on
 * arm64 the real part. The helpers sequence the two draws, so a seeded fixture holds
 * the same draws on every platform.
 */
// ===================================================================================

#include <ctrex_utils/types/ctrex_types.hpp>

namespace ctrex::test::support {

/**
 * @brief Returns dist(gen) + i dist(gen); the real part is drawn first.
 */
template <class Distribution, class Engine>
ctrex::ctrex_utils::types::Scalar drawComplex(Distribution& dist, Engine& gen) {
    const double re = dist(gen);
    const double im = dist(gen);
    return {re, im};
}

/**
 * @brief Returns scale * dist(gen) + i scale * dist(gen); the real part is drawn first.
 */
template <class Distribution, class Engine>
ctrex::ctrex_utils::types::Scalar drawComplex(Distribution& dist, Engine& gen, double scale) {
    const double re = scale * dist(gen);
    const double im = scale * dist(gen);
    return {re, im};
}

} /* End of namespace ctrex::test::support */

#endif /* CTREX_TESTS_SUPPORT_COMPLEX_DRAWS_HPP */
