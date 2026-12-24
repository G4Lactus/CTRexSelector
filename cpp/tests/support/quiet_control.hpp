// ===================================================================================
// quiet_control.hpp
// ===================================================================================
#ifndef CTREX_TESTS_SUPPORT_QUIET_CONTROL_HPP
#define CTREX_TESTS_SUPPORT_QUIET_CONTROL_HPP
// ===================================================================================
/**
 * @file quiet_control.hpp
 *
 * @brief The run settings of a test as a control: the target, the seed and no output.
 */
// ===================================================================================

#include <cstdint>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>

namespace ctrex::test::support {

/**
 * @brief Returns a default control of type Control with the given target FDR level and
 * seed, and without progress output.
 */
template <class Control = ctrex::ctrex_selector_methods::ad::ctrex_core::CTRexControl>
Control quiet_control(double tFDR, std::int64_t seed) {
    Control control;
    control.tFDR = tFDR;
    control.seed = seed;
    control.verbose = false;
    return control;
}

} /* End of namespace ctrex::test::support */

#endif /* CTREX_TESTS_SUPPORT_QUIET_CONTROL_HPP */
