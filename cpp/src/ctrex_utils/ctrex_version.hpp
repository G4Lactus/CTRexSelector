// ===================================================================================
// ctrex_version.hpp
// ===================================================================================
#ifndef CTREX_UTILS_CTREX_VERSION_HPP
#define CTREX_UTILS_CTREX_VERSION_HPP
// ===================================================================================
/**
 * @file ctrex_version.hpp
 *
 * @brief Library version query for the CTRexSelector framework.
 */
// ===================================================================================

// std includes
#include <string>

// ===================================================================================

namespace ctrex::ctrex_utils {

// ===================================================================================

/**
 * @brief Get the CTRexSelector library version string.
 *
 * @return Semantic version string, e.g. "0.1.0".
 */
std::string version();

// ===================================================================================

} /* End of namespace ctrex::ctrex_utils */


#endif /* CTREX_UTILS_CTREX_VERSION_HPP */
