// ===================================================================================
// ctrex_version.hpp
// ===================================================================================
#ifndef UTILS_CTREX_VERSION_HPP
#define UTILS_CTREX_VERSION_HPP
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

namespace ctrex::utils {

// ===================================================================================

/**
 * @brief Get the CTRexSelector library version string.
 *
 * @return Semantic version string, e.g. "0.1.0".
 */
std::string version();

// ===================================================================================

} /* End of namespace ctrex::utils */


#endif /* UTILS_CTREX_VERSION_HPP */
