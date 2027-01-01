// ===================================================================================
// version.hpp
// ===================================================================================
#ifndef CUTILS_VERSION_HPP
#define CUTILS_VERSION_HPP
// ===================================================================================
/**
 * @file version.hpp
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
std::string library_version();

// ===================================================================================

} /* End of namespace ctrex::utils */


#endif /* CUTILS_VERSION_HPP */
