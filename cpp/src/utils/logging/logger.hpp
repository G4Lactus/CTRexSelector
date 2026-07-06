//===================================================================================
/**
 * @brief Logging utilities for the CTRex framework to support console outputs in
 *        compliance with Rcpp and CRAN policies.
 *        Provides macros for info and warning messages that adapt to
 *        the build environment (Rcpp or standard C++).
 */
//===================================================================================
#ifndef CTREX_UTILS_LOGGING_LOGGER_HPP
#define CTREX_UTILS_LOGGING_LOGGER_HPP
// ===================================================================================

#ifdef CRAN_BUILD
    #include <Rcpp.h>

    #define CTREX_INFO(msg) do { Rcpp::Rcout << msg << "\n"; } while(0)
    #define CTREX_WARN(msg) do { Rcpp::Rcerr << msg << "\n"; } while(0)

#else
    #include <iostream> // IWYU pragma: keep

    #define CTREX_INFO(msg) do { std::cout << msg << "\n"; } while(0)
    #define CTREX_WARN(msg) do { std::cerr << msg << "\n"; } while(0)
#endif

//===================================================================================
#endif /* End of CTREX_UTILS_LOGGING_LOGGER_HPP */
