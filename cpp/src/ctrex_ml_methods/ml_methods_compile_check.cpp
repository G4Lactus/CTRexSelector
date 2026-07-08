// ============================================================================
// ml_methods_compile_check.cpp
// ============================================================================
/**
 * @file ml_methods_compile_check.cpp
 *
 * @brief Translation unit anchoring the (otherwise header-only) ml_methods
 * static library and verifying that every public header compiles standalone.
 */
// ============================================================================

#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>       // IWYU pragma: keep
#include <ctrex_ml_methods/model_selection/ridge_cv.hpp>             // IWYU pragma: keep
#include <ctrex_ml_methods/pca/pca.hpp>                              // IWYU pragma: keep
#include <ctrex_ml_methods/ridge_regression/ridge.hpp>               // IWYU pragma: keep
#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>        // IWYU pragma: keep
#include <ctrex_ml_methods/stats/complex_moments.hpp>                // IWYU pragma: keep
#include <ctrex_ml_methods/svd/svd.hpp>                              // IWYU pragma: keep
