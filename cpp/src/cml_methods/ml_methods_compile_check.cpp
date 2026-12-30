// ============================================================================
// ml_methods_compile_check.cpp
// ============================================================================
/**
 * @file ml_methods_compile_check.cpp
 *
 * @brief Translation unit anchoring the (otherwise header-only) ml_methods
 * static library. It includes every public header of the module.
 */
// ============================================================================

#include <cml_methods/clustering/hierarchical/hclust.hpp>            // IWYU pragma: keep
#include <cml_methods/model_selection/enet_cv_ccd.hpp>               // IWYU pragma: keep
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>              // IWYU pragma: keep
#include <cml_methods/model_selection/lambda2_cv_diagnostics.hpp>    // IWYU pragma: keep
#include <cml_methods/model_selection/ridge_cv.hpp>                  // IWYU pragma: keep
#include <cml_methods/pca/pca.hpp>                                   // IWYU pragma: keep
#include <cml_methods/ridge_regression/ridge.hpp>                    // IWYU pragma: keep
#include <cml_methods/scaler_methods/complex_scaler.hpp>             // IWYU pragma: keep
#include <cml_methods/stats/complex_moments.hpp>                     // IWYU pragma: keep
#include <cml_methods/svd/svd.hpp>                                   // IWYU pragma: keep
