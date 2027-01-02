# src/cml_methods/CMakeLists.txt
# ==================================================================================
# CMake configuration for the ml_methods module.
#
# This library provides preprocessing methods, machine learning algorithms, and
# machine learning utilities for the Complex T-Rex framework.
#
# Organization:
# -------------
# src/cml_methods/
# |-- scaler_methods
# |-- stats
# |-- clustering
# |-- model_selection
# |-- ridge_regression
# |-- svd
# |-- pca
# ==================================================================================


# ==================================================================================
# 1. Library Target
# ==================================================================================
add_library(ctrex_ml_methods STATIC
    "ml_methods_compile_check.cpp"
    "scaler_methods/data_transformer.cpp"
    "scaler_methods/lp_norm_scaler.cpp"
    "scaler_methods/z_score_scaler.cpp"
)

# Add alias for consistent naming (mirrors C++ namespace)
add_library(ctrex::ml_methods ALIAS ctrex_ml_methods)
# ==================================================================================


# ==================================================================================
# 2. Include Directories
# ==================================================================================
target_include_directories(ctrex_ml_methods PUBLIC
    # Build-tree
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>

    # Install-tree
    $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
)
# ==================================================================================


# ==================================================================================
# 3. Link Dependencies
# ==================================================================================
target_link_libraries(ctrex_ml_methods PUBLIC
    # Internal Dependencies
    ctrex::utils

    # External Dependencies
    Eigen3::Eigen
)
# ==================================================================================


# ==================================================================================
# 4. Compiler Settings
# ==================================================================================
target_compile_features(ctrex_ml_methods PUBLIC cxx_std_20)

target_compile_definitions(ctrex_ml_methods PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS=OFF (Python builds, Windows default) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS}>:EIGEN_USE_BLAS>
)

ctrex_set_compile_options(ctrex_ml_methods)
# ==================================================================================


# ==================================================================================
# 4b. Public Header File Set
# ==================================================================================
target_sources(ctrex_ml_methods PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/model_selection/enet_cv_ccd.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/model_selection/ienet_cv_ccd.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/model_selection/lambda2_cv_diagnostics.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/pca/pca.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ridge_regression/ridge.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/scaler_methods/complex_scaler.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/scaler_methods/data_transformer.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/scaler_methods/lp_norm_scaler.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/scaler_methods/z_score_scaler.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/stats/complex_moments.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/svd/svd.hpp
)
# ==================================================================================


# ==================================================================================
# 6. Installation
# ==================================================================================
install(TARGETS ctrex_ml_methods
    EXPORT   CTRexSelectorTargets
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}
    FILE_SET HEADERS DESTINATION ${CTREX_INSTALL_INCLUDE_ROOT}
)
# ==================================================================================
