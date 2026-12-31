# src/ctrex_selector_methods/CMakeLists.txt
# ==================================================================================
# CMake configuration for the Complex T-Rex selector framework module.
#
# This library contains the following Complex T-Rex selector variants:
# - Classical Complex T-Rex (ctrex_core)
# - Grouped Variable Selection Complex T-Rex (ctrex_gvs)
# - Dependency-Aware Complex T-Rex (ctrex_da)
#
# Deliberately not ported from the real-valued reference: screening/biobank
# variants, sparse-PCA variant, memory mapping (in-memory warm starts only).
# ==================================================================================


# ==================================================================================
# 1. Library Target
# ==================================================================================
add_library(ctrex_selector_methods STATIC
    "ad/ctrex_core/ctrex.cpp"
    "ad/ctrex_gvs/ctrex_gvs.cpp"
    "ad/ctrex_da/ctrex_da.cpp"
    "ad/ctrex_utils/ctrex_data_normalizer.cpp"
)

# Add alias for consistent naming (mirrors C++ namespace)
add_library(ctrex::ctrex_selector_methods ALIAS ctrex_selector_methods)
# ==================================================================================


# ==================================================================================
# 2. Include Directories
# ==================================================================================
target_include_directories(ctrex_selector_methods PUBLIC
    # Build-tree
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>

    # Install-tree
    $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
)
# ==================================================================================


# ==================================================================================
# 3. Link Dependencies
# ==================================================================================
# The CTRex framework sits at the top of the stack and relies on all lower modules.
target_link_libraries(ctrex_selector_methods PUBLIC
    ctrex::ctsolvers     # Required for the underlying CT-LARS algorithm
    ctrex::cml_methods   # Required for standardizing and clustering data
    ctrex::cutils        # Inherits Eigen, OpenMP, and Cereal
)
# ==================================================================================


# ==================================================================================
# 4. Compiler Settings
# ==================================================================================
target_compile_features(ctrex_selector_methods PUBLIC cxx_std_20)

target_compile_definitions(ctrex_selector_methods PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS=OFF (Python builds, Windows default) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS}>:EIGEN_USE_BLAS>
)

ctrex_set_compile_options(ctrex_selector_methods)
# ==================================================================================


# ==================================================================================
# 4b. Public Header File Set
# ==================================================================================
target_sources(ctrex_selector_methods PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_core/ctrex.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_gvs/ctrex_gvs.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_da/ctrex_da.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_utils/ctrex_data_normalizer.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_utils/ctrex_experiment_runner.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_utils/ctrex_solver_dispatch.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_utils/ctrex_fdp.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_utils/ctrex_fdp_jackknife.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctrex_utils/ctrex_region_error.hpp
)
# ==================================================================================


# ==================================================================================
# 6. Installation
# ==================================================================================
install(TARGETS ctrex_selector_methods
    EXPORT   CTRexSelectorTargets
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}
    FILE_SET HEADERS DESTINATION ${CTREX_INSTALL_INCLUDE_ROOT}
)
# ==================================================================================
