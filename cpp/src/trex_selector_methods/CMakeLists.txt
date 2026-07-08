# src/trex_selector_methods/CMakeLists.txt
# ==================================================================================
# CMake configuration for the Complex T-Rex selector framework module.
#
# This library contains the following Complex T-Rex selector variants:
# - Classical Complex T-Rex (trex_core)
# - Grouped Variable Selection Complex T-Rex (trex_gvs)
#
# Deliberately not ported from the real-valued reference: screening/biobank
# variants, sparse-PCA variant, dependency-aware variant (possible later),
# memory mapping (in-memory warm starts only).
# ==================================================================================


# ==================================================================================
# 1. Library Target
# ==================================================================================
add_library(ctrex_selector_methods STATIC
    "trex_core/trex.cpp"
    "trex_gvs/trex_gvs.cpp"
    "trex_da/trex_da.cpp"
    "trex_utils/trex_data_normalizer.cpp"
)

# Add alias for consistent naming (mirrors C++ namespace)
add_library(ctrex::trex_selector_methods ALIAS ctrex_selector_methods)
# ==================================================================================


# ==================================================================================
# 2. Include Directories
# ==================================================================================
target_include_directories(ctrex_selector_methods PUBLIC
    # Build-tree
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>

    # Install-tree
    $<INSTALL_INTERFACE:include>
)
# ==================================================================================


# ==================================================================================
# 3. Link Dependencies
# ==================================================================================
# The CTRex framework sits at the top of the stack and relies on all lower modules.
target_link_libraries(ctrex_selector_methods PUBLIC
    ctrex::tsolvers     # Required for the underlying CT-LARS algorithm
    ctrex::ml_methods   # Required for standardizing and clustering data
    ctrex::utils        # Inherits Eigen, OpenMP, and Cereal
)
# ==================================================================================


# ==================================================================================
# 4. Compiler Settings
# ==================================================================================
target_compile_features(ctrex_selector_methods PUBLIC cxx_std_20)

target_compile_definitions(ctrex_selector_methods PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS_LAPACK=OFF (Python/portable builds) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS_LAPACK}>:EIGEN_USE_BLAS>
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
        $<INSTALL_INTERFACE:include>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/trex_core/trex.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/trex_gvs/trex_gvs.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/trex_da/trex_da.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/trex_utils/trex_data_normalizer.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/trex_utils/trex_experiment_runner.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/trex_utils/trex_fdp.hpp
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
    FILE_SET HEADERS DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
# ==================================================================================
