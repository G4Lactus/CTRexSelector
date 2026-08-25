# src/utils/CMakeLists.txt
# ==================================================================================
# CMake configuration for the utils module.
#
# This library provides foundational utilities for the Complex T-Rex framework.
#
# Organization:
# -------------
# src/utils/
# |-- types/
# |-- datageneration/
# |-- eval_metrics/
# |-- fp_classify/
# |-- logging/
# |-- openmp/
# |-- random/
# |-- serialization/
# ==================================================================================


# ==================================================================================
# 1. Library Target
# ==================================================================================
# Create a unified static library for foundational utilities
add_library(ctrex_utils STATIC "ctrex_version.cpp")

# Add alias for consistent naming (mirrors C++ namespace)
add_library(ctrex::ctrex_utils ALIAS ctrex_utils)
# ==================================================================================


# ==================================================================================
# 2. Include Directories
# ==================================================================================
target_include_directories(ctrex_utils PUBLIC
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
# As foundational layer, it only depends on external libraries.
# We link system OpenMP, Eigen, and Cereal so any module linking
# ctrex::ctrex_utils inherits them.
target_link_libraries(ctrex_utils PUBLIC
    Eigen3::Eigen
    cereal::cereal
    OpenMP::OpenMP_CXX
)

# EIGEN_USE_BLAS is a PUBLIC definition (below), so every consumer of Eigen
# products needs the BLAS/LAPACK symbols at link time. PRIVATE linkage on a
# static library still propagates through the link interface ($<LINK_ONLY>).
if(CTREX_USE_BLAS_LAPACK)
    target_link_libraries(ctrex_utils
        PRIVATE
            BLAS::BLAS
            LAPACK::LAPACK
    )
endif()
# ==================================================================================


# ==================================================================================
# 4. Compiler Settings
# ==================================================================================
# Require at least C++20 for the utils module
target_compile_features(ctrex_utils PUBLIC cxx_std_20)

target_compile_definitions(ctrex_utils PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS_LAPACK=OFF (Python/portable builds) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS_LAPACK}>:EIGEN_USE_BLAS>
    # MSVC: expose M_PI from <cmath>; stop <windows.h> from defining min/max macros
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES;NOMINMAX>
)

target_compile_options(ctrex_utils PUBLIC
    # Eigen/GTest-heavy TUs exceed MSVC's default COFF section limit
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
)

ctrex_set_compile_options(ctrex_utils)
# ==================================================================================


# ==================================================================================
# 4b. Public Header File Set
# ==================================================================================
target_sources(ctrex_utils PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/ctrex_version.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/types/ctrex_types.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/datageneration/utils_datagen.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/datageneration/utils_dummygen.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/datageneration/utils_noisegen.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/eval_metrics/utils_eval_counts.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/eval_metrics/utils_eval_rates.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fp_classify/fp_classify.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/logging/logger.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/openmp/utils_openmp.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/random/portable_distributions.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/serialization/utils_cereal_eigen.hpp
)
# ==================================================================================


# ==================================================================================
# 6. Installation
# ==================================================================================
install(TARGETS ctrex_utils
    EXPORT CTRexSelectorTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FILE_SET HEADERS
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
# ==================================================================================
