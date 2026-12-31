# src/cutils/CMakeLists.txt
# ==================================================================================
# CMake configuration for the utils module.
#
# This library provides foundational utilities for the Complex T-Rex framework.
#
# Organization:
# -------------
# src/cutils/
# |-- types/
# |-- datageneration/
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
add_library(ctrex_cutils STATIC "version.cpp" "buffer_registry.cpp")

# Add alias for consistent naming (mirrors C++ namespace)
add_library(ctrex::cutils ALIAS ctrex_cutils)
# ==================================================================================


# ==================================================================================
# 2. Include Directories
# ==================================================================================
target_include_directories(ctrex_cutils PUBLIC
    # Build-tree
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>

    # Install-tree
    $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
)
# ==================================================================================


# ==================================================================================
# 3. Link Dependencies
# ==================================================================================
# As foundational layer, it only depends on external libraries.
# System OpenMP, Eigen and Cereal are linked PUBLIC, so any module linking
# ctrex::cutils inherits them.
target_link_libraries(ctrex_cutils PUBLIC
    Eigen3::Eigen
    cereal::cereal
)
if(CTREX_WITH_OPENMP)
    target_link_libraries(ctrex_cutils PUBLIC OpenMP::OpenMP_CXX)
endif()

# EIGEN_USE_BLAS is a PUBLIC definition (below), so every consumer of Eigen
# products needs the BLAS symbols at link time. PRIVATE linkage on a
# static library still propagates through the link interface ($<LINK_ONLY>).
if(CTREX_USE_BLAS)
    target_link_libraries(ctrex_cutils
        PRIVATE
            BLAS::BLAS
    )
endif()
# ==================================================================================


# ==================================================================================
# 4. Compiler Settings
# ==================================================================================
# Require at least C++20 for the utils module
target_compile_features(ctrex_cutils PUBLIC cxx_std_20)

target_compile_definitions(ctrex_cutils PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS=OFF (Python builds, Windows default) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS}>:EIGEN_USE_BLAS>
    # MSVC: stop <windows.h> from defining min/max macros
    $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX>
)

target_compile_options(ctrex_cutils PUBLIC
    # Eigen/GTest-heavy TUs exceed MSVC's default COFF section limit
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
)

# version() returns the number of project(VERSION), its one place
set_source_files_properties(version.cpp PROPERTIES COMPILE_DEFINITIONS CTREX_VERSION="${PROJECT_VERSION}")

ctrex_set_compile_options(ctrex_cutils)
# ==================================================================================


# ==================================================================================
# 4b. Public Header File Set
# ==================================================================================
target_sources(ctrex_cutils PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/version.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/number_text.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/buffer_registry.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/types/ctrex_types.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/datageneration/utils_datagen.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/datageneration/utils_dummygen.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/datageneration/utils_noisegen.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fp_classify/fp_classify.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/logging/logger.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/openmp/utils_openmp.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/openmp/utils_eigen_threads.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/random/portable_distributions.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/serialization/utils_cereal_checked_archive.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/serialization/utils_cereal_eigen.hpp
)
# ==================================================================================


# ==================================================================================
# 6. Installation
# ==================================================================================
install(TARGETS ctrex_cutils
    EXPORT CTRexSelectorTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FILE_SET HEADERS
        DESTINATION ${CTREX_INSTALL_INCLUDE_ROOT}
)
# ==================================================================================
