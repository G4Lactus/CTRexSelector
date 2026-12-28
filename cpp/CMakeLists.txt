# =============================================================================
# Project Root CMakeLists.txt
# =============================================================================
# This file defines project-wide settings and includes each subfolder in src/ .
#
# It builds below /build/ a:
# - release/  folder: optimized build without debug symbols
# - debug/    folder: unoptimized build with debug symbols and extra checks
# =============================================================================
cmake_minimum_required(VERSION 3.26...4.3)


# ============================================================================
# Compiler Selection (MUST be before project())
# ============================================================================
# On macOS, prefer Homebrew LLVM over Apple Clang
if(APPLE AND NOT DEFINED CMAKE_CXX_COMPILER)
    set(HOMEBREW_LLVM_PREFIX "/opt/homebrew/opt/llvm")
    if(EXISTS "${HOMEBREW_LLVM_PREFIX}/bin/clang++")
        set(CMAKE_C_COMPILER "${HOMEBREW_LLVM_PREFIX}/bin/clang" CACHE FILEPATH "C compiler")
        set(CMAKE_CXX_COMPILER "${HOMEBREW_LLVM_PREFIX}/bin/clang++" CACHE FILEPATH "C++ compiler")
        message(STATUS "*** Using Homebrew LLVM: ${CMAKE_CXX_COMPILER}")
    else()
        message(WARNING "*** Homebrew LLVM not found at ${HOMEBREW_LLVM_PREFIX}")
        message(WARNING "*** Install with: brew install llvm")
        message(WARNING "*** Falling back to system compiler")
    endif()
endif()


# ============================================================================
# Output Directories
# ============================================================================
# Set output directories at the root level
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)



# ============================================================================
# Project Definition
# ============================================================================
project(CTRexSelector
    VERSION 0.1.0
    DESCRIPTION "C++ Implementation of the Complex-Valued T-Rex Selector"
    LANGUAGES CXX
)

# Build type (default to Release if not specified)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Release, Debug, etc.)" FORCE)
endif()

# ============================================================================
# User-configurable options
# ============================================================================
# On Windows there is no system BLAS/LAPACK to find (Accelerate/OpenBLAS), so
# default to Eigen's built-in backends there.
if(WIN32)
    option(CTREX_USE_BLAS_LAPACK "Use BLAS/LAPACK backends for Eigen" OFF)
else()
    option(CTREX_USE_BLAS_LAPACK "Use BLAS/LAPACK backends for Eigen" ON)
endif()
option(CTREX_PORTABLE_BUILD "Build without -march=native (MSVC: /arch:AVX2). OFF tunes every target of the build \
tree to this machine, and such a build cannot be installed." ON)
if(NOT CTREX_PORTABLE_BUILD)
    # A consumer that is compiled without the flag frees the matrices of such a library at a wrong address
    install(CODE "message(FATAL_ERROR \"CTRexSelector: this build is tuned to this machine \
(CTREX_PORTABLE_BUILD=OFF) and cannot be installed. Configure with -DCTREX_PORTABLE_BUILD=ON.\")")
endif()

# Shared per-target compiler flags (GCC/Clang vs MSVC)
include(cmake/CTRexCompilerOptions.cmake)

# C++ Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++20 modules used; skip MSBuild's per-TU module dependency scan
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
# Generate compile_commands.json for IntelliSense
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================================
# Find packages with priority order
# ============================================================================

# OpenMP (required)
# Pin libomp to the stable Homebrew symlink — survives future `brew upgrade llvm`
if(APPLE)
    if(NOT DEFINED HOMEBREW_LLVM_PREFIX)
        set(HOMEBREW_LLVM_PREFIX "/opt/homebrew/opt/llvm")
    endif()
    set(OpenMP_CXX_FLAGS       "-fopenmp=libomp -I${HOMEBREW_LLVM_PREFIX}/include")
    set(OpenMP_CXX_LIB_NAMES   "libomp")
    set(OpenMP_libomp_LIBRARY  "${HOMEBREW_LLVM_PREFIX}/lib/libomp.dylib"
        CACHE FILEPATH "libomp path - pinned to stable Homebrew symlink" FORCE)
endif()
if(MSVC)
    if(CMAKE_VERSION VERSION_LESS 3.30)
        message(FATAL_ERROR "MSVC builds need CMake >= 3.30 (OpenMP_RUNTIME_MSVC support)")
    endif()
    # MSVC's default OpenMP 2.0 rejects the unsigned loop indices used in the
    # solvers (error C3016); the LLVM runtime (-openmp:llvm) supports them.
    set(OpenMP_RUNTIME_MSVC "llvm")
endif()
find_package(OpenMP REQUIRED)

# Eigen 5 (required). One version component accepts every 5.x release.
find_package(Eigen3 5 REQUIRED NO_MODULE)

# Cereal (required for serialization)
find_package(cereal REQUIRED)

# NOTE: Unlike the real-valued TRexSelector reference project, no Boost is
# required here: Boost.Interprocess served the (dropped) memory-mapping
# machinery and std::<random> covers the complex-valued dummy generation.

if(CTREX_USE_BLAS_LAPACK)
    # BLAS/LAPACK with priority order
    # Priority: Accelerate > OpenBLAS > Reference BLAS
    set(BLA_VENDOR Apple)  # Try Apple Accelerate first (fastest on macOS)
    find_package(BLAS)
    find_package(LAPACK)

    if(NOT BLAS_FOUND)
        # Fallback to OpenBLAS
        set(BLA_VENDOR OpenBLAS)
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
    endif()
endif()

# ============================================================================
# Configuration Summary
# ============================================================================
message(STATUS "==============================================")
message(STATUS "Build Configuration")
message(STATUS "==============================================")
message(STATUS "Project: ${PROJECT_NAME} v${PROJECT_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "")
message(STATUS "Compiler:")
message(STATUS "  - ID: ${CMAKE_CXX_COMPILER_ID}")
message(STATUS "  - Version: ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  - Path: ${CMAKE_CXX_COMPILER}")
message(STATUS "")
message(STATUS "Libraries:")
# Eigen version
if(Eigen3_FOUND)
    message(STATUS "  - Eigen3: ${Eigen3_VERSION}")
else()
    message(STATUS "  - Eigen3: NOT FOUND")
endif()
#
# Cereal version
if(cereal_FOUND)
    if(cereal_VERSION)
        message(STATUS "  - Cereal: ${cereal_VERSION}")
    else()
        message(STATUS "  - Cereal: Found (version unknown)")
    endif()
else()
    message(STATUS "  - Cereal: Manual path (/opt/homebrew/opt/cereal)")
endif()
#
# OpenMP version
if(OpenMP_FOUND)
    if(OpenMP_CXX_VERSION)
        message(STATUS "  - OpenMP: ${OpenMP_CXX_VERSION}")
    else()
        message(STATUS "  - OpenMP: Found (version unknown)")
    endif()
    message(STATUS "    * Flags: ${OpenMP_CXX_FLAGS}")
    message(STATUS "    * Libraries: ${OpenMP_CXX_LIBRARIES}")
else()
    message(STATUS "  - OpenMP: NOT FOUND")
endif()
#
# BLAS/LAPACK
if(BLAS_FOUND)
    message(STATUS "  - BLAS Vendor: ${BLA_VENDOR}")
    message(STATUS "    * Libraries: ${BLAS_LIBRARIES}")
else()
    message(STATUS "  - BLAS: NOT FOUND")
endif()
#
if(LAPACK_FOUND)
    message(STATUS "  - LAPACK: ${LAPACK_LIBRARIES}")
else()
    message(STATUS "  - LAPACK: NOT FOUND")
endif()
message(STATUS "")
message(STATUS "Output Directories:")
message(STATUS "  - Runtime (executables): ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "  - Libraries (static/shared): ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
message(STATUS "  - Archives (.a): ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}")
message(STATUS "==============================================")


# ============================================================================
# Include directories for headers (.hpp files)
# ============================================================================
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

# Add Cereal include if not found as package
if(NOT cereal_FOUND)
    include_directories(/opt/homebrew/opt/cereal/include)
endif()


# ============================================================================
# Add subdirectories with build targets (.cpp files)
# ============================================================================
include(CTest)
enable_testing()
option(CTREX_BUILD_TESTS "Build C++ test executables" ON)
option(CTREX_BUILD_DEMOS "Build demo executables" ON)
add_subdirectory(src)
if (CTREX_BUILD_TESTS)
    add_subdirectory(tests)
endif()
if (CTREX_BUILD_DEMOS)
    add_subdirectory(demos)
endif()


# ============================================================================
# Package Configuration  (enables find_package(CTRexSelector))
# ============================================================================
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)   # gives portable CMAKE_INSTALL_LIBDIR / INCLUDEDIR

# 1. Generate CTRexSelectorConfig.cmake from the .in template
configure_package_config_file(
    cmake/CTRexSelectorConfig.cmake.in                          # source template
    ${CMAKE_CURRENT_BINARY_DIR}/CTRexSelectorConfig.cmake       # output in build/
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CTRexSelector
)

# 2. Generate CTRexSelectorConfigVersion.cmake
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/CTRexSelectorConfigVersion.cmake
    VERSION         ${PROJECT_VERSION}
    COMPATIBILITY   SameMajorVersion
)

# 3. Install both config files
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/CTRexSelectorConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/CTRexSelectorConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CTRexSelector
)

# 4. Install the exported target manifest
install(EXPORT CTRexSelectorTargets
    FILE        CTRexSelectorTargets.cmake
    NAMESPACE   CTRexSelector::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CTRexSelector
)


# ============================================================================
# CPack (source + binary packaging)
# ============================================================================
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    set(CPACK_PACKAGE_NAME                 "CTRexSelector")
    set(CPACK_PACKAGE_VENDOR               "Robust Data Science Group - TU Darmstadt")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY  "C++ Complex-Valued T-Rex Selector for FDR-controlled variable selection in high-dimensional complex-valued regression")
    set(CPACK_PACKAGE_VERSION              ${PROJECT_VERSION})
    set(CPACK_PACKAGE_VERSION_MAJOR        ${PROJECT_VERSION_MAJOR})
    set(CPACK_PACKAGE_VERSION_MINOR        ${PROJECT_VERSION_MINOR})
    set(CPACK_PACKAGE_VERSION_PATCH        ${PROJECT_VERSION_PATCH})
    set(CPACK_RESOURCE_FILE_LICENSE        "${PROJECT_SOURCE_DIR}/../LICENSE")
    set(CPACK_RESOURCE_FILE_README         "${PROJECT_SOURCE_DIR}/../README.md")

    # Binary package  (cmake --build <dir> --target package)
    # Produces CTRexSelector-<version>-<system>.tar.gz and .zip
    # Contains: compiled libs, headers, CMake package config files
    set(CPACK_GENERATOR "TGZ;ZIP")

    # Source package  (cmake --build <dir> --target package_source)
    # Contains: src/, cmake/, CMakeLists.txt, CMakePresets.json, LICENSE, README.md
    # Excludes: build artefacts, simulation outputs, R/Python tooling, notes
    set(CPACK_SOURCE_GENERATOR          "TGZ;ZIP")
    set(CPACK_SOURCE_PACKAGE_FILE_NAME  "${CPACK_PACKAGE_NAME}-${PROJECT_VERSION}-src")
    set(CPACK_SOURCE_IGNORE_FILES
        "/\\.git/"
        "/build/"
        "/install/"
        "/simulations/"
        "/R/"
        "/Python/"
        "/notes/"
        "/tests/"
        "\\.DS_Store"
    )

    include(CPack)
endif()
