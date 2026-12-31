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
# On Windows there is no system BLAS to find (Accelerate/OpenBLAS), so
# default to Eigen's built-in backends there.
if(WIN32)
    option(CTREX_USE_BLAS "Use a BLAS backend for Eigen" OFF)
else()
    option(CTREX_USE_BLAS "Use a BLAS backend for Eigen" ON)
endif()
option(CTREX_PORTABLE_BUILD "Build without -march=native (MSVC: /arch:AVX2). OFF tunes every target of the build \
tree to this machine, and such a build cannot be installed." ON)
option(CTREX_WITH_OPENMP "Build with OpenMP. OFF gives the single-threaded library." ON)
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

# OpenMP (required, unless CTREX_WITH_OPENMP=OFF asks for the single-threaded library)
if(CTREX_WITH_OPENMP)
    # Pin libomp to the stable Homebrew symlink — survives future `brew upgrade llvm`.
    # An entry that the caller sets (-DOpenMP_libomp_LIBRARY=...) stays.
    # Only for the Clang of Homebrew: Apple's Clang refuses the flag -fopenmp=libomp.
    if(APPLE)
        if(NOT DEFINED HOMEBREW_LLVM_PREFIX)
            set(HOMEBREW_LLVM_PREFIX "/opt/homebrew/opt/llvm")
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND EXISTS "${HOMEBREW_LLVM_PREFIX}/lib/libomp.dylib")
            if(NOT DEFINED OpenMP_CXX_FLAGS)
                set(OpenMP_CXX_FLAGS   "-fopenmp=libomp -I${HOMEBREW_LLVM_PREFIX}/include")
            endif()
            if(NOT DEFINED OpenMP_CXX_LIB_NAMES)
                set(OpenMP_CXX_LIB_NAMES "libomp")
            endif()
            set(OpenMP_libomp_LIBRARY  "${HOMEBREW_LLVM_PREFIX}/lib/libomp.dylib"
                CACHE FILEPATH "libomp path - pinned to stable Homebrew symlink")
        endif()
    endif()
    if(MSVC)
        if(CMAKE_VERSION VERSION_LESS 3.30)
            message(FATAL_ERROR "MSVC builds need CMake >= 3.30 (OpenMP_RUNTIME_MSVC support)")
        endif()
        # MSVC's default OpenMP 2.0 rejects the unsigned loop indices used in the
        # solvers (error C3016); the LLVM runtime (-openmp:llvm) supports them.
        set(OpenMP_RUNTIME_MSVC "llvm")
    endif()
    find_package(OpenMP COMPONENTS CXX)
    if(NOT OpenMP_CXX_FOUND)
        message(FATAL_ERROR "CTRexSelector: no OpenMP runtime for ${CMAKE_CXX_COMPILER}. Install one (macOS: "
                            "brew install llvm libomp), or configure with -DCTREX_WITH_OPENMP=OFF for the "
                            "single-threaded library.")
    endif()
elseif(MSVC)
    # Without OpenMP every `#pragma omp` is an unknown pragma and would warn once
    add_compile_options(/wd4068)
else()
    add_compile_options(-Wno-unknown-pragmas)
endif()

# Eigen 5 (required). One version component accepts every 5.x release.
find_package(Eigen3 5 REQUIRED NO_MODULE)

# Cereal (required for serialization)
find_package(cereal REQUIRED)

# NOTE: Unlike the real-valued TRexSelector reference project, no Boost is
# required here: there is no memory mapping, and the dummies are drawn from
# std::mt19937 with the portable transforms of cutils/random.

if(CTREX_USE_BLAS)
    if(BLA_VENDOR OR DEFINED ENV{BLA_VENDOR})
        # The caller names the vendor, and another one is no replacement for it
        # Homebrew's OpenBLAS loads the libomp of Homebrew, so OpenMP_libomp_LIBRARY has to name that one too
        find_package(BLAS REQUIRED)
    else()
        # Priority: Accelerate (fastest on macOS) > OpenBLAS
        set(BLA_VENDOR Apple)
        find_package(BLAS)
        if(NOT BLAS_FOUND)
            set(BLA_VENDOR OpenBLAS)
            find_package(BLAS REQUIRED)
        endif()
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
message(STATUS "  - Eigen3: ${Eigen3_VERSION}")
#
# Cereal version
if(cereal_VERSION)
    message(STATUS "  - Cereal: ${cereal_VERSION}")
else()
    message(STATUS "  - Cereal: Found (version unknown)")
endif()
#
# OpenMP version
if(CTREX_WITH_OPENMP)
    message(STATUS "  - OpenMP: ${OpenMP_CXX_VERSION}")
    message(STATUS "    * Flags: ${OpenMP_CXX_FLAGS}")
    message(STATUS "    * Libraries: ${OpenMP_CXX_LIBRARIES}")
else()
    message(STATUS "  - OpenMP: switched off, the library is single-threaded")
endif()
#
# BLAS
if(CTREX_USE_BLAS)
    message(STATUS "  - BLAS Vendor: ${BLA_VENDOR}")
    message(STATUS "    * Libraries: ${BLAS_LIBRARIES}")
else()
    message(STATUS "  - BLAS: switched off, Eigen runs its own routines")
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
include_directories(${PROJECT_SOURCE_DIR}/src)


# ============================================================================
# Install layout
# ============================================================================
# The headers go into a folder of their own, include/CTRexSelector, and the
# exported targets hand it to a consumer. An install only copies files, so a
# header that was renamed since the last install would stay. The folder is
# therefore emptied first, when the stamp shows that this project wrote it.
include(GNUInstallDirs)   # gives portable CMAKE_INSTALL_LIBDIR / INCLUDEDIR
set(CTREX_INSTALL_INCLUDE_ROOT "${CMAKE_INSTALL_INCLUDEDIR}/CTRexSelector")
set(install_stamp "${CMAKE_CURRENT_BINARY_DIR}/CTRexSelector.install-stamp")
file(WRITE "${install_stamp}" "Headers of CTRexSelector ${PROJECT_VERSION}. Every install empties this folder.\n")
install(CODE "set(header_folder \"${CTREX_INSTALL_INCLUDE_ROOT}\")")
install(CODE [[
    cmake_path(ABSOLUTE_PATH header_folder BASE_DIRECTORY "${CMAKE_INSTALL_PREFIX}")
    string(PREPEND header_folder "$ENV{DESTDIR}")
    if(EXISTS "${header_folder}")
        if(NOT EXISTS "${header_folder}/CTRexSelector.install-stamp")
            message(FATAL_ERROR "CTRexSelector: ${header_folder} holds no CTRexSelector.install-stamp, so this "
                                "project did not write it. Remove or rename the folder by hand.")
        endif()
        file(REMOVE_RECURSE "${header_folder}")
    endif()
]])
install(FILES "${install_stamp}" DESTINATION "${CTREX_INSTALL_INCLUDE_ROOT}")
install(FILES ../LICENSE ../README.md DESTINATION "${CMAKE_INSTALL_DOCDIR}")


# ============================================================================
# Add subdirectories with build targets (.cpp files)
# ============================================================================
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

# 5. An installed header keeps the time of its source, which can be older than the
#    objects of a consumer. With the time of the install the consumer compiles anew.
install(CODE [[
    file(GLOB_RECURSE installed_headers "${header_folder}/*.hpp")
    foreach(header IN LISTS installed_headers)
        file(TOUCH_NOCREATE "${header}")
    endforeach()
]])
