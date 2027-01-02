cmake_minimum_required(VERSION 3.26)

# Force Homebrew LLVM on macOS before project() if available
if(APPLE AND NOT DEFINED CMAKE_CXX_COMPILER)
    set(HOMEBREW_LLVM_PREFIX "/opt/homebrew/opt/llvm")
    if(EXISTS "${HOMEBREW_LLVM_PREFIX}/bin/clang++")
        set(CMAKE_C_COMPILER "${HOMEBREW_LLVM_PREFIX}/bin/clang" CACHE FILEPATH "C compiler")
        set(CMAKE_CXX_COMPILER "${HOMEBREW_LLVM_PREFIX}/bin/clang++" CACHE FILEPATH "C++ compiler")
    endif()
endif()

project(ctrex_selector_python)

find_package(pybind11 CONFIG REQUIRED)

# Disable BLAS when wrapping in Python to avoid NumPy threading conflicts
set(CTREX_USE_BLAS OFF CACHE BOOL "Disable BLAS for Python" FORCE)

# Disable tests and demos to avoid linker errors with executable targets
set(CTREX_BUILD_TESTS OFF CACHE BOOL "Disable tests for Python" FORCE)
set(CTREX_BUILD_DEMOS OFF CACHE BOOL "Disable demos for Python" FORCE)

# The cpp/ libraries are static and get linked into the _core shared object.
# On Linux, static archives must be compiled position-independent (-fPIC) to be
# linkable into a .so, otherwise the linker errors with
# "relocation R_X86_64_32S ... recompile with -fPIC". (macOS/Clang emits PIC by
# default, so this only bites the manylinux wheel build.)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# The core CTRexSelector C++ library: an sdist carries it under cpp/ (see
# pyproject.toml), and a checkout of the repository reaches it two levels up.
# EXCLUDE_FROM_ALL skips its install rules: a wheel holds the extension alone.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/CMakeLists.txt")
    set(CTREX_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
else()
    set(CTREX_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp")
endif()
add_subdirectory(${CTREX_CPP_DIR} ${CMAKE_CURRENT_BINARY_DIR}/ctrex_core EXCLUDE_FROM_ALL)

# Create the Python extension module mapped to _core
pybind11_add_module(_core src/ctrexselector/bindings.cpp)

# Link against the underlying C++ libraries: the selector methods bring the others
target_link_libraries(_core PRIVATE ctrex::ctrex_selector_methods)

# Optimization flags for the _core binding itself (mirrors library flags)
ctrex_set_compile_options(_core)

# Install the extension into the ctrexselector package directory
install(TARGETS _core DESTINATION ctrexselector)
