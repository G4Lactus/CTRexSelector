# src/tsolvers/CMakeLists.txt
# ==============================================================================
# CMake configuration for the complex T-solver library.
#
# This library provides algorithms for the terminating variable selection
# framework used within the Complex T-Rex Selector.
#
# The following solvers are implemented:
#
#   LARS (Least Angle Regression) path based solvers:
#   - CTLARS:  Complex Terminating Least Angle Regression Solver (CT-LARS).
#              Math per Graff et al. (LARS4DMD, Algorithm 2); architecture per
#              the real-valued TRexSelector TLARS solver (rank-1 Hermitian
#              Cholesky updates, Kahan-compensated correlations).
#
# Organization:
# -------------
# src/tsolvers/
# |-- linear_model/
#     |-- lars_based/
# |-- solver_utils/
# ==============================================================================


# ==============================================================================
# 1. Library Target
# ==============================================================================
add_library(ctrex_tsolvers STATIC
    "tsolver_base.cpp"
    "solver_utils/solver_preprocessing.cpp"
    "linear_model/lars_based/ctlars_solver.cpp"
)

# Set target alias for consistent naming
add_library(ctrex::tsolvers ALIAS ctrex_tsolvers)
# ==============================================================================


# ==============================================================================
# 2. Include Directories
# ==============================================================================
target_include_directories(ctrex_tsolvers PUBLIC
    # Build-tree (dev)
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>      # Public API headers
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>          # Internal headers

    # Install-tree (user)
    $<INSTALL_INTERFACE:include>                        # Installed headers
)
# ==============================================================================


# ==============================================================================
# 3. Link Dependencies
# ==============================================================================
target_link_libraries(ctrex_tsolvers
    PUBLIC
        # Unified Utils Library (provides datagen, serialization, etc.)
        ctrex::utils

        # Explicit Redundancy
        Eigen3::Eigen                   # Core linear algebra
        cereal::cereal                  # Serialization
        OpenMP::OpenMP_CXX              # Parallel computing
)

# BLAS/LAPACK imported targets exist only when CTREX_USE_BLAS_LAPACK is ON.
# Python and portable/no-BLAS builds disable them, so link conditionally to
# avoid referencing targets (BLAS::BLAS / LAPACK::LAPACK) that were never
# created by find_package.
if(CTREX_USE_BLAS_LAPACK)
    target_link_libraries(ctrex_tsolvers
        PRIVATE
            BLAS::BLAS                  # BLAS backend (imported target)
            LAPACK::LAPACK              # LAPACK backend (imported target)
    )
endif()
# ==============================================================================


# ==============================================================================
# 4. Compiler Settings
# ==============================================================================
# Require at least C++20 strictly for this module
target_compile_features(ctrex_tsolvers PUBLIC cxx_std_20)

target_compile_definitions(ctrex_tsolvers PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS_LAPACK=OFF (Python/portable builds) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS_LAPACK}>:EIGEN_USE_BLAS>
)

ctrex_set_compile_options(ctrex_tsolvers)
# ==============================================================================


# ==============================================================================
# 4b. Public Header File Set
# ==============================================================================
target_sources(ctrex_tsolvers PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/tsolvers.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tsolver_base.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/lm_tsolvers.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/solver_utils/solver_preprocessing.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/linear_model/lars_based.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/linear_model/lars_based/ctlars_solver.hpp
)
# ==============================================================================


# ==============================================================================
# 6. Install Rules
# ==============================================================================

# Install compiled library and export the target
install(TARGETS ctrex_tsolvers
    EXPORT   CTRexSelectorTargets
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}          # static .a
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}          # shared .so (future)
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}          # executables
    FILE_SET HEADERS                                      # installs all FILE_SET headers
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}      # preserves subfolder structure
)

# ==============================================================================
