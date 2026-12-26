# src/ctsolvers/CMakeLists.txt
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
#   - CTLASSO: Complex Terminating LASSO (CT-LASSO). CT-LARS plus the
#              complex modulus-minimum drop rule (LASSO modification with
#              cycling; drop machinery hosted in the CT-LARS layer).
#   - CTENET:  Complex Terminating Elastic Net (CT-ENET). Complex LARS on
#              the ridge-augmented system, native form with the Hermitian
#              Gram modification (X^H X + l2 I)/(1+l2). Variables only enter.
#   - CTENETAug:  CT-ENET via row augmentation (wrapper over an inner
#              CT-LARS on d2*[X; d1*I]); its coefficient path equals the
#              one of the native CTENET to machine precision.
#   - CTIENET: Complex Terminating Informed Elastic Net (native pathwise
#              CT-LARS-IEN; group penalty absorbed into Gram/correlations
#              via complex sigma_m/tau_m group sums).
#   - CTIENETAug: Complex Informed Elastic Net via the Theorem-1
#              group-block augmentation [X; B] (wrapper over CT-LARS); its
#              coefficient path equals the one of the native CTIENET.
#
#   OMP (Orthogonal Matching Pursuit) based solvers:
#   - CTOMP:   Complex Terminating OMP. Greedy selection by |x^H r|,
#              full complex LS refit per step, exchangeable tie-break
#              support (phase-blind Hermitian band).
#
# Organization:
# -------------
# src/ctsolvers/
# |-- ad/
#     |-- linear_model/
#         |-- lars_based/
#     |-- solver_utils/
# ==============================================================================


# ==============================================================================
# 1. Library Target
# ==============================================================================
add_library(ctrex_ctsolvers STATIC
    "ad/ctsolver_base.cpp"
    "ad/solver_utils/solver_preprocessing.cpp"
    "ad/linear_model/lars_based/ctsolver_lars.cpp"
    "ad/linear_model/lars_based/ctsolver_lasso.cpp"
    "ad/linear_model/lars_based/ctsolver_enet.cpp"
    "ad/linear_model/lars_based/ctsolver_enet_aug.cpp"
    "ad/linear_model/lars_based/ctsolver_ienet.cpp"
    "ad/linear_model/lars_based/ctsolver_ienet_aug.cpp"
    "ad/linear_model/omp_based/ctsolver_omp.cpp"
)

# Set target alias for consistent naming
add_library(ctrex::ctsolvers ALIAS ctrex_ctsolvers)
# ==============================================================================


# ==============================================================================
# 2. Include Directories
# ==============================================================================
target_include_directories(ctrex_ctsolvers PUBLIC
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
target_link_libraries(ctrex_ctsolvers
    PUBLIC
        # Unified Utils Library (provides datagen, serialization, etc.)
        ctrex::cutils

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
    target_link_libraries(ctrex_ctsolvers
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
target_compile_features(ctrex_ctsolvers PUBLIC cxx_std_20)

target_compile_definitions(ctrex_ctsolvers PUBLIC
    # Only route Eigen through an external BLAS when it is available;
    # CTREX_USE_BLAS_LAPACK=OFF (Python/portable builds) keeps Eigen self-contained.
    $<$<BOOL:${CTREX_USE_BLAS_LAPACK}>:EIGEN_USE_BLAS>
)

ctrex_set_compile_options(ctrex_ctsolvers)
# ==============================================================================


# ==============================================================================
# 4b. Public Header File Set
# ==============================================================================
target_sources(ctrex_ctsolvers PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/ctsolvers.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctsolver_base.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/ctsolver_options.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/solver_utils/solver_preprocessing.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based/ctsolver_lars.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based/ctsolver_lasso.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based/ctsolver_enet.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based/ctsolver_enet_aug.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based/ctsolver_ienet.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/lars_based/ctsolver_ienet_aug.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/omp_based.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ad/linear_model/omp_based/ctsolver_omp.hpp
)
# ==============================================================================


# ==============================================================================
# 6. Install Rules
# ==============================================================================

# Install compiled library and export the target
install(TARGETS ctrex_ctsolvers
    EXPORT   CTRexSelectorTargets
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}          # static .a
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}          # shared .so (future)
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}          # executables
    FILE_SET HEADERS                                      # installs all FILE_SET headers
             DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}      # preserves subfolder structure
)

# ==============================================================================
