# ==================================================================================
# Consumers of the installed library, built by run_install_smoke.sh.
#
# They find the package with find_package() and know nothing of the source tree.
# They are no part of the regular test build.
# ==================================================================================
cmake_minimum_required(VERSION 3.26)
project(ctrex_install_smoke CXX)

find_package(CTRexSelector REQUIRED)
message(STATUS "Installed library: OpenMP ${CTRexSelector_WITH_OPENMP}, BLAS ${CTRexSelector_WITH_BLAS}")

add_executable(smoke smoke.cpp)
target_link_libraries(smoke PRIVATE CTRexSelector::ctrex_selector_methods)

# The ML methods alone: the BLAS of the build comes with the target
add_executable(smoke_ml smoke_ml.cpp)
target_link_libraries(smoke_ml PRIVATE CTRexSelector::ctrex_cml_methods)
