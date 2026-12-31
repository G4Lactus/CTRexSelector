# ==================================================================================
# A consumer that asks for CTRexSelector without REQUIRED.
#
# run_install_smoke.sh disables a dependency of the package. The configure has to
# end without an error, with the package not found and the reason in its message.
# ==================================================================================
cmake_minimum_required(VERSION 3.26)
project(ctrex_install_smoke_optional CXX)

find_package(CTRexSelector QUIET)
if(CTRexSelector_FOUND)
    message(FATAL_ERROR "CTRexSelector was found although a dependency of it is disabled")
endif()
message(STATUS "Not found, as expected: ${CTRexSelector_NOT_FOUND_MESSAGE}")
