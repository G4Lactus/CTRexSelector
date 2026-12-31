# src/cmetrics/CMakeLists.txt
# ==================================================================================
# The metrics headers join the header set of the cutils target (no target of their own).
# ==================================================================================
target_sources(ctrex_cutils PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CTREX_INSTALL_INCLUDE_ROOT}>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/metrics.hpp
)
