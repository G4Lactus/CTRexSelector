# src/cmetrics/CMakeLists.txt
# ==================================================================================
# The metrics headers join the header set of the cutils target (no target of their own).
# ==================================================================================
target_sources(ctrex_cutils PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/utils_eval_counts.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/utils_eval_rates.hpp
)
