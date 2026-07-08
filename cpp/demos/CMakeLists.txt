# =============================================================================
# Demo executables (not installed, skipped in portable/library-only builds)
# =============================================================================

add_executable(demo_ctrex demo_ctrex.cpp)
target_link_libraries(demo_ctrex
    PRIVATE
        ctrex::ctrex_selector_methods
        ctrex::ctsolvers
        ctrex::ctrex_ml_methods
        ctrex::ctrex_utils
)
target_compile_features(demo_ctrex PRIVATE cxx_std_20)
ctrex_set_compile_options(demo_ctrex)

add_executable(demo_ctrex_da demo_ctrex_da.cpp)
target_link_libraries(demo_ctrex_da
    PRIVATE
        ctrex::ctrex_selector_methods
        ctrex::ctsolvers
        ctrex::ctrex_ml_methods
        ctrex::ctrex_utils
)
target_compile_features(demo_ctrex_da PRIVATE cxx_std_20)
ctrex_set_compile_options(demo_ctrex_da)
