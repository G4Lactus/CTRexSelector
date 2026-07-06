# =============================================================================
# C++ Unit Tests (GoogleTest)
# =============================================================================

# Find GoogleTest package
find_package(GTest CONFIG REQUIRED)
include(GoogleTest)

# Common helper function to add a target
function(add_ctrex_test TEST_NAME)
    # Use ${ARGN} to accept the custom file paths passed to the function
    add_executable(${TEST_NAME} ${ARGN})
    target_link_libraries(${TEST_NAME}
        PRIVATE
            GTest::gtest_main
            GTest::gtest
            ctrex::utils
            ctrex::ml_methods
            ctrex::tsolvers
            ctrex::trex_selector_methods
    )
    target_compile_features(${TEST_NAME} PRIVATE cxx_std_20)
    # R-exported reference fixtures (tests/fixtures/data)
    target_compile_definitions(${TEST_NAME} PRIVATE
        CTREX_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/data")
    # Default DISCOVERY_TIMEOUT of 5s is flaky under saturated parallel builds
    # and on slow CI runners
    gtest_discover_tests(${TEST_NAME} DISCOVERY_TIMEOUT 30)
endfunction()

# 1. Add the Sanity Test Executable
add_ctrex_test(test_sanity test_sanity.cpp)

# 2. Add tests for utils
add_ctrex_test(test_utils_dummygen test_utils/test_utils_dummygen.cpp)
add_ctrex_test(test_utils_datagen test_utils/test_utils_datagen.cpp)
add_ctrex_test(test_utils_fp_classify test_utils/test_utils_fp_classify.cpp)
add_ctrex_test(test_utils_serialization test_utils/test_utils_serialization.cpp)
add_ctrex_test(test_utils_eval_metrics test_utils/test_utils_eval_metrics.cpp)
add_ctrex_test(test_utils_openmp test_utils/test_utils_openmp.cpp)
add_ctrex_test(test_utils_logging test_utils/test_utils_logging.cpp)

# 3. Add tests for ML Methods
add_ctrex_test(test_ml_methods_scaler test_ml_methods/test_ml_methods_scaler.cpp)
add_ctrex_test(test_ml_methods_moments test_ml_methods/test_ml_methods_moments.cpp)
add_ctrex_test(test_ml_methods_ridge test_ml_methods/test_ml_methods_ridge.cpp)
add_ctrex_test(test_ml_methods_svd_pca test_ml_methods/test_ml_methods_svd_pca.cpp)
add_ctrex_test(test_ml_methods_hclust test_ml_methods/test_ml_methods_hclust.cpp)
add_ctrex_test(test_ml_methods_enet test_ml_methods/test_ml_methods_enet.cpp)

# 4. Add tests for TSolvers
add_ctrex_test(test_tsolvers_ctlars test_tsolvers/test_tsolvers_ctlars.cpp)

# 5. R-reference fixture tests
add_ctrex_test(test_ml_methods_r_fixtures test_ml_methods/test_ml_methods_r_fixtures.cpp)
add_ctrex_test(test_tsolvers_ctlars_r_fixtures test_tsolvers/test_tsolvers_ctlars_r_fixtures.cpp)

# 6. Add tests for CTRex Selector Methods
add_ctrex_test(test_trex_fdp_r_fixtures test_trex_selector_methods/test_trex_fdp_r_fixtures.cpp)
add_ctrex_test(test_trex_core test_trex_selector_methods/test_trex_core.cpp)
add_ctrex_test(test_trex_gvs test_trex_selector_methods/test_trex_gvs.cpp)
add_ctrex_test(test_trex_da test_trex_selector_methods/test_trex_da.cpp)
