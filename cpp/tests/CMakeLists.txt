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
            ctrex::ctrex_utils
            ctrex::ctrex_ml_methods
            ctrex::ctsolvers
            ctrex::ctrex_selector_methods
    )
    target_compile_features(${TEST_NAME} PRIVATE cxx_std_20)
    # R-exported reference fixtures (tests/fixtures/data)
    target_compile_definitions(${TEST_NAME} PRIVATE
        CTREX_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/data")
    # Default DISCOVERY_TIMEOUT of 5s is flaky under saturated parallel builds
    # and on slow CI runners; PRE_TEST moves discovery from build time to
    # ctest time, so a saturated build machine cannot fail discovery at all
    # (TRexSelector ed4e6f9).
    gtest_discover_tests(${TEST_NAME} DISCOVERY_TIMEOUT 30 DISCOVERY_MODE PRE_TEST)
endfunction()

# 1. Add the Sanity Test Executable
add_ctrex_test(test_sanity test_sanity.cpp)

# 2. Add tests for utils
add_ctrex_test(test_ctrex_utils_dummygen test_ctrex_utils/test_ctrex_utils_dummygen.cpp)
add_ctrex_test(test_ctrex_utils_datagen test_ctrex_utils/test_ctrex_utils_datagen.cpp)
add_ctrex_test(test_ctrex_utils_fp_classify test_ctrex_utils/test_ctrex_utils_fp_classify.cpp)
add_ctrex_test(test_ctrex_utils_serialization test_ctrex_utils/test_ctrex_utils_serialization.cpp)
add_ctrex_test(test_ctrex_utils_eval_metrics test_ctrex_utils/test_ctrex_utils_eval_metrics.cpp)
add_ctrex_test(test_ctrex_utils_openmp test_ctrex_utils/test_ctrex_utils_openmp.cpp)
add_ctrex_test(test_ctrex_utils_logging test_ctrex_utils/test_ctrex_utils_logging.cpp)

# 3. Add tests for ML Methods
add_ctrex_test(test_ctrex_ml_methods_scaler test_ctrex_ml_methods/test_ctrex_ml_methods_scaler.cpp)
add_ctrex_test(test_ctrex_ml_methods_moments test_ctrex_ml_methods/test_ctrex_ml_methods_moments.cpp)
add_ctrex_test(test_ctrex_ml_methods_ridge test_ctrex_ml_methods/test_ctrex_ml_methods_ridge.cpp)
add_ctrex_test(test_ctrex_ml_methods_ienet_cv test_ctrex_ml_methods/test_ctrex_ml_methods_ienet_cv.cpp)
add_ctrex_test(test_ctrex_ml_methods_svd_pca test_ctrex_ml_methods/test_ctrex_ml_methods_svd_pca.cpp)
add_ctrex_test(test_ctrex_ml_methods_hclust test_ctrex_ml_methods/test_ctrex_ml_methods_hclust.cpp)
add_ctrex_test(test_ctrex_ml_methods_enet test_ctrex_ml_methods/test_ctrex_ml_methods_enet.cpp)

# 4. Add tests for CTSolvers
add_ctrex_test(test_ctsolvers_ctlars test_ctsolvers/test_ctsolvers_ctlars.cpp)
add_ctrex_test(test_ctsolvers_drop_machinery test_ctsolvers/test_ctsolvers_drop_machinery.cpp)
add_ctrex_test(test_ctsolvers_real_degeneration test_ctsolvers/test_ctsolvers_real_degeneration.cpp)
add_ctrex_test(test_ctsolvers_ctenet test_ctsolvers/test_ctsolvers_ctenet.cpp)
add_ctrex_test(test_ctsolvers_aug_wrappers test_ctsolvers/test_ctsolvers_aug_wrappers.cpp)
add_ctrex_test(test_ctsolvers_ctienet test_ctsolvers/test_ctsolvers_ctienet.cpp)
add_ctrex_test(test_ctsolvers_ctomp test_ctsolvers/test_ctsolvers_ctomp.cpp)

# 5. R-reference fixture tests
add_ctrex_test(test_ctrex_ml_methods_r_fixtures test_ctrex_ml_methods/test_ctrex_ml_methods_r_fixtures.cpp)
add_ctrex_test(test_ctsolvers_ctlars_r_fixtures test_ctsolvers/test_ctsolvers_ctlars_r_fixtures.cpp)

# 6. Add tests for CTRex Selector Methods
add_ctrex_test(test_ctrex_fdp_r_fixtures test_ctrex_selector_methods/test_ctrex_fdp_r_fixtures.cpp)
add_ctrex_test(test_ctrex_core test_ctrex_selector_methods/test_ctrex_core.cpp)
add_ctrex_test(test_ctrex_experiment_runner test_ctrex_selector_methods/test_ctrex_experiment_runner.cpp)
add_ctrex_test(test_ctrex_solver_dispatch test_ctrex_selector_methods/test_ctrex_solver_dispatch.cpp)
add_ctrex_test(test_ctrex_stagnation test_ctrex_selector_methods/test_ctrex_stagnation.cpp)
add_ctrex_test(test_ctrex_gvs test_ctrex_selector_methods/test_ctrex_gvs.cpp)
add_ctrex_test(test_ctrex_da test_ctrex_selector_methods/test_ctrex_da.cpp)
