# =============================================================================
# C++ Unit Tests (GoogleTest)
# =============================================================================

# Find GoogleTest package
find_package(GTest CONFIG REQUIRED)
include(GoogleTest)

# Common helper function to add a target. TEST_SUFFIX goes behind the name of every test, for a file that
# is built twice.
function(add_ctrex_test TEST_NAME)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "TEST_SUFFIX" "")
    # The other arguments are the file paths passed to the function
    add_executable(${TEST_NAME} ${arg_UNPARSED_ARGUMENTS})
    target_link_libraries(${TEST_NAME}
        PRIVATE
            GTest::gtest_main
            GTest::gtest
            ctrex::utils
            ctrex::ml_methods
            ctrex::ctsolvers
            ctrex::ctrex_selector_methods
    )
    target_compile_features(${TEST_NAME} PRIVATE cxx_std_20)
    # Default DISCOVERY_TIMEOUT of 5s is flaky under saturated parallel builds
    # and on slow CI runners; PRE_TEST moves discovery from build time to
    # ctest time, so a saturated build machine cannot fail discovery at all.
    # NO_PRETTY_TYPES names a typed test by its suite name, not by the
    # compiler's spelling of the type, which differs between platforms.
    gtest_discover_tests(${TEST_NAME} DISCOVERY_TIMEOUT 30 DISCOVERY_MODE PRE_TEST NO_PRETTY_TYPES
        TEST_SUFFIX "${arg_TEST_SUFFIX}")
endfunction()

# 1. Add the Sanity Test Executable
add_ctrex_test(test_sanity test_sanity.cpp)
target_compile_definitions(test_sanity PRIVATE CTREX_TEST_PROJECT_VERSION="${PROJECT_VERSION}")

# 2. Add tests for utils
add_ctrex_test(test_cutils_dummygen test_cutils/test_cutils_dummygen.cpp)
add_ctrex_test(test_cutils_datagen test_cutils/test_cutils_datagen.cpp)
add_ctrex_test(test_cutils_fp_classify test_cutils/test_cutils_fp_classify.cpp)
# The same file under fast-math, as a consumer may compile the headers: the NaN helpers have to hold there
add_ctrex_test(test_cutils_fp_classify_fast_math test_cutils/test_cutils_fp_classify.cpp TEST_SUFFIX .FastMath)
target_compile_definitions(test_cutils_fp_classify_fast_math PRIVATE CTREX_TEST_UNDER_FAST_MATH)
target_compile_options(test_cutils_fp_classify_fast_math PRIVATE
    $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:fast,-ffast-math>)
add_ctrex_test(test_cutils_serialization test_cutils/test_cutils_serialization.cpp)
add_ctrex_test(test_cutils_logging test_cutils/test_cutils_logging.cpp)
add_ctrex_test(test_exception_classes test_cutils/test_exception_classes.cpp)
add_ctrex_test(test_cutils_number_text test_cutils/test_cutils_number_text.cpp)
add_ctrex_test(test_cutils_buffer_registry test_cutils/test_cutils_buffer_registry.cpp)
add_ctrex_test(test_cutils_thread_budget test_cutils/test_cutils_thread_budget.cpp)
add_ctrex_test(test_message_texts test_cutils/test_message_texts.cpp)
add_ctrex_test(test_cmetrics test_cmetrics/test_cmetrics.cpp)

# 3. Add tests for ML Methods
add_ctrex_test(test_cml_methods_scaler test_cml_methods/test_cml_methods_scaler.cpp)
add_ctrex_test(test_cml_methods_moments test_cml_methods/test_cml_methods_moments.cpp)
add_ctrex_test(test_cml_methods_ridge test_cml_methods/test_cml_methods_ridge.cpp)
add_ctrex_test(test_cml_methods_ienet_cv test_cml_methods/test_cml_methods_ienet_cv.cpp)
add_ctrex_test(test_cml_methods_svd_pca test_cml_methods/test_cml_methods_svd_pca.cpp)
add_ctrex_test(test_cml_methods_agglomerative_cluster test_cml_methods/test_cml_methods_agglomerative_cluster.cpp)
add_ctrex_test(test_cml_methods_enet test_cml_methods/test_cml_methods_enet.cpp)
add_ctrex_test(test_cml_methods_cv_eigen_threads test_cml_methods/test_cml_methods_cv_eigen_threads.cpp)
add_ctrex_test(test_cml_methods_thread_budget test_cml_methods/test_cml_methods_thread_budget.cpp)

# 4. Add tests for CTSolvers
add_ctrex_test(test_ctsolvers_ctlars test_ctsolvers/ad/test_ctsolvers_ctlars.cpp)
add_ctrex_test(test_ctsolvers_ctenet test_ctsolvers/ad/test_ctsolvers_ctenet.cpp)
add_ctrex_test(test_ctsolvers_aug_wrappers test_ctsolvers/ad/test_ctsolvers_aug_wrappers.cpp)
add_ctrex_test(test_ctsolvers_ctienet test_ctsolvers/ad/test_ctsolvers_ctienet.cpp)
add_ctrex_test(test_ctsolvers_ctomp test_ctsolvers/ad/test_ctsolvers_ctomp.cpp)
add_ctrex_test(test_ctsolvers_message_texts test_ctsolvers/ad/test_ctsolvers_message_texts.cpp)
add_ctrex_test(test_ctsolvers_flags test_ctsolvers/ad/test_ctsolvers_flags.cpp)
add_ctrex_test(test_ctsolvers_shared_rules test_ctsolvers/ad/test_ctsolvers_shared_rules.cpp)
add_ctrex_test(test_ctsolvers_dependent_columns test_ctsolvers/ad/test_ctsolvers_dependent_columns.cpp)
add_ctrex_test(test_ctsolvers_step_rule test_ctsolvers/ad/test_ctsolvers_step_rule.cpp)
add_ctrex_test(test_ctsolvers_elastic_net_units test_ctsolvers/ad/test_ctsolvers_elastic_net_units.cpp)
add_ctrex_test(test_ctsolvers_path_end test_ctsolvers/ad/test_ctsolvers_path_end.cpp)
add_ctrex_test(test_ctsolvers_full_system test_ctsolvers/ad/test_ctsolvers_full_system.cpp)
add_ctrex_test(test_ctsolvers_fitted_response test_ctsolvers/ad/test_ctsolvers_fitted_response.cpp)
add_ctrex_test(test_ctsolvers_pairs test_ctsolvers/ad/test_ctsolvers_pairs.cpp)
add_ctrex_test(test_ctsolvers_buffer_guard test_ctsolvers/ad/test_ctsolvers_buffer_guard.cpp)
add_ctrex_test(test_ctsolvers_thread_budget test_ctsolvers/ad/test_ctsolvers_thread_budget.cpp)

# 5. Add tests that compute the expected result a second time from its definition
add_ctrex_test(test_cml_methods_definitions test_cml_methods/test_cml_methods_definitions.cpp)
add_ctrex_test(test_cml_methods_cv_curve test_cml_methods/test_cml_methods_cv_curve.cpp)
add_ctrex_test(test_ctsolvers_ctlars_definition test_ctsolvers/ad/test_ctsolvers_ctlars_definition.cpp)
add_ctrex_test(test_ctrex_fdp_definition test_ctrex_selector_methods/ad/test_ctrex_fdp_definition.cpp)
add_ctrex_test(test_ctrex_gvs_options test_ctrex_selector_methods/ad/test_ctrex_gvs_options.cpp)

# 6. Add tests for CTRex Selector Methods
add_ctrex_test(test_ctrex_fdp_jackknife test_ctrex_selector_methods/ad/test_ctrex_fdp_jackknife.cpp)
add_ctrex_test(test_ctrex_core test_ctrex_selector_methods/ad/test_ctrex_core.cpp)
add_ctrex_test(test_ctrex_matched_dummies test_ctrex_selector_methods/ad/test_ctrex_matched_dummies.cpp)
add_ctrex_test(test_ctrex_experiment_runner test_ctrex_selector_methods/ad/test_ctrex_experiment_runner.cpp)
add_ctrex_test(test_ctrex_region_error test_ctrex_selector_methods/ad/test_ctrex_region_error.cpp)
add_ctrex_test(test_ctrex_construction_checks test_ctrex_selector_methods/ad/test_ctrex_construction_checks.cpp)
add_ctrex_test(test_ctrex_solver_dispatch test_ctrex_selector_methods/ad/test_ctrex_solver_dispatch.cpp)
add_ctrex_test(test_ctrex_solver_twins test_ctrex_selector_methods/ad/test_ctrex_solver_twins.cpp)
add_ctrex_test(test_ctrex_stagnation test_ctrex_selector_methods/ad/test_ctrex_stagnation.cpp)
add_ctrex_test(test_ctrex_gvs test_ctrex_selector_methods/ad/test_ctrex_gvs.cpp)
add_ctrex_test(test_ctrex_matched_cluster_dummies test_ctrex_selector_methods/ad/test_ctrex_matched_cluster_dummies.cpp)
add_ctrex_test(test_ctrex_da test_ctrex_selector_methods/ad/test_ctrex_da.cpp)
add_ctrex_test(test_ctrex_tied_coherences test_ctrex_selector_methods/ad/test_ctrex_tied_coherences.cpp)
add_ctrex_test(test_ctrex_lambda2_scaling test_ctrex_selector_methods/ad/test_ctrex_lambda2_scaling.cpp)
add_ctrex_test(test_ctrex_fitted_response test_ctrex_selector_methods/ad/test_ctrex_fitted_response.cpp)
add_ctrex_test(test_ctrex_selector_shape test_ctrex_selector_methods/ad/test_ctrex_selector_shape.cpp)
add_ctrex_test(test_ctrex_thread_budget test_ctrex_selector_methods/ad/test_ctrex_thread_budget.cpp)
add_ctrex_test(test_ctrex_thread_determinism test_ctrex_selector_methods/ad/test_ctrex_thread_determinism.cpp)

# 7. Calls that must not compile: a derived control at the plain selector
#    (compile_refusals/refused_control.cpp). Case 0, the calls that compile,
#    belongs to the default build. Each other case is an object target outside
#    the default build, and its test builds it and expects the text of the guard.
function(add_ctrex_refused_control CASE)
    set(target ctrex_refused_control_${CASE})
    if(CASE EQUAL 0)
        add_library(${target} OBJECT test_ctrex_selector_methods/ad/compile_refusals/refused_control.cpp)
    else()
        add_library(${target} OBJECT EXCLUDE_FROM_ALL
            test_ctrex_selector_methods/ad/compile_refusals/refused_control.cpp)
    endif()
    target_link_libraries(${target}
        PRIVATE ctrex::utils ctrex::ml_methods ctrex::ctsolvers ctrex::ctrex_selector_methods)
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_compile_definitions(${target} PRIVATE CTREX_REFUSAL_CASE=${CASE})
    if(NOT CASE EQUAL 0)
        add_test(NAME RefusedControl.Case${CASE}
            COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${target} --config $<CONFIG>)
        # One build of the tree at a time, and the test passes by the text alone
        set_tests_properties(RefusedControl.Case${CASE} PROPERTIES
            PASS_REGULAR_EXPRESSION "${ARGN}"
            RESOURCE_LOCK ctrex_refused_control_build)
    endif()
endfunction()

add_ctrex_refused_control(0)
add_ctrex_refused_control(1 "CTRexSelector takes a CTRexControl")
add_ctrex_refused_control(2 "CTRexSelector takes a CTRexControl")

# 8. The arguments of the demos: a wrong one ends in the reason and the usage line, not in an abort
if(CTREX_BUILD_DEMOS)
    function(add_ctrex_demo_refusal NAME DEMO)
        add_test(NAME DemoArguments.${NAME} COMMAND ${DEMO} ${ARGN})
        set_tests_properties(DemoArguments.${NAME} PROPERTIES
            PASS_REGULAR_EXPRESSION "${DEMO}: [^\r\n]+[\r\n]+Usage: ${DEMO} ")
    endfunction()

    add_ctrex_demo_refusal(NoNumber demo_ctrex abc)
    add_ctrex_demo_refusal(MoreActivesThanColumns demo_ctrex 100 50 60)
    add_ctrex_demo_refusal(TargetFDRAboveOne demo_ctrex 100 50 5 2.0 1.5)
endif()
