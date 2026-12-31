# ==================================================================================
# CTRexCompilerOptions.cmake
# ==================================================================================
# Shared per-target compile options for all ctrex libraries.
#
# NOTE: the build is portable by default. CTREX_PORTABLE_BUILD=OFF adds
# -march=native (MSVC: /arch:AVX2) in Release. Eigen aligns its memory by
# that flag, so a library with it and a caller without it free each other's
# matrices at a wrong address. The flag is therefore PUBLIC in the build tree.
#
# NOTE: -ffast-math (MSVC /fp:fast) is deliberately NOT used: it breaks IEEE
# semantics (-ffinite-math-only folds every NaN/Inf check away), and a
# selector whose failure modes are diagnosed through NaN detection must keep
# them observable. Release is -O3 -funroll-loops; that is where the
# performance lives. The bit-pattern helpers in cutils/fp_classify remain the
# canonical NaN/Inf checks in HEADERS, which consumers may still compile with
# fast-math flags of their own.
# ==================================================================================

function(ctrex_set_compile_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /wd4996  # ~ -Wno-deprecated-declarations
            # /O2 /DNDEBUG are MSVC Release defaults; no -funroll-loops analog needed
        )
        set(native_flag /arch:AVX2)
    else()
        target_compile_options(${target} PRIVATE
            -Wno-deprecated-declarations
            $<$<CONFIG:Debug>:-g -O0 -Wall -Wextra>
            $<$<CONFIG:Release>:-O3 -DNDEBUG -funroll-loops>
        )
        set(native_flag -march=native)
    endif()
    if(NOT CTREX_PORTABLE_BUILD)
        # Every target of the build tree that links this one is compiled with the flag too. An installed
        # target does not hand it on, so the top-level CMakeLists.txt refuses to install such a build.
        target_compile_options(${target} PUBLIC $<BUILD_INTERFACE:$<$<CONFIG:Release>:${native_flag}>>)
    endif()
endfunction()
