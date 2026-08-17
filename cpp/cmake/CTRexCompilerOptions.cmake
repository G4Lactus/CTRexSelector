# ==================================================================================
# CTRexCompilerOptions.cmake
# ==================================================================================
# Shared per-target compile options for all ctrex libraries.
#
# NOTE: -march=native (MSVC: /arch:AVX2) is gated behind NOT
# CTREX_PORTABLE_BUILD (wheel/PyPI builds).
#
# NOTE: -ffast-math (MSVC /fp:fast) is deliberately NOT used: it breaks IEEE
# semantics (-ffinite-math-only folds every NaN/Inf check away), and a
# selector whose failure modes are diagnosed through NaN detection must keep
# them observable. Release is -O3 -funroll-loops; that is where the
# performance lives. The bit-pattern helpers in utils/fp_classify remain the
# canonical NaN/Inf checks in HEADERS, which consumers may still compile with
# fast-math flags of their own.
# ==================================================================================

function(ctrex_set_compile_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /wd4996  # ~ -Wno-deprecated-declarations
            # /O2 /DNDEBUG are MSVC Release defaults; no -funroll-loops analog needed
            $<$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${CTREX_PORTABLE_BUILD}>>>:/arch:AVX2>
        )
    else()
        target_compile_options(${target} PRIVATE
            -Wno-deprecated-declarations
            $<$<CONFIG:Debug>:-g -O0 -Wall -Wextra>
            $<$<CONFIG:Release>:-O3 -DNDEBUG -funroll-loops>
            $<$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${CTREX_PORTABLE_BUILD}>>>:-march=native>
        )
    endif()
endfunction()
