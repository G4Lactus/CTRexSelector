# ==================================================================================
# CTRexCompilerOptions.cmake
# ==================================================================================
# Shared per-target compile options for all ctrex libraries.
#
# NOTE: -ffast-math / -march=native (and their MSVC counterparts /fp:fast /
# /arch:AVX2) are gated behind NOT CTREX_PORTABLE_BUILD (wheel/PyPI builds).
#
# NOTE: -ffast-math implies -ffinite-math-only, so NaN sentinels are unreliable
# in Release builds. Use numeric sentinels or the bit-pattern helpers from
# utils/fp_classify/fp_classify.hpp instead of std::isnan / std::isfinite.
# ==================================================================================

function(ctrex_set_compile_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /wd4996  # ~ -Wno-deprecated-declarations
            # /O2 /DNDEBUG are MSVC Release defaults; no -funroll-loops analog needed
            $<$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${CTREX_PORTABLE_BUILD}>>>:/arch:AVX2 /fp:fast>
        )
    else()
        target_compile_options(${target} PRIVATE
            -Wno-deprecated-declarations
            $<$<CONFIG:Debug>:-g -O0 -Wall -Wextra>
            $<$<CONFIG:Release>:-O3 -DNDEBUG -funroll-loops>
            $<$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${CTREX_PORTABLE_BUILD}>>>:-march=native -ffast-math>
        )
    endif()
endfunction()
