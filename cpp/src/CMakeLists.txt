# src/CMakeLists.txt
# ==============================================================================
# CMake configuration for CTRexSelector source files and demo targets.
# ==============================================================================


# ------ ADD SUBDIRECTORIES ---------------------------------------------

# ------ Add Foundation modules (orchestration) ------
add_subdirectory(ctrex_utils)               # Utilities (types, openmp, serialization, etc.)

# ------ Core libraries (depend on ctrex_utils) -----
add_subdirectory(ctrex_ml_methods)          # Core machine learning methods (complex-valued)
add_subdirectory(ctsolvers)                # Complex T-Solver libraries (CT-LARS)

# ------ High-level modules (depend on ctsolvers, ctrex_ml_methods, ctrex_utils) -----
add_subdirectory(ctrex_selector_methods)   # Complex T-Rex selector libraries

# ------ END OF FILE -----------------------------------------------------
