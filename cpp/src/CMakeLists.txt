# src/CMakeLists.txt
# ==============================================================================
# CMake configuration for CTRexSelector source files and demo targets.
# ==============================================================================


# ------ ADD SUBDIRECTORIES ---------------------------------------------

# ------ Add Foundation modules (orchestration) ------
add_subdirectory(utils)                     # Utilities (types, openmp, serialization, etc.)

# ------ Core libraries (depend on utils) -----
# add_subdirectory(ml_methods)              # Core machine learning methods (complex-valued)
# add_subdirectory(tsolvers)                # Complex T-Solver libraries (CT-LARS)

# ------ High-level modules (depend on tsolvers, ml_methods, utils) -----
# add_subdirectory(trex_selector_methods)   # Complex T-Rex selector libraries

# ------ END OF FILE -----------------------------------------------------
