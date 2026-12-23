# src/CMakeLists.txt
# ==============================================================================
# CMake configuration for CTRexSelector source files and demo targets.
# ==============================================================================


# ------ ADD SUBDIRECTORIES ---------------------------------------------

# ------ Add Foundation modules (orchestration) ------
add_subdirectory(cutils)                    # Utilities (types, openmp, serialization, etc.)
add_subdirectory(cmetrics)                  # Metrics of a selection

# ------ Core libraries (depend on cutils) -----
add_subdirectory(cml_methods)               # Core machine learning methods (complex-valued)
add_subdirectory(ctsolvers)                # Complex T-Solver libraries (CT-LARS)

# ------ High-level modules (depend on ctsolvers, cml_methods, cutils) -----
add_subdirectory(ctrex_selector_methods)   # Complex T-Rex selector libraries

# ------ END OF FILE -----------------------------------------------------
