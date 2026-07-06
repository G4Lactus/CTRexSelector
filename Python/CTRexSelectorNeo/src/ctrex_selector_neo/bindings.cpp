// ============================================================================
// bindings.cpp
// ============================================================================
/**
 * @file bindings.cpp
 *
 * @brief pybind11 module definition for the CTRexSelector Python API (_core).
 *
 * @details Single translation unit including the per-layer binding headers.
 * Each C++ library layer maps to a pybind11 submodule:
 * utils, ml_methods, tsolvers, trex_selector_methods.
 */
// ============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include "utils_bindings.hpp"
#include "ml_bindings.hpp"
#include "tsolver_bindings.hpp"
#include "trex_core_bindings.hpp"
#include "trex_gvs_bindings.hpp"
#include "trex_da_bindings.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Core C++ bindings for the complex-valued T-Rex selector (CTRexSelector)";

    py::module m_utils    = m.def_submodule("utils", "Utility classes and functions");
    py::module m_ml       = m.def_submodule("ml_methods", "Complex-valued machine learning methods");
    py::module m_tsolvers = m.def_submodule("tsolvers", "Terminating solvers (CT-LARS)");
    py::module m_tsm      = m.def_submodule("trex_selector_methods",
                                            "Complex T-Rex selector variants");

    bind_trex_core(m_tsm);
    bind_tsolvers_module(m_tsolvers);
    bind_ml_methods(m_ml);
    bind_utils_module(m_utils);

    // Subclass selectors bind INTO m_tsm (same submodule as the base class)
    bind_trex_gvs(m_tsm);
    bind_trex_da(m_tsm);
}
