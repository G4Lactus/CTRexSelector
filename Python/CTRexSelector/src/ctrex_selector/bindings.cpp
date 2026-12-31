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
 * utils, metrics, ml_methods, ctsolvers, ctrex_selector_methods.
 */
// ============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include "utils_bindings.hpp"
#include "metrics_bindings.hpp"
#include "ml_bindings.hpp"
#include "ctsolver_bindings.hpp"
#include "ctrex_core_bindings.hpp"
#include "ctrex_gvs_bindings.hpp"
#include "ctrex_da_bindings.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Core C++ bindings for the complex-valued T-Rex selector (CTRexSelector)";

    py::module m_utils    = m.def_submodule("utils", "Utility classes and functions");
    py::module m_metrics  = m.def_submodule("metrics", "Metrics of a selection against the true support");
    py::module m_ml       = m.def_submodule("ml_methods", "Complex-valued machine learning methods");
    py::module m_ctsolvers = m.def_submodule("ctsolvers", "Complex-valued terminating solvers");
    py::module m_tsm      = m.def_submodule("ctrex_selector_methods",
                                            "Complex T-Rex selector variants");

    bind_ctrex_core(m_tsm);
    bind_ctsolvers_module(m_ctsolvers);
    bind_ml_methods(m_ml);
    bind_utils_module(m_utils);
    bind_metrics_module(m_metrics);

    // Subclass selectors bind INTO m_tsm (same submodule as the base class)
    bind_ctrex_gvs(m_tsm);
    bind_ctrex_da(m_tsm);
}
