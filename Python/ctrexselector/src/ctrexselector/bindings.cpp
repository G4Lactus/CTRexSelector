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
#include "clustering_bindings.hpp"
#include "ctsolver_bindings.hpp"
#include "ctrex_core_bindings.hpp"
#include "ctrex_gvs_bindings.hpp"
#include "ctrex_da_bindings.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Core C++ bindings for the complex-valued T-Rex selector (CTRexSelector)";

    // The solvers and the selectors have one submodule per dummy mechanism, as the folders of the C++ library:
    // `ad` holds the family with augmented dummies.
    py::module m_utils = m.def_submodule("utils", "Utility classes and functions");
    py::module m_metrics = m.def_submodule("metrics", "Metrics of a selection against the true support");
    py::module m_ml = m.def_submodule("ml_methods", "Complex-valued machine learning methods");
    py::module m_clustering = m_ml.def_submodule("clustering", "Hierarchical clustering algorithms");
    py::module m_ctsolvers = m.def_submodule("ctsolvers",
        "Complex-valued terminating solvers, one submodule per dummy mechanism");
    py::module m_ctsolvers_ad = m_ctsolvers.def_submodule("ad",
        "Augmented-dummy (AD) solvers, which run on [X, D]");
    py::module m_tsm = m.def_submodule("ctrex_selector_methods",
        "Complex T-Rex selectors, one submodule per dummy mechanism");
    py::module m_tsm_ad = m_tsm.def_submodule("ad",
        "Augmented-dummy (AD) complex T-Rex selectors: classical, GVS, DA");

    bind_ctrex_core(m_tsm_ad);
    bind_ctsolvers_module(m_ctsolvers_ad);
    bind_ml_methods(m_ml);
    bind_clustering(m_clustering);
    bind_utils_module(m_utils);
    bind_metrics_module(m_metrics);

    // Subclass selectors bind INTO m_tsm_ad (same submodule as the base class). They follow the clustering, so the
    // signatures of their controls name LinkageMethod by its Python type.
    bind_ctrex_gvs(m_tsm_ad);
    bind_ctrex_da(m_tsm_ad);
}
