// ============================================================================
// metrics_bindings.hpp
// ============================================================================
/**
 * @file metrics_bindings.hpp
 *
 * @brief pybind11 bindings for the cmetrics layer: the metrics that evaluate a
 * selection against the true support.
 */
// ============================================================================
#ifndef CTREX_PYTHON_METRICS_BINDINGS_HPP
#define CTREX_PYTHON_METRICS_BINDINGS_HPP

#include <limits>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <cmetrics/metrics.hpp>

#include "binding_helpers.hpp"

namespace py = pybind11;

inline void bind_metrics_module(py::module& m) {
    namespace metrics = ctrex::metrics;
    using ctrex_py::ComplexArray;
    using ctrex_py::vector_map;

    // ------------------------------------------------------------------
    // From index sets
    // ------------------------------------------------------------------
    const auto def_index_metric = [&m](const char* name, auto metric, const char* doc) {
        m.def(name, ctrex_py::strict(metric), py::arg("selected_indices"), py::arg("true_support"), doc);
    };
    def_index_metric("true_positives", &metrics::true_positives,
                     "Number of selected variables that are active.");
    def_index_metric("false_positives", &metrics::false_positives,
                     "Number of selected variables that are not active.");
    def_index_metric("false_negatives", &metrics::false_negatives,
                     "Number of active variables that are not selected.");
    def_index_metric("fdp", &metrics::fdp,
                     "False discovery proportion: the false positives over the "
                     "selected variables, 0 for an empty selection.");
    def_index_metric("tpp", &metrics::tpp,
                     "True positive proportion: the true positives over the "
                     "active variables, 0 without an active variable.");
    def_index_metric("precision", &metrics::precision,
                     "True positives over the selected variables, 0 for an "
                     "empty selection.");
    def_index_metric("recall", &metrics::recall,
                     "True positives over the active variables, 0 without an "
                     "active variable.");

    py::class_<metrics::MetricsSummary>(m, "MetricsSummary",
            "The counts and the rates of a selection against the true support. "
            "The recall is left out, because it is the same number as tpp.")
        .def_readonly("true_positives", &metrics::MetricsSummary::true_positives,
                      "Number of selected variables that are active.")
        .def_readonly("false_positives", &metrics::MetricsSummary::false_positives,
                      "Number of selected variables that are not active.")
        .def_readonly("false_negatives", &metrics::MetricsSummary::false_negatives,
                      "Number of active variables that are not selected.")
        .def_readonly("fdp", &metrics::MetricsSummary::fdp,
                      "False discovery proportion, the number of fdp().")
        .def_readonly("tpp", &metrics::MetricsSummary::tpp,
                      "True positive proportion, the number of tpp().")
        .def_readonly("precision", &metrics::MetricsSummary::precision,
                      "The number of precision().")
        .def_readonly("f1", &metrics::MetricsSummary::f1,
                      "F1 score, the number of f1().");

    def_index_metric("summary", &metrics::summary,
                     "All counts and rates of a selection in one pass over it, "
                     "as a MetricsSummary. Every field has the value of the "
                     "function of its name.");
    def_index_metric("f1", &metrics::f1,
                     "F1 score, the harmonic mean of the precision and the "
                     "recall: 2 * true positives / (selected + active "
                     "variables), 0 when no selected variable is active.");

    // ------------------------------------------------------------------
    // From coefficient vectors
    // ------------------------------------------------------------------
    m.def("fdp_dense",
          ctrex_py::strict([](const ComplexArray& beta_hat, const ComplexArray& beta, double eps) {
              return metrics::fdp_dense(vector_map(beta_hat, "beta_hat"), vector_map(beta, "beta"), eps);
          }),
          py::arg("beta_hat"), py::arg("beta"),
          py::arg("eps") = std::numeric_limits<double>::epsilon(),
          "False discovery proportion from the estimated and the true "
          "coefficients. A variable counts when |beta| > eps.");
    m.def("tpp_dense",
          ctrex_py::strict([](const ComplexArray& beta_hat, const ComplexArray& beta, double eps) {
              return metrics::tpp_dense(vector_map(beta_hat, "beta_hat"), vector_map(beta, "beta"), eps);
          }),
          py::arg("beta_hat"), py::arg("beta"),
          py::arg("eps") = std::numeric_limits<double>::epsilon(),
          "True positive proportion from the estimated and the true "
          "coefficients. A variable counts when |beta| > eps.");
}

#endif /* CTREX_PYTHON_METRICS_BINDINGS_HPP */
