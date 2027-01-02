// ============================================================================
// clustering_bindings.hpp
// ============================================================================
/**
 * @file clustering_bindings.hpp
 *
 * @brief pybind11 bindings for the hierarchical agglomerative clustering of the
 * cml_methods layer (R hclust / cutree compatible).
 */
// ============================================================================
#ifndef CTREX_PYTHON_CLUSTERING_BINDINGS_HPP
#define CTREX_PYTHON_CLUSTERING_BINDINGS_HPP

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>

#include "binding_helpers.hpp"

namespace py = pybind11;

inline void bind_clustering(py::module& m) {
    namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;

    py::enum_<hac::LinkageMethod>(m, "LinkageMethod",
            "Agglomeration linkage (R hclust method names).")
        .value("SINGLE", hac::LinkageMethod::SINGLE, "R 'single'.")
        .value("COMPLETE", hac::LinkageMethod::COMPLETE, "R 'complete'.")
        .value("AVERAGE", hac::LinkageMethod::AVERAGE, "R 'average'.")
        .value("WPGMA", hac::LinkageMethod::WPGMA,
               "R 'mcquitty': the distance to a merged cluster is the mean of "
               "the distances to its two parts, whatever their sizes.")
        .value("WARD", hac::LinkageMethod::WARD, "R 'ward.D2'.")
        .export_values();

    py::class_<hac::MergeStep>(m, "MergeStep",
            "One dendrogram merge (SciPy/fastcluster id convention).")
        .def_readonly("cluster1", &hac::MergeStep::cluster1)
        .def_readonly("cluster2", &hac::MergeStep::cluster2)
        .def_readonly("distance", &hac::MergeStep::distance)
        .def_readonly("new_cluster_size", &hac::MergeStep::new_cluster_size);

    m.def("agglomerative_cluster",
          ctrex_py::strict([](const ctrex_py::RealArray& distances, hac::LinkageMethod method, double tie_tolerance) {
              return hac::agglomerative_cluster(ctrex_py::real_matrix_map(distances, "distances"), method,
                                                tie_tolerance);
          }),
          py::arg("distances"), py::arg("method"), py::arg("tie_tolerance") = 0.0,
          "Agglomerative clustering on a precomputed distance matrix; "
          "returns height-sorted merges (matches R stats::hclust). Two "
          "distances that differ by at most tie_tolerance are tied (0: exact "
          "comparison).");
    m.def("cut_tree_by_height", ctrex_py::strict(&hac::cut_tree_by_height),
          py::arg("merges"), py::arg("n_objects"), py::arg("height"),
          py::arg("tie_tolerance") = 0.0,
          "Cut the dendrogram of n_objects objects at a height (R "
          "cutree(h=...) semantics); "
          "returns 1-based labels by first appearance. tie_tolerance is the "
          "one of the clustering.");
    m.def("group_indices_by_label", ctrex_py::strict(&hac::group_indices_by_label),
          py::arg("labels"),
          "Group 0-based observation indices by cluster label.");
}

#endif /* CTREX_PYTHON_CLUSTERING_BINDINGS_HPP */
