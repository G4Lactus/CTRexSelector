// ============================================================================
// ml_bindings.hpp
// ============================================================================
/**
 * @file ml_bindings.hpp
 *
 * @brief pybind11 bindings for the cml_methods layer: complex scalers,
 * Hermitian moments and coherence distance, hierarchical clustering, ridge,
 * the complex elastic-net CCD (+CV), SVD and PCA.
 *
 * @details Every function takes complex and real arrays in any memory order and
 * writes into none of them. A complex128 array in column order is read without a
 * copy, any other one is converted. The scalers return the transformed array.
 * An n_threads of None is the thread budget of the library at the call, the
 * default of the C++ functions.
 */
// ============================================================================
#ifndef CTREX_PYTHON_ML_BINDINGS_HPP
#define CTREX_PYTHON_ML_BINDINGS_HPP

#include <optional>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/svd/svd.hpp>
#include <cml_methods/pca/pca.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "binding_helpers.hpp"

namespace py = pybind11;

inline void bind_ml_methods(py::module& m) {
    namespace scaler = ctrex::ml_methods::scaler_methods;
    namespace stats = ctrex::ml_methods::stats;
    namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
    namespace ridge = ctrex::ml_methods::ridge;
    namespace ms = ctrex::ml_methods::model_selection;
    namespace svd = ctrex::ml_methods::svd;
    namespace pca = ctrex::ml_methods::pca;
    namespace ct = ctrex::utils::types;
    using ctrex::utils::openmp::get_num_threads;
    using ctrex_py::ComplexArray;
    using ctrex_py::matrix_map;
    using ctrex_py::vector_map;

    // ------------------------------------------------------------------
    // Complex scalers (scale_X_inplace / center_y_inplace on a copy)
    // ------------------------------------------------------------------
    m.def("scale_X",
          [](const ComplexArray& X, double eps) {
              ct::MatrixXcd X_scaled = matrix_map(X, "X");
              const ct::VectorXd stds = scaler::scale_X_inplace(X_scaled, eps);
              return py::make_tuple(X_scaled, stds);
          },
          py::arg("X"), py::arg("eps") = ct::epsilon,
          "Standardize the columns of a copy (center, divide by "
          "sqrt(sum |x|^2 / (n-1))). Returns (X_scaled, column_stds). "
          "X_scaled is a complex128 array, also for a real X, and X itself is "
          "never written.");

    m.def("center_y",
          [](const ComplexArray& y) {
              ct::VectorXcd y_centered = vector_map(y, "y");
              const ct::Scalar mean = scaler::center_y_inplace(y_centered);
              return py::make_tuple(y_centered, mean);
          },
          py::arg("y"),
          "Center a copy of a response vector. Returns (y_centered, mean). "
          "y_centered is a complex128 array, also for a real y, and y itself "
          "is never written.");

    // ------------------------------------------------------------------
    // Hermitian moments and coherence distance
    // ------------------------------------------------------------------
    m.def("hermitian_second_moment",
          [](const ComplexArray& X) { return stats::hermitian_second_moment(matrix_map(X, "X")); },
          py::arg("X"),
          "Hermitian second moment X^H X / (n-1) of X as it is, without "
          "centering. complex_covariance() centers the columns.");
    m.def("complex_covariance",
          [](const ComplexArray& X) { return stats::complex_covariance(matrix_map(X, "X")); },
          py::arg("X"),
          "Centered complex covariance matrix.");
    m.def("complex_corr",
          [](const ComplexArray& cov) { return stats::complex_corr(matrix_map(cov, "cov")); },
          py::arg("cov"),
          "Complex correlation from a (Hermitian) covariance/moment matrix.");
    m.def("corr_distance_matrix",
          [](const ComplexArray& X) { return stats::corr_distance_matrix(matrix_map(X, "X")); },
          py::arg("X"),
          "Coherence distance 1 - |rho| from the uncentered Hermitian moment.");

    // ------------------------------------------------------------------
    // Hierarchical clustering (R hclust / cutree compatible)
    // ------------------------------------------------------------------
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

    m.def("agglomerative_cluster", &hac::agglomerative_cluster, py::arg("distances"), py::arg("method"),
          py::arg("tie_tolerance") = 0.0,
          "Agglomerative clustering on a precomputed distance matrix; "
          "returns height-sorted merges (matches R stats::hclust). Two "
          "distances that differ by at most tie_tolerance are tied (0: exact "
          "comparison).");
    m.def("cut_tree_by_height", &hac::cut_tree_by_height,
          py::arg("merges"), py::arg("n_objects"), py::arg("height"),
          py::arg("tie_tolerance") = 0.0,
          "Cut the dendrogram of n_objects objects at a height (R "
          "cutree(h=...) semantics); "
          "returns 1-based labels by first appearance. tie_tolerance is the "
          "one of the clustering.");
    m.def("group_indices_by_label", &hac::group_indices_by_label,
          py::arg("labels"),
          "Group 0-based observation indices by cluster label.");

    // ------------------------------------------------------------------
    // Complex ridge regression
    // ------------------------------------------------------------------
    py::class_<ridge::Ridge>(m, "Ridge",
            "Static solver for complex ridge regression.")
        .def_static("solve",
                    [](const ComplexArray& X, const ComplexArray& y, double lambda,
                       std::optional<int> n_threads) {
                        return ridge::Ridge::solve(matrix_map(X, "X"), vector_map(y, "y"), lambda,
                                                   n_threads.value_or(get_num_threads()));
                    },
                    py::arg("X"), py::arg("y"), py::arg("lambda_"),
                    py::arg("n_threads") = py::none(),
                    "Solve the complex ridge problem (X^H X + lambda I) beta "
                    "= X^H y (primal/dual dispatch on the problem shape).");

    // ------------------------------------------------------------------
    // Complex elastic net via coordinate descent (glmnet-style)
    // ------------------------------------------------------------------
    // The overload of fit() with the grid comes first: under NumPy below 2.4 a grid of one value also converts to
    // a float, and the other overload would take it as alpha. fit_grid() is the same call under its own name.
    py::class_<ms::ElasticNet>(m, "ElasticNet",
            "Complex pathwise coordinate-descent elastic net (glmnet-style; "
            "phase-preserving magnitude soft-threshold).")
        .def(py::init([](std::optional<int> n_threads) {
                 return ms::ElasticNet(n_threads.value_or(get_num_threads()));
             }),
             py::arg("n_threads") = py::none())
        .def("set_num_threads", &ms::ElasticNet::set_num_threads,
             py::arg("n_threads"),
             "Set the thread budget of predict(), at least 1. fit() takes one "
             "thread.")
        .def("get_num_threads", &ms::ElasticNet::get_num_threads,
             "Thread budget of predict().")
        .def("fit",
             [](ms::ElasticNet& self, const ComplexArray& X, const ComplexArray& y,
                const Eigen::Ref<const ct::VectorXd>& lambda_grid,
                double alpha, bool standardize, bool intercept,
                int max_iter, double tol) {
                 self.fit_grid(matrix_map(X, "X"), vector_map(y, "y"), lambda_grid, alpha, standardize,
                               intercept, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("lambda_grid"),
             py::arg("alpha") = 1.0, py::arg("standardize") = true,
             py::arg("intercept") = true, py::arg("max_iter") = 100000,
             py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path at a caller-supplied lambda grid. max_iter is at "
             "least 1, and tol is positive and finite.")
        .def("fit",
             [](ms::ElasticNet& self, const ComplexArray& X, const ComplexArray& y,
                double alpha, Eigen::Index n_lambda,
                double lambda_min_ratio, bool standardize, bool intercept,
                int max_iter, double tol) {
                 self.fit(matrix_map(X, "X"), vector_map(y, "y"), alpha, n_lambda, lambda_min_ratio, standardize,
                          intercept, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("alpha") = 1.0,
             py::arg("n_lambda") = 100, py::arg("lambda_min_ratio") = -1.0,
             py::arg("standardize") = true, py::arg("intercept") = true,
             py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path over an auto-generated glmnet-style lambda grid. "
             "n_lambda is at least 2, and lambda_min_ratio lies in (0, 1) or is "
             "negative for the automatic one. max_iter is at least 1, and tol is "
             "positive and finite.")
        .def("fit_grid",
             [](ms::ElasticNet& self, const ComplexArray& X, const ComplexArray& y,
                const Eigen::Ref<const ct::VectorXd>& lambda_grid,
                double alpha, bool standardize, bool intercept,
                int max_iter, double tol) {
                 self.fit_grid(matrix_map(X, "X"), vector_map(y, "y"), lambda_grid, alpha, standardize,
                               intercept, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("lambda_grid"),
             py::arg("alpha") = 1.0, py::arg("standardize") = true,
             py::arg("intercept") = true, py::arg("max_iter") = 100000,
             py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path at a caller-supplied lambda grid. max_iter is at "
             "least 1, and tol is positive and finite.")
        .def("get_lambdas", &ms::ElasticNet::get_lambdas,
             py::return_value_policy::copy, "Lambda grid used (descending).")
        .def("get_coef", &ms::ElasticNet::get_coef,
             py::return_value_policy::copy,
             "Complex coefficient path (p x n_lambda), original scale.")
        .def("get_intercepts", &ms::ElasticNet::get_intercepts,
             py::return_value_policy::copy, "Complex intercepts per lambda.")
        .def("get_dev_ratio", &ms::ElasticNet::get_dev_ratio,
             py::return_value_policy::copy,
             "Fraction of null deviance explained per lambda.")
        .def("get_converged", &ms::ElasticNet::get_converged,
             "Whether every lambda reached the convergence tolerance.")
        .def("get_num_nonconverged", &ms::ElasticNet::get_num_nonconverged,
             "Number of lambda points that hit max_iter.")
        .def("predict",
             [](const ms::ElasticNet& self, const ComplexArray& X_new) {
                 return self.predict(matrix_map(X_new, "X_new"));
             },
             py::arg("X_new"),
             "Predictions for new data (n_new x n_lambda). Raises ValueError when X_new has another number of "
             "columns than the fit, also before a fit.");

    py::class_<ms::ElasticNetCV>(m, "ElasticNetCV",
            "K-fold cross-validated complex elastic net (cv.glmnet analogue; "
            "SE across folds).")
        .def(py::init<>())
        .def("fit",
             [](ms::ElasticNetCV& self, const ComplexArray& X, const ComplexArray& y,
                double alpha, int n_folds,
                Eigen::Index n_lambda, double lambda_min_ratio,
                unsigned int seed, bool standardize, bool intercept,
                int max_iter, double tol) {
                 self.fit(matrix_map(X, "X"), vector_map(y, "y"), alpha, n_folds, n_lambda, lambda_min_ratio,
                          seed, standardize, intercept, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("alpha") = 0.0,
             py::arg("n_folds") = 10, py::arg("n_lambda") = 100,
             py::arg("lambda_min_ratio") = -1.0, py::arg("seed") = 0,
             py::arg("standardize") = true, py::arg("intercept") = true,
             py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit K-fold CV over a shared full-data lambda grid. n_lambda is at "
             "least 2, and lambda_min_ratio lies in (0, 1) or is negative for "
             "the automatic one. max_iter is at least 1, and tol is positive "
             "and finite.")
        .def("get_lambdas", &ms::ElasticNetCV::get_lambdas,
             py::return_value_policy::copy, "Lambda grid used (descending).")
        .def("get_cv_mse", &ms::ElasticNetCV::get_cv_mse,
             py::return_value_policy::copy, "Mean CV MSE per lambda.")
        .def("get_cv_sem", &ms::ElasticNetCV::get_cv_sem,
             py::return_value_policy::copy,
             "Standard error of the CV MSE per lambda.")
        .def("get_cv_min", &ms::ElasticNetCV::get_cv_min, "lambda.min")
        .def("get_cv_1se", &ms::ElasticNetCV::get_cv_1se, "lambda.1se")
        .def("get_index_min", &ms::ElasticNetCV::get_index_min,
             "0-based index of lambda.min.")
        .def("get_index_1se", &ms::ElasticNetCV::get_index_1se,
             "0-based index of lambda.1se.")
        .def("get_num_nonconverged", &ms::ElasticNetCV::get_num_nonconverged,
             "Number of fits, one per lambda on the full data and on every "
             "fold, that stopped at max_iter without convergence.");

    // ------------------------------------------------------------------
    // Complex SVD and PCA
    // ------------------------------------------------------------------
    py::enum_<svd::SVDMethod>(m, "SVDMethod", "Algorithm of the SVD.")
        .value("JACOBI", svd::SVDMethod::JACOBI,
               "Jacobi SVD (default), slow on large matrices.")
        .value("DIVIDE_AND_CONQUER", svd::SVDMethod::DIVIDE_AND_CONQUER,
               "Eigen's BDCSVD, about 30 times faster on large matrices.")
        .export_values();

    py::class_<svd::SVDResult>(m, "SVDResult",
            "Thin complex SVD factors: X = U diag(S) V^H.")
        .def_readonly("U", &svd::SVDResult::U)
        .def_readonly("S", &svd::SVDResult::S)
        .def_readonly("V", &svd::SVDResult::V);

    py::class_<svd::SVD>(m, "SVD", "Complex SVD solver.")
        .def_static("compute",
                    [](const ComplexArray& X, svd::SVDMethod method,
                       std::optional<int> n_threads) {
                        return svd::SVD::compute(matrix_map(X, "X"), method, n_threads.value_or(get_num_threads()));
                    },
                    py::arg("X"), py::arg("method") = svd::SVDMethod::JACOBI,
                    py::arg("n_threads") = py::none(),
                    "Thin SVD of a complex matrix. Only DIVIDE_AND_CONQUER uses "
                    "the threads.");

    py::class_<pca::PCAResult>(m, "PCAResult",
            "Complex PCA result: scores Z, loadings V, explained variance.")
        .def_readonly("Z", &pca::PCAResult::Z)
        .def_readonly("V", &pca::PCAResult::V)
        .def_readonly("explained_variance", &pca::PCAResult::explained_variance);

    py::class_<pca::PCA>(m, "PCA",
            "Complex PCA over the SVD of the centered data matrix.")
        .def_static("fit",
                    [](const ComplexArray& X, Eigen::Index n_components,
                       svd::SVDMethod svd_method, std::optional<int> n_threads) {
                        return pca::PCA::fit(matrix_map(X, "X"), n_components, svd_method,
                                             n_threads.value_or(get_num_threads()));
                    },
                    py::arg("X"), py::arg("n_components") = -1,
                    py::arg("svd_method") = svd::SVDMethod::JACOBI,
                    py::arg("n_threads") = py::none(),
                    "Complex PCA of X. n_components lies in [1, min(n, p)], and "
                    "-1 (default) keeps all. Only DIVIDE_AND_CONQUER uses the "
                    "threads.");
}

#endif /* CTREX_PYTHON_ML_BINDINGS_HPP */
