// ============================================================================
// ml_bindings.hpp
// ============================================================================
/**
 * @file ml_bindings.hpp
 *
 * @brief pybind11 bindings for the ctrex_ml_methods layer: complex scalers,
 * Hermitian moments and coherence distance, hierarchical clustering, ridge
 * (+CV), the complex elastic-net CCD (+CV), SVD and PCA.
 *
 * @details Scalers are exposed with copy semantics (return the transformed
 * array) — simpler and safer for NumPy callers than in-place mutation.
 */
// ============================================================================
#ifndef CTREX_PYTHON_ML_BINDINGS_HPP
#define CTREX_PYTHON_ML_BINDINGS_HPP

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>
#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>
#include <ctrex_ml_methods/ridge_regression/ridge.hpp>
#include <ctrex_ml_methods/model_selection/ridge_cv.hpp>
#include <ctrex_ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ctrex_ml_methods/svd/svd.hpp>
#include <ctrex_ml_methods/pca/pca.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

namespace py = pybind11;

inline void bind_ml_methods(py::module& m) {
    namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
    namespace stats = ctrex::ctrex_ml_methods::stats;
    namespace hac = ctrex::ctrex_ml_methods::clustering::hierarchical;
    namespace ridge = ctrex::ctrex_ml_methods::ridge_regression;
    namespace ms = ctrex::ctrex_ml_methods::model_selection;
    namespace svd = ctrex::ctrex_ml_methods::svd;
    namespace pca = ctrex::ctrex_ml_methods::pca;
    namespace ct = ctrex::ctrex_utils::types;

    // ------------------------------------------------------------------
    // Complex scalers (scale_x / center-y, copy semantics)
    // ------------------------------------------------------------------
    m.def("scale_x",
          [](const ct::MatrixXcd& X, double eps) {
              ct::MatrixXcd X_scaled = X;
              const ct::VectorXd stds = scaler::scaleXInPlace(X_scaled, eps);
              return py::make_tuple(X_scaled, stds);
          },
          py::arg("X"), py::arg("eps") = ct::kEps,
          "Standardize columns (R scale_x semantics: center, divide by "
          "sqrt(sum |x|^2 / (n-1))). Returns (X_scaled, column_stds).");

    m.def("center_y",
          [](const ct::VectorXcd& y) {
              ct::VectorXcd y_centered = y;
              const ct::Scalar mean = scaler::centerYInPlace(y_centered);
              return py::make_tuple(y_centered, mean);
          },
          py::arg("y"),
          "Center a complex response vector. Returns (y_centered, mean).");

    // ------------------------------------------------------------------
    // Hermitian moments and coherence distance
    // ------------------------------------------------------------------
    m.def("hermitian_second_moment", &stats::hermitianSecondMoment,
          py::arg("X"),
          "UNCENTERED Hermitian second moment X^H X / (n-1) (R complex_cov "
          "quirk, deliberate).");
    m.def("complex_covariance", &stats::complexCovariance, py::arg("X"),
          "Centered complex covariance matrix.");
    m.def("complex_correlation", &stats::complexCorrelation, py::arg("cov"),
          "Complex correlation from a (Hermitian) covariance/moment matrix.");
    m.def("correlation_distance_matrix", &stats::correlationDistanceMatrix,
          py::arg("X"),
          "Coherence distance 1 - |rho| from the uncentered Hermitian moment "
          "(R complex_corr_dist).");

    // ------------------------------------------------------------------
    // Hierarchical clustering (R hclust / cutree compatible)
    // ------------------------------------------------------------------
    py::enum_<hac::LinkageMethod>(m, "LinkageMethod",
            "Agglomeration linkage (R hclust method names).")
        .value("Single", hac::LinkageMethod::Single)
        .value("Complete", hac::LinkageMethod::Complete)
        .value("Average", hac::LinkageMethod::Average)
        .value("WardD2", hac::LinkageMethod::WardD2)
        .export_values();

    py::class_<hac::MergeStep>(m, "MergeStep",
            "One dendrogram merge (SciPy/fastcluster id convention).")
        .def_readonly("cluster1", &hac::MergeStep::cluster1)
        .def_readonly("cluster2", &hac::MergeStep::cluster2)
        .def_readonly("distance", &hac::MergeStep::distance)
        .def_readonly("new_cluster_size", &hac::MergeStep::new_cluster_size);

    m.def("hclust", &hac::hclust, py::arg("dist"), py::arg("method"),
          "Agglomerative clustering on a precomputed distance matrix; "
          "returns height-sorted merges (matches R stats::hclust).");
    m.def("cutree_by_height", &hac::cutreeByHeight,
          py::arg("merges"), py::arg("p"), py::arg("h"),
          "Cut the dendrogram at height h (R cutree(h=...) semantics); "
          "returns 1-based labels by first appearance.");
    m.def("clusters_from_labels", &hac::clustersFromLabels, py::arg("labels"),
          "Group 0-based observation indices by cluster label.");

    // ------------------------------------------------------------------
    // Complex ridge regression (+ CV, R lambda_grid / lambda_cv ports)
    // ------------------------------------------------------------------
    m.def("ridge_solve", &ridge::RidgeSolver::solve,
          py::arg("X"), py::arg("y"), py::arg("lambda_"),
          "Solve the complex ridge problem (X^H X + lambda I) beta = X^H y "
          "(primal/dual dispatch on the problem shape).");

    m.def("lambda_grid", &ms::lambdaGrid,
          py::arg("X"), py::arg("y"), py::arg("epsilon"), py::arg("L"),
          "Log-spaced ridge lambda grid anchored at max_j |x_j^H y| / n.");

    py::class_<ms::RidgeCVResult>(m, "RidgeCVResult",
            "Result of the complex ridge cross-validation.")
        .def_readonly("best_lambda", &ms::RidgeCVResult::best_lambda)
        .def_readonly("lambda_1se", &ms::RidgeCVResult::lambda_1se)
        .def_readonly("cv_errors", &ms::RidgeCVResult::cv_errors)
        .def_readonly("lambdas", &ms::RidgeCVResult::lambdas);

    m.def("lambda_cv",
          [](const ct::MatrixXcd& X, const ct::VectorXcd& y, double epsilon,
             int L, int nfolds, unsigned int seed) {
              return ms::lambdaCV(X, y, epsilon, L, nfolds, seed);
          },
          py::arg("X"), py::arg("y"), py::arg("epsilon") = 1e-3,
          py::arg("L") = 100, py::arg("nfolds") = 10, py::arg("seed") = 0,
          "K-fold CV for the complex ridge lambda (R lambda_cv port, "
          "including its across-grid 1-SE quirk).");

    // ------------------------------------------------------------------
    // Complex elastic net via coordinate descent (glmnet-style)
    // ------------------------------------------------------------------
    py::class_<ms::ComplexEnetGaussian>(m, "ComplexEnetGaussian",
            "Complex pathwise coordinate-descent elastic net (glmnet-style; "
            "phase-preserving magnitude soft-threshold).")
        .def(py::init<>())
        .def("fit",
             [](ms::ComplexEnetGaussian& self, const ct::MatrixXcd& X,
                const ct::VectorXcd& y, double alpha, Eigen::Index n_lambda,
                double lambda_min_ratio, bool standardize, bool intercept,
                bool use_strong_rule, int max_iter, double tol) {
                 self.fit(X, y, alpha, n_lambda, lambda_min_ratio, standardize,
                          intercept, use_strong_rule, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("alpha") = 1.0,
             py::arg("n_lambda") = 100, py::arg("lambda_min_ratio") = -1.0,
             py::arg("standardize") = true, py::arg("intercept") = true,
             py::arg("use_strong_rule") = false, py::arg("max_iter") = 100000,
             py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path over an auto-generated glmnet-style lambda grid.")
        .def("fit_at",
             [](ms::ComplexEnetGaussian& self, const ct::MatrixXcd& X,
                const ct::VectorXcd& y, const ct::VectorXd& lambda_grid,
                double alpha, bool standardize, bool intercept,
                bool use_strong_rule, int max_iter, double tol) {
                 self.fit(X, y, lambda_grid, alpha, standardize, intercept,
                          use_strong_rule, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("lambda_grid"),
             py::arg("alpha") = 1.0, py::arg("standardize") = true,
             py::arg("intercept") = true, py::arg("use_strong_rule") = false,
             py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path at a caller-supplied lambda grid.")
        .def("lambdas", &ms::ComplexEnetGaussian::lambdas,
             py::return_value_policy::copy, "Lambda grid used (descending).")
        .def("coef", &ms::ComplexEnetGaussian::coef,
             py::return_value_policy::copy,
             "Complex coefficient path (p x n_lambda), original scale.")
        .def("intercepts", &ms::ComplexEnetGaussian::intercepts,
             py::return_value_policy::copy, "Complex intercepts per lambda.")
        .def("dev_ratio", &ms::ComplexEnetGaussian::dev_ratio,
             py::return_value_policy::copy,
             "Fraction of null deviance explained per lambda.")
        .def("converged", &ms::ComplexEnetGaussian::converged)
        .def("n_nonconverged", &ms::ComplexEnetGaussian::n_nonconverged)
        .def("predict", &ms::ComplexEnetGaussian::predict, py::arg("X_new"),
             "Predictions for new data (n_new x n_lambda).");

    py::class_<ms::ComplexEnetCV>(m, "ComplexEnetCV",
            "K-fold cross-validated complex elastic net (cv.glmnet analogue; "
            "SE across folds).")
        .def(py::init<>())
        .def("fit",
             [](ms::ComplexEnetCV& self, const ct::MatrixXcd& X,
                const ct::VectorXcd& y, double alpha, int n_folds,
                Eigen::Index n_lambda, double lambda_min_ratio,
                unsigned int seed, bool standardize, bool intercept,
                int max_iter, double tol) {
                 self.fit(X, y, alpha, n_folds, n_lambda, lambda_min_ratio,
                          seed, standardize, intercept, max_iter, tol);
             },
             py::arg("X"), py::arg("y"), py::arg("alpha") = 0.0,
             py::arg("n_folds") = 10, py::arg("n_lambda") = 100,
             py::arg("lambda_min_ratio") = -1.0, py::arg("seed") = 0,
             py::arg("standardize") = true, py::arg("intercept") = true,
             py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
             py::call_guard<py::gil_scoped_release>(),
             "Fit K-fold CV over a shared full-data lambda grid.")
        .def("lambdas", &ms::ComplexEnetCV::lambdas,
             py::return_value_policy::copy)
        .def("cv_mse", &ms::ComplexEnetCV::cv_mse,
             py::return_value_policy::copy)
        .def("cv_sem", &ms::ComplexEnetCV::cv_sem,
             py::return_value_policy::copy)
        .def("cv_min", &ms::ComplexEnetCV::cv_min, "lambda.min")
        .def("cv_1se", &ms::ComplexEnetCV::cv_1se, "lambda.1se")
        .def("index_min", &ms::ComplexEnetCV::index_min)
        .def("index_1se", &ms::ComplexEnetCV::index_1se);

    // ------------------------------------------------------------------
    // Complex SVD and PCA
    // ------------------------------------------------------------------
    py::class_<svd::SVDResult>(m, "SVDResult",
            "Thin complex SVD factors: X = U diag(S) V^H.")
        .def_readonly("U", &svd::SVDResult::U)
        .def_readonly("S", &svd::SVDResult::S)
        .def_readonly("V", &svd::SVDResult::V);

    m.def("svd_compute", &svd::SVDSolver::compute,
          py::arg("X"), py::arg("jacobi_threshold") = 16,
          "Thin complex SVD (Jacobi for small problems, BDC above).");

    py::class_<pca::PCAResult>(m, "PCAResult",
            "Complex PCA result: scores Z, loadings V, explained variance.")
        .def_readonly("Z", &pca::PCAResult::Z)
        .def_readonly("V", &pca::PCAResult::V)
        .def_readonly("explained_variance", &pca::PCAResult::explained_variance);

    m.def("pca_compute", &pca::PCA::compute,
          py::arg("X"), py::arg("num_components") = -1,
          "Complex PCA over the SVD of the centered data matrix.");
}

#endif /* CTREX_PYTHON_ML_BINDINGS_HPP */
