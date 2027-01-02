// ============================================================================
// ml_bindings.hpp
// ============================================================================
/**
 * @file ml_bindings.hpp
 *
 * @brief pybind11 bindings for the cml_methods layer: complex scalers,
 * Hermitian moments and coherence distance, ridge, the complex elastic-net
 * CCD (+CV), SVD and PCA.
 *
 * @details Every function takes complex and real arrays in any memory order and
 * writes into none of them. A complex128 array in column order is read without a
 * copy, any other one is converted. The scalers return the transformed array.
 * An n_threads of None is the thread budget of the library at the call, and at
 * the construction for a class that holds a budget, the default in C++.
 */
// ============================================================================
#ifndef CTREX_PYTHON_ML_BINDINGS_HPP
#define CTREX_PYTHON_ML_BINDINGS_HPP

#include <optional>
#include <string>
#include <type_traits>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/typing.h>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/data_transformer.hpp>
#include <cml_methods/scaler_methods/lp_norm_scaler.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cml_methods/stats/complex_moments.hpp>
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
    // Complex scalers (the copying methods, and center_y_inplace on a copy)
    // ------------------------------------------------------------------
    // The methods that the two scalers share. The in-place ones stay in C++: they cannot take a real-valued array.
    const auto def_scaler_methods = [](auto& cls) {
        using Scaler = typename std::remove_reference_t<decltype(cls)>::type;
        cls.def("set_num_threads",
                ctrex_py::strict([](Scaler& self, int n_threads) { self.set_num_threads(n_threads); }),
                py::arg("n_threads"),
                "Set the thread budget of the column passes, at least 1. No "
                "result depends on it.")
            .def("get_num_threads", &Scaler::get_num_threads,
                 "Thread budget of the column passes.")
            .def("fit",
                 ctrex_py::strict([](Scaler& self, const ComplexArray& X, double thresh) -> Scaler& {
                     self.fit(matrix_map(X, "X"), thresh);
                     return self;
                 }),
                 py::arg("X"), py::arg("thresh") = scaler::constant_column_thresh,
                 py::return_value_policy::reference_internal,
                 "Compute the centers and the scales of the columns of X, which "
                 "is never written, and return the scaler. thresh lies in [0, 1). "
                 "Raises ValueError for a NaN or an infinity in X, and an earlier "
                 "fit stays then.")
            .def("transform",
                 [](const Scaler& self, const ComplexArray& X) { return self.transform(matrix_map(X, "X")); },
                 py::arg("X"),
                 "Return (X - centers) / scales as a new complex128 array. Raises "
                 "ValueError when X has another number of columns than the fit, "
                 "and RuntimeError before a fit, as every getter of the fit.")
            .def("fit_transform",
                 ctrex_py::strict([](Scaler& self, const ComplexArray& X, double thresh) {
                     return self.fit_transform(matrix_map(X, "X"), thresh);
                 }),
                 py::arg("X"), py::arg("thresh") = scaler::constant_column_thresh,
                 "Fit X and return its transform as a new complex128 array.")
            .def("inverse_transform",
                 [](const Scaler& self, const ComplexArray& X_scaled) {
                     return self.inverse_transform(matrix_map(X_scaled, "X_scaled"));
                 },
                 py::arg("X_scaled"),
                 "Return X_scaled * scales + centers as a new complex128 array, "
                 "which undoes transform() up to rounding.")
            .def("get_centers", &Scaler::get_centers, py::return_value_policy::copy,
                 "Complex centers of the columns, zeros without centering.")
            .def("get_scales", &Scaler::get_scales, py::return_value_policy::copy,
                 "Real scales of the columns, ones without scaling.")
            .def("get_dropped_indices", &Scaler::get_dropped_indices, py::return_value_policy::copy,
                 "0-based indices of the constant columns, ascending.")
            .def("get_center", &Scaler::get_center, "Whether the columns are centered.")
            .def("get_scale", &Scaler::get_scale, "Whether the columns are scaled.")
            .def("is_fitted", &Scaler::is_fitted, "Whether a fit succeeded so far.");
    };

    // The switches take a bool alone: a thread count in their place would be converted and lost
    py::class_<scaler::ZScoreScaler> z_score_scaler(m, "ZScoreScaler",
            "Z-score scaling of the columns of a complex or real matrix. center "
            "subtracts the complex mean, and scale divides by "
            "sqrt(sum |x - center|^2 / (n - 1)), with the center 0 when center is "
            "off.\n\n"
            "A column is constant when its statistic is at most thresh times the "
            "one around 0. It is divided by the latter (a zero column by 1), and "
            "get_dropped_indices() names it.");
    z_score_scaler.def(py::init(ctrex_py::strict([](bool center, bool scale, std::optional<int> n_threads) {
                           return scaler::ZScoreScaler(center, scale, n_threads.value_or(get_num_threads()));
                       })),
                       py::arg("center") = true, py::arg("scale") = true,
                       py::arg("n_threads") = py::none());
    def_scaler_methods(z_score_scaler);

    using NormType = scaler::LpNormScaler::NormType;
    py::enum_<NormType>(m, "NormType", "Norm of LpNormScaler.")
        .value("L1", NormType::L1, "Sum of the moduli.")
        .value("L2", NormType::L2, "Euclidean norm (default).")
        .export_values();

    py::class_<scaler::LpNormScaler> lp_norm_scaler(m, "LpNormScaler",
            "Scaling of the columns of a complex or real matrix to the L1 or L2 "
            "norm 1. center subtracts the complex mean, and scale divides by the "
            "norm of what is left.\n\n"
            "A column is constant when this norm is at most thresh times the norm "
            "of the column itself. It is divided by the latter (a zero column by "
            "1), and get_dropped_indices() names it.");
    lp_norm_scaler.def(py::init(ctrex_py::strict([](NormType norm_type, bool center, bool scale,
                                                    std::optional<int> n_threads) {
                           return scaler::LpNormScaler(norm_type, center, scale,
                                                       n_threads.value_or(get_num_threads()));
                       })),
                       py::arg("norm_type") = NormType::L2, py::arg("center") = true,
                       py::arg("scale") = true, py::arg("n_threads") = py::none());
    def_scaler_methods(lp_norm_scaler);
    lp_norm_scaler.def("get_norm_type", &scaler::LpNormScaler::get_norm_type,
                       "Norm of the scaler, NormType.L1 or NormType.L2.");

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
    // Complex ridge regression
    // ------------------------------------------------------------------
    py::class_<ridge::Ridge>(m, "Ridge",
            "Static solver for complex ridge regression.")
        .def_static("solve",
                    ctrex_py::strict([](const ComplexArray& X, const ComplexArray& y, double lambda,
                                        std::optional<int> n_threads) {
                        return ridge::Ridge::solve(matrix_map(X, "X"), vector_map(y, "y"), lambda,
                                                   n_threads.value_or(get_num_threads()));
                    }),
                    py::arg("X"), py::arg("y"), py::arg("lambda_"),
                    py::arg("n_threads") = py::none(),
                    "Solve the complex ridge problem (X^H X + lambda I) beta "
                    "= X^H y (primal/dual dispatch on the problem shape).");

    // ------------------------------------------------------------------
    // Complex elastic net via coordinate descent (glmnet-style)
    // ------------------------------------------------------------------
    // fit() has an overload with a grid and one with alpha. alpha takes a number alone, so an array is always a grid.
    // fit_grid() is the call with the grid under its own name.
    py::class_<ms::ElasticNet>(m, "ElasticNet",
            "Complex pathwise coordinate-descent elastic net (glmnet-style; "
            "phase-preserving magnitude soft-threshold).")
        .def(py::init(ctrex_py::strict([](std::optional<int> n_threads) {
                 return ms::ElasticNet(n_threads.value_or(get_num_threads()));
             })),
             py::arg("n_threads") = py::none())
        .def("set_num_threads",
             ctrex_py::strict([](ms::ElasticNet& self, int n_threads) { self.set_num_threads(n_threads); }),
             py::arg("n_threads"),
             "Set the thread budget of predict(), at least 1. fit() takes one "
             "thread.")
        .def("get_num_threads", &ms::ElasticNet::get_num_threads,
             "Thread budget of predict().")
        .def("fit",
             ctrex_py::strict([](ms::ElasticNet& self, const ComplexArray& X, const ComplexArray& y,
                                 const ctrex_py::RealArray& lambda_grid,
                                 double alpha, bool standardize, bool intercept,
                                 int max_iter, double tol) -> ms::ElasticNet& {
                 self.fit_grid(matrix_map(X, "X"), vector_map(y, "y"),
                               ctrex_py::real_vector_map(lambda_grid, "lambda_grid"), alpha, standardize,
                               intercept, max_iter, tol);
                 return self;
             }),
             py::arg("X"), py::arg("y"), py::arg("lambda_grid"),
             py::arg("alpha") = 1.0, py::arg("standardize") = true,
             py::arg("intercept") = true, py::arg("max_iter") = 100000,
             py::arg("tol") = 1e-7, py::return_value_policy::reference_internal,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path at a caller-supplied lambda grid. max_iter is at "
             "least 1, and tol is positive and finite.")
        .def("fit",
             ctrex_py::strict([](ms::ElasticNet& self, const ComplexArray& X, const ComplexArray& y,
                                 double alpha, Eigen::Index n_lambda,
                                 double lambda_min_ratio, bool standardize, bool intercept,
                                 int max_iter, double tol) -> ms::ElasticNet& {
                 self.fit(matrix_map(X, "X"), vector_map(y, "y"), alpha, n_lambda, lambda_min_ratio, standardize,
                          intercept, max_iter, tol);
                 return self;
             }),
             py::arg("X"), py::arg("y"), py::arg("alpha") = 1.0,
             py::arg("n_lambda") = 100, py::arg("lambda_min_ratio") = -1.0,
             py::arg("standardize") = true, py::arg("intercept") = true,
             py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
             py::return_value_policy::reference_internal,
             py::call_guard<py::gil_scoped_release>(),
             "Fit the path over an auto-generated glmnet-style lambda grid. "
             "n_lambda is at least 2, and lambda_min_ratio lies in (0, 1) or is "
             "negative for the automatic one. max_iter is at least 1, and tol is "
             "positive and finite.")
        .def("fit_grid",
             ctrex_py::strict([](ms::ElasticNet& self, const ComplexArray& X, const ComplexArray& y,
                                 const ctrex_py::RealArray& lambda_grid,
                                 double alpha, bool standardize, bool intercept,
                                 int max_iter, double tol) -> ms::ElasticNet& {
                 self.fit_grid(matrix_map(X, "X"), vector_map(y, "y"),
                               ctrex_py::real_vector_map(lambda_grid, "lambda_grid"), alpha, standardize,
                               intercept, max_iter, tol);
                 return self;
             }),
             py::arg("X"), py::arg("y"), py::arg("lambda_grid"),
             py::arg("alpha") = 1.0, py::arg("standardize") = true,
             py::arg("intercept") = true, py::arg("max_iter") = 100000,
             py::arg("tol") = 1e-7, py::return_value_policy::reference_internal,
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
             ctrex_py::strict([](ms::ElasticNetCV& self, const ComplexArray& X, const ComplexArray& y,
                                 double alpha, int n_folds,
                                 Eigen::Index n_lambda, double lambda_min_ratio,
                                 unsigned int seed, bool standardize, bool intercept,
                                 int max_iter, double tol) -> ms::ElasticNetCV& {
                 self.fit(matrix_map(X, "X"), vector_map(y, "y"), alpha, n_folds, n_lambda, lambda_min_ratio,
                          seed, standardize, intercept, max_iter, tol);
                 return self;
             }),
             py::arg("X"), py::arg("y"), py::arg("alpha") = 0.0,
             py::arg("n_folds") = 10, py::arg("n_lambda") = 100,
             py::arg("lambda_min_ratio") = -1.0, py::arg("seed") = 0,
             py::arg("standardize") = true, py::arg("intercept") = true,
             py::arg("max_iter") = 100000, py::arg("tol") = 1e-7,
             py::return_value_policy::reference_internal,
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

    // Returns the number of components of an argument that is bound as an object. An SVDMethod converts to an integer,
    // so it would be taken as a number of components. method_argument names its place in the constructor.
    const auto component_count = [](const py::object& n_components, const std::string& function,
                                    const std::string& method_argument) {
        if (py::isinstance<svd::SVDMethod>(n_components)) {
            throw py::type_error(function + ": n_components must be an integer. Got an SVDMethod, which is an argument "
                                            "of the constructor: " + method_argument + ".");
        }
        // A bool, another enumerator and an array of one value convert to an integer as well
        if (!ctrex_py::is_integer(n_components)) {
            throw py::type_error(function + ": n_components must be an integer. Got: " +
                                 py::str(py::type::of(n_components)).cast<std::string>());
        }
        try {
            return n_components.cast<Eigen::Index>();
        } catch (const py::cast_error&) {
            const auto integer = py::reinterpret_steal<py::object>(PyNumber_Index(n_components.ptr()));
            if (integer) {
                // Python refuses to print an integer of thousands of digits, so a long one is named by its size
                const auto bits = integer.attr("bit_length")().cast<std::size_t>();
                throw py::type_error(function + ": n_components must be a signed 64-bit integer. Got" +
                                     (bits <= 256 ? ": " + py::str(integer).cast<std::string>()
                                                  : " an integer of " + std::to_string(bits) + " bits."));
            }
            PyErr_Clear();  // the object is no integer
            throw py::type_error(function + ": n_components must be an integer. Got: " +
                                 py::str(py::type::of(n_components)).cast<std::string>());
        }
    };

    py::class_<svd::SVDResult>(m, "SVDResult",
            "Thin complex SVD factors: X = U diag(S) V^H.")
        .def_readonly("U", &svd::SVDResult::U)
        .def_readonly("S", &svd::SVDResult::S)
        .def_readonly("V", &svd::SVDResult::V);

    py::class_<svd::SVD>(m, "SVD",
            "Complex SVD solver. The object holds the algorithm and the thread "
            "budget, and compute() takes the matrix.")
        .def(py::init(ctrex_py::strict([](svd::SVDMethod method, std::optional<int> n_threads) {
                 return svd::SVD(method, n_threads.value_or(get_num_threads()));
             })),
             py::arg("method") = svd::SVDMethod::JACOBI, py::arg("n_threads") = py::none())
        .def("set_num_threads",
             ctrex_py::strict([](svd::SVD& self, int n_threads) { self.set_num_threads(n_threads); }),
             py::arg("n_threads"),
             "Set the thread budget of compute(), at least 1. Only "
             "DIVIDE_AND_CONQUER uses the threads.")
        .def("get_num_threads", &svd::SVD::get_num_threads,
             "Thread budget of compute().")
        .def("compute",
             [component_count](const svd::SVD& self, const ComplexArray& X,
                               const py::typing::Union<ctrex_py::Strict<Eigen::Index>>& n_components) {
                 const Eigen::Index components = component_count(n_components, "SVD.compute()", "SVD(method=...)");
                 return self.compute(matrix_map(X, "X"), components);
             },
             py::arg("X"), py::arg("n_components") = -1,
             "Thin SVD of X with its n_components leading triplets. "
             "n_components lies in [1, min(n, p)], and -1 (default) keeps all.");

    py::class_<pca::PCAResult>(m, "PCAResult",
            "Complex PCA result: scores Z, loadings V, explained variance.")
        .def_readonly("Z", &pca::PCAResult::Z)
        .def_readonly("V", &pca::PCAResult::V)
        .def_readonly("explained_variance", &pca::PCAResult::explained_variance);

    // A switch takes a bool alone: a number of components in the place of center would be read as a switch
    py::class_<pca::PCA>(m, "PCA",
            "Complex PCA over the SVD of the centered data matrix. The object "
            "holds the settings, fit() takes the data, and the getters and "
            "transform() read the last fit. center subtracts the complex mean "
            "of each column, and normalize then divides each column by its norm.")
        .def(py::init(ctrex_py::strict([](bool center, bool normalize, svd::SVDMethod svd_method,
                                          std::optional<int> n_threads) {
                 return pca::PCA(center, normalize, svd_method, n_threads.value_or(get_num_threads()));
             })),
             py::arg("center") = true, py::arg("normalize") = false,
             py::arg("svd_method") = svd::SVDMethod::JACOBI,
             py::arg("n_threads") = py::none())
        .def("set_num_threads",
             ctrex_py::strict([](pca::PCA& self, int n_threads) { self.set_num_threads(n_threads); }),
             py::arg("n_threads"),
             "Set the thread budget of transform() and of the SVD in fit(), at "
             "least 1. In fit() only DIVIDE_AND_CONQUER uses the threads.")
        .def("get_num_threads", &pca::PCA::get_num_threads,
             "Thread budget of transform() and of the SVD in fit().")
        .def("fit",
             [component_count](pca::PCA& self, const ComplexArray& X,
                               const py::typing::Union<ctrex_py::Strict<Eigen::Index>>& n_components) {
                 const Eigen::Index components = component_count(n_components, "PCA.fit()", "PCA(svd_method=...)");
                 return self.fit(matrix_map(X, "X"), components);
             },
             py::arg("X"), py::arg("n_components") = -1,
             "Fit X, which is never written, and return the result. "
             "n_components lies in [1, min(n, p)], and -1 (default) keeps all.")
        .def("transform",
             [](const pca::PCA& self, const ComplexArray& X_new) {
                 return self.transform(matrix_map(X_new, "X_new"));
             },
             py::arg("X_new"),
             "Scores of new rows on the fitted components: ((X_new - means) / "
             "norms) V. Raises ValueError when X_new has another number of "
             "columns than the fit, and RuntimeError before a fit, as every "
             "getter of the fit.")
        .def("get_means", &pca::PCA::get_means,
             py::return_value_policy::copy,
             "Column means of the fitted X, zeros without centering.")
        .def("get_norms", &pca::PCA::get_norms,
             py::return_value_policy::copy,
             "Column norms of the fitted X after the centering, ones without "
             "normalization. A zero column, and under center=True a column that "
             "is constant about its mean, is divided by 1 and reported as 1. "
             "Under center=False a constant column that is not zero has its own "
             "norm.")
        .def("get_loadings", &pca::PCA::get_loadings,
             py::return_value_policy::copy, "Loadings (p x r), the V of the result.")
        .def("get_explained_variance", &pca::PCA::get_explained_variance,
             py::return_value_policy::copy, "Explained variance per component.")
        .def("get_scores", &pca::PCA::get_scores,
             py::return_value_policy::copy,
             "Scores of the fitted X (n x r), the Z of the result.");
}

#endif /* CTREX_PYTHON_ML_BINDINGS_HPP */
