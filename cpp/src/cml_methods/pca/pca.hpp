// ===================================================================================
// pca.hpp
// ===================================================================================
#ifndef CML_METHODS_PCA_PCA_HPP
#define CML_METHODS_PCA_PCA_HPP
// ===================================================================================
/**
 * @file pca.hpp
 *
 * @brief Complex principal component analysis via SVD.
 *
 * @details Columns of the input are complex-mean-centered, then the thin SVD
 * Xc = U diag(S) V^H yields:
 * - scores Z = U diag(S) (n x r, complex),
 * - loadings V (p x r, complex, unitary columns),
 * - explained variance S_k^2 / (n - 1) (real, descending).
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// ml_methods includes
#include <cml_methods/svd/svd.hpp>

// utils includes
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::pca
namespace ctrex::ml_methods::pca {

// ===================================================================================

/**
 * @brief Result of a complex PCA.
 */
struct PCAResult {
    /** @brief Principal component scores Z = U diag(S) (n x r). */
    ct::MatrixXcd Z;

    /** @brief Principal directions / loadings V (p x r). */
    ct::MatrixXcd V;

    /** @brief Explained variance per component: S_k^2 / (n - 1). */
    ct::VectorXd explained_variance;
};


/**
 * @brief Complex PCA over the SVD of the centered data matrix.
 */
class PCA {
public:
    /**
     * @brief Fit the complex PCA of X.
     *
     * @param X Complex data matrix (n x p), n >= 2.
     * @param n_components Number of components to keep, in [1, min(n, p)] (-1 = all).
     * @param svd_method Algorithm of the SVD (default: JACOBI).
     * @param n_threads Thread budget of the SVD, at least 1 (default: the library's). Only
     *                  DIVIDE_AND_CONQUER uses it (see SVD::compute()).
     *
     * @return PCAResult with scores, loadings, and explained variances.
     *
     * @throws std::invalid_argument if n_threads < 1, n < 2, n_components is neither -1 nor in
     *         [1, min(n, p)], or a value of X is not finite.
     */
    static PCAResult fit(
        const Eigen::Ref<const ct::MatrixXcd>& X,
        Eigen::Index n_components = -1,
        ctrex::ml_methods::svd::SVDMethod svd_method = ctrex::ml_methods::svd::SVDMethod::JACOBI,
        int n_threads = ctrex::utils::openmp::get_num_threads()
    ) {

        if (n_threads < 1) {
            throw std::invalid_argument("PCA: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        // Eigen's products run on the budget for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads);

        const Eigen::Index n = X.rows();
        if (n < 2) {
            throw std::invalid_argument(
                "PCA: the number of rows of X must be >= 2, because the variance needs two samples. Got: " +
                std::to_string(n));
        }

        if (n_components < 1 && n_components != -1) {
            throw std::invalid_argument(
                "PCA: n_components must be >= 1, or -1 for all components. Got: " + std::to_string(n_components));
        }
        if (n_components > std::min(n, X.cols())) {
            throw std::invalid_argument(
                "PCA: n_components must be <= min(n, p). Got: n_components = " + std::to_string(n_components) +
                ", n = " + std::to_string(n) + ", p = " + std::to_string(X.cols()));
        }

        // The check reads the caller's values: a centered column with one NaN is NaN in every row
        ctrex::ml_methods::svd::refuse_non_finite("PCA", X);

        // Complex mean-centering per column
        ct::MatrixXcd Xc = X;
        for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
            Xc.col(j).array() -= Xc.col(j).mean();
        }

        auto svd_result = ctrex::ml_methods::svd::SVD::compute(Xc, svd_method, n_threads);

        const Eigen::Index r = n_components == -1 ? svd_result.S.size() : n_components;

        PCAResult result;
        result.Z = svd_result.U.leftCols(r) *
                   svd_result.S.head(r).asDiagonal();
        result.V = svd_result.V.leftCols(r);
        result.explained_variance =
            svd_result.S.head(r).array().square() /
            static_cast<double>(n - 1);
        return result;
    }
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::pca */

#endif /* CML_METHODS_PCA_PCA_HPP */
