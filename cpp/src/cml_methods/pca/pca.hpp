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

// Embedded into namespace ctrex::cml_methods::pca
namespace ctrex::cml_methods::pca {

// ===================================================================================

/**
 * @brief Result of a complex PCA.
 */
struct PCAResult {
    /** @brief Principal component scores Z = U diag(S) (n x r). */
    ctrex::cutils::types::MatrixXcd Z;

    /** @brief Principal directions / loadings V (p x r). */
    ctrex::cutils::types::MatrixXcd V;

    /** @brief Explained variance per component: S_k^2 / (n - 1). */
    ctrex::cutils::types::VectorXd explained_variance;
};


/**
 * @brief Complex PCA over the SVD of the centered data matrix.
 */
class PCA {
public:
    /**
     * @brief Compute the complex PCA of X.
     *
     * @param X Complex data matrix (n x p), n >= 2.
     * @param n_components Number of components to keep, in [1, min(n, p)] (-1 = all).
     * @param method Algorithm of the SVD (default: JACOBI).
     * @param n_threads Thread budget of the SVD, at least 1 (default: the library's). Only
     *                  DIVIDE_AND_CONQUER uses it (see SVD::compute()).
     *
     * @return PCAResult with scores, loadings, and explained variances.
     *
     * @throws std::invalid_argument if n_threads < 1, n < 2, or n_components is neither -1 nor in
     *         [1, min(n, p)].
     */
    static PCAResult compute(
        const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
        Eigen::Index n_components = -1,
        ctrex::cml_methods::svd::SVDMethod method = ctrex::cml_methods::svd::SVDMethod::JACOBI,
        int n_threads = ctrex::cutils::openmp::get_num_threads()
    ) {
        using ctrex::cutils::types::MatrixXcd;

        if (n_threads < 1) {
            throw std::invalid_argument("PCA: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        // Eigen's products run on the budget for the scope of the call
        const ctrex::cutils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads);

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

        // Complex mean-centering per column
        MatrixXcd Xc = X;
        for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
            Xc.col(j).array() -= Xc.col(j).mean();
        }

        auto svd_result = ctrex::cml_methods::svd::SVD::compute(Xc, method, n_threads);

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

} /* End of namespace ctrex::cml_methods::pca */

#endif /* CML_METHODS_PCA_PCA_HPP */
