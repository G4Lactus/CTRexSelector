// ===================================================================================
// pca.hpp
// ===================================================================================
#ifndef CTREX_ML_METHODS_PCA_PCA_HPP
#define CTREX_ML_METHODS_PCA_PCA_HPP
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
#include <stdexcept>

// Eigen includes
#include <Eigen/Dense>

// ml_methods includes
#include <ctrex_ml_methods/svd/svd.hpp>

// utils includes
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_ml_methods::pca
namespace ctrex::ctrex_ml_methods::pca {

// ===================================================================================

/**
 * @brief Result of a complex PCA.
 */
struct PCAResult {
    /** @brief Principal component scores Z = U diag(S) (n x r). */
    ctrex::ctrex_utils::types::MatrixXcd Z;

    /** @brief Principal directions / loadings V (p x r). */
    ctrex::ctrex_utils::types::MatrixXcd V;

    /** @brief Explained variance per component: S_k^2 / (n - 1). */
    ctrex::ctrex_utils::types::VectorXd explained_variance;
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
     * @param num_components Number of components to keep (-1 = all).
     *
     * @return PCAResult with scores, loadings, and explained variances.
     */
    static PCAResult compute(
        const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
        Eigen::Index num_components = -1
    ) {
        using ctrex::ctrex_utils::types::MatrixXcd;

        const Eigen::Index n = X.rows();
        if (n < 2) {
            throw std::invalid_argument("PCA requires n >= 2.");
        }

        // Complex mean-centering per column
        MatrixXcd Xc = X;
        for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
            Xc.col(j).array() -= Xc.col(j).mean();
        }

        auto svd_result = ctrex::ctrex_ml_methods::svd::SVDSolver::compute(Xc);

        Eigen::Index r = svd_result.S.size();
        if (num_components > 0 && num_components < r) {
            r = num_components;
        }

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

} /* End of namespace ctrex::ctrex_ml_methods::pca */

#endif /* CTREX_ML_METHODS_PCA_PCA_HPP */
