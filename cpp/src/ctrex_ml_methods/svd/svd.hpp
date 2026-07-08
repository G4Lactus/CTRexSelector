// ===================================================================================
// svd.hpp
// ===================================================================================
#ifndef CTREX_ML_METHODS_SVD_SVD_HPP
#define CTREX_ML_METHODS_SVD_SVD_HPP
// ===================================================================================
/**
 * @file svd.hpp
 *
 * @brief Complex singular value decomposition wrapper.
 *
 * @details Thin SVD X = U diag(S) V^H for complex matrices. Dispatches by
 * problem size (mirroring the real-valued reference SVDSolver): exact Jacobi
 * SVD for small problems (high accuracy), divide-and-conquer BDCSVD for
 * larger ones (both are complex-native in Eigen).
 */
// ===================================================================================

// std includes
#include <stdexcept>

// Eigen includes
#include <Eigen/Dense>
#include <Eigen/SVD>

// utils includes
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_ml_methods::svd
namespace ctrex::ctrex_ml_methods::svd {

// ===================================================================================

/**
 * @brief Thin SVD factors of a complex matrix: X = U diag(S) V^H.
 */
struct SVDResult {
    /** @brief Left singular vectors (n x r), complex, unitary columns. */
    ctrex::ctrex_utils::types::MatrixXcd U;

    /** @brief Singular values (r), real, non-negative, descending. */
    ctrex::ctrex_utils::types::VectorXd S;

    /** @brief Right singular vectors (p x r), complex, unitary columns. */
    ctrex::ctrex_utils::types::MatrixXcd V;
};


/**
 * @brief Dimension-aware complex SVD solver.
 */
class SVDSolver {
public:
    /**
     * @brief Compute the thin SVD of a complex matrix.
     *
     * @param X Complex matrix (n x p).
     * @param jacobi_threshold Use exact Jacobi SVD when min(n, p) is at or
     * below this size; BDCSVD (divide-and-conquer) above it.
     *
     * @return SVDResult with thin U, S, V.
     */
    static SVDResult compute(
        const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
        Eigen::Index jacobi_threshold = 16
    ) {
        using ctrex::ctrex_utils::types::MatrixXcd;

        if (X.size() == 0) {
            throw std::invalid_argument("SVD input must be non-empty.");
        }

        SVDResult result;
        if (std::min(X.rows(), X.cols()) <= jacobi_threshold) {
            Eigen::JacobiSVD<MatrixXcd> svd(
                X, Eigen::ComputeThinU | Eigen::ComputeThinV);
            result.U = svd.matrixU();
            result.S = svd.singularValues();
            result.V = svd.matrixV();
        } else {
            Eigen::BDCSVD<MatrixXcd> svd(
                X, Eigen::ComputeThinU | Eigen::ComputeThinV);
            result.U = svd.matrixU();
            result.S = svd.singularValues();
            result.V = svd.matrixV();
        }
        return result;
    }
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_ml_methods::svd */

#endif /* CTREX_ML_METHODS_SVD_SVD_HPP */
