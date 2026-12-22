// ===================================================================================
// ridge.hpp
// ===================================================================================
#ifndef CTREX_ML_METHODS_RIDGE_REGRESSION_RIDGE_HPP
#define CTREX_ML_METHODS_RIDGE_REGRESSION_RIDGE_HPP
// ===================================================================================
/**
 * @file ridge.hpp
 *
 * @brief Complex-valued (Hermitian) ridge regression solver.
 *
 * @details Solves beta = (X^H X + lambda I)^-1 X^H y (port of CTrex
 * complex_ridge.R). Dispatches on the problem shape like the real-valued
 * reference RidgeSolver:
 *
 * - Primal (n >= p): factorize the (p x p) Hermitian system X^H X + lambda I.
 * - Dual (n < p): use the kernel identity
 *   beta = X^H (X X^H + lambda I)^-1 y with the smaller (n x n) system.
 *
 * Both paths use LDLT (robust Hermitian factorization); the results agree up
 * to numerical precision.
 */
// ===================================================================================

// std includes
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_ml_methods::ridge_regression
namespace ctrex::ctrex_ml_methods::ridge_regression {

// ===================================================================================

/**
 * @brief Static solver for complex ridge regression.
 */
class RidgeSolver {
public:
    /**
     * @brief Solve the complex ridge problem (X^H X + lambda I) beta = X^H y.
     *
     * @param X Complex predictor matrix (n x p).
     * @param y Complex response vector (n).
     * @param lambda Non-negative L2 regularization strength.
     *
     * @return Complex coefficient vector beta (p).
     *
     * @throws std::invalid_argument on dimension mismatch, or a negative or NaN lambda.
     */
    static ctrex::ctrex_utils::types::VectorXcd solve(
        const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
        const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXcd>& y,
        double lambda
    ) {
        using ctrex::ctrex_utils::types::MatrixXcd;
        using ctrex::ctrex_utils::types::Scalar;
        using ctrex::ctrex_utils::types::VectorXcd;

        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();
        if (y.size() != n) {
            throw std::invalid_argument("Ridge: X rows and y length must match.");
        }
        if (ctrex::ctrex_utils::fp_classify::isnan(lambda) || lambda < 0.0) {
            throw std::invalid_argument("RidgeSolver::solve: lambda must be >= 0. Got: " + std::to_string(lambda));
        }

        if (n >= p) {
            // Primal path: (p x p) Hermitian system
            MatrixXcd A = X.adjoint() * X;
            A.diagonal().array() += Scalar(lambda, 0.0);
            return A.ldlt().solve(X.adjoint() * y);
        }

        // Dual path: (n x n) Hermitian kernel system
        MatrixXcd K = X * X.adjoint();
        K.diagonal().array() += Scalar(lambda, 0.0);
        const VectorXcd alpha = K.ldlt().solve(y);
        return X.adjoint() * alpha;
    }
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_ml_methods::ridge_regression */

#endif /* CTREX_ML_METHODS_RIDGE_REGRESSION_RIDGE_HPP */
