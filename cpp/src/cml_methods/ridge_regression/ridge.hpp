// ===================================================================================
// ridge.hpp
// ===================================================================================
#ifndef CML_METHODS_RIDGE_REGRESSION_RIDGE_HPP
#define CML_METHODS_RIDGE_REGRESSION_RIDGE_HPP
// ===================================================================================
/**
 * @file ridge.hpp
 *
 * @brief Complex-valued (Hermitian) ridge regression solver.
 *
 * @details Solves beta = (X^H X + lambda I)^-1 X^H y (port of CTrex
 * complex_ridge.R). Dispatches on the problem shape like the real-valued
 * reference Ridge:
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
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cml_methods::ridge_regression
namespace ctrex::cml_methods::ridge_regression {

// ===================================================================================

/**
 * @brief Static solver for complex ridge regression.
 */
class Ridge {
public:
    /**
     * @brief Solve the complex ridge problem (X^H X + lambda I) beta = X^H y.
     *
     * @param X Complex predictor matrix (n x p).
     * @param y Complex response vector (n).
     * @param lambda Non-negative L2 regularization strength.
     * @param n_threads Thread budget of the Eigen products of the solve, at least 1 (default: the library's).
     *
     * @return Complex coefficient vector beta (p).
     *
     * @throws std::invalid_argument on dimension mismatch, a negative or NaN lambda, or n_threads below 1.
     */
    static ctrex::cutils::types::VectorXcd solve(
        const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
        const Eigen::Ref<const ctrex::cutils::types::VectorXcd>& y,
        double lambda,
        int n_threads = ctrex::cutils::openmp::get_num_threads()
    ) {
        using ctrex::cutils::types::MatrixXcd;
        using ctrex::cutils::types::Scalar;
        using ctrex::cutils::types::VectorXcd;

        if (n_threads < 1) {
            throw std::invalid_argument(
                "Ridge: solve(): n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        // Eigen's products run on the budget for the scope of the solve
        const ctrex::cutils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads);

        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();
        if (y.size() != n) {
            throw std::invalid_argument(
                "Ridge: solve(): y must have one entry per row of X. Got: " + std::to_string(y.size()) +
                " entries and " + std::to_string(n) + " rows.");
        }
        if (ctrex::cutils::fp_classify::isnan(lambda) || lambda < 0.0) {
            throw std::invalid_argument(
                "Ridge: solve(): lambda must be >= 0. Got: " + ctrex::cutils::text::number(lambda));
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

} /* End of namespace ctrex::cml_methods::ridge_regression */

#endif /* CML_METHODS_RIDGE_REGRESSION_RIDGE_HPP */
