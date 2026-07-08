// ===================================================================================
// complex_scaler.hpp
// ===================================================================================
#ifndef CTREX_ML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP
#define CTREX_ML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP
// ===================================================================================
/**
 * @file complex_scaler.hpp
 *
 * @brief Complex matrix centering and scaling (port of CTrex scale_x.R).
 *
 * @details Performs:
 * 1. Column-wise complex mean centering.
 * 2. Scaling by magnitude-based standard deviations
 *    `col_std = sqrt(sum(|x_c|^2) / (n - 1))` (denominator n for n < 2).
 * 3. Protection against near-constant columns: if `col_std / sqrt(n) < eps`
 *    the column is set to the constant `eps * sqrt(n)` (replicating the R
 *    reference behavior exactly).
 *
 * After scaling, well-conditioned columns have zero mean and squared norm
 * approximately n - 1 (i.e. unit magnitude-based standard deviation).
 *
 * Also provides complex response centering (y - mean(y)).
 */
// ===================================================================================

// std includes
#include <cmath>
#include <stdexcept>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_ml_methods::scaler_methods
namespace ctrex::ctrex_ml_methods::scaler_methods {

// ===================================================================================

/**
 * @brief Center and scale a complex matrix in place (scale_x semantics).
 *
 * @tparam Derived Dense complex Eigen matrix expression (mutable).
 *
 * @param x Complex matrix (n x p), modified in place.
 * @param eps Numerical stability threshold (default: machine epsilon).
 *
 * @return Vector of the magnitude-based column standard deviations that were
 * applied (entries of near-constant columns hold the unscaled std).
 */
template <typename Derived>
inline ctrex::ctrex_utils::types::VectorXd scaleXInPlace(
    Eigen::MatrixBase<Derived>& x,
    double eps = ctrex::ctrex_utils::types::kEps
) {
    using ctrex::ctrex_utils::types::Scalar;
    using ctrex::ctrex_utils::types::VectorXd;

    const Eigen::Index n = x.rows();
    const Eigen::Index p = x.cols();
    if (n < 1) {
        throw std::invalid_argument("scaleXInPlace requires at least one row.");
    }

    const double denum = (n < 2) ? static_cast<double>(n)
                                 : static_cast<double>(n - 1);
    const double sqrt_n = std::sqrt(static_cast<double>(n));

    VectorXd col_stds(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        // 1. Center by the complex column mean
        const Scalar mean = x.col(j).mean();
        x.col(j).array() -= mean;

        // 2. Magnitude-based standard deviation
        const double col_std = std::sqrt(x.col(j).squaredNorm() / denum);
        col_stds(j) = col_std;

        // 3. Normalize with near-constant protection (R: x[, col] <- tol * sqrt_n)
        if (col_std / sqrt_n < eps) {
            x.col(j).setConstant(Scalar(eps * sqrt_n, 0.0));
        } else {
            x.col(j) /= col_std;
        }
    }
    return col_stds;
}


/**
 * @brief Center a complex response vector in place (y - mean(y)).
 *
 * @tparam Derived Dense complex Eigen vector expression (mutable).
 *
 * @param y Complex response vector, modified in place.
 *
 * @return The complex mean that was subtracted.
 */
template <typename Derived>
inline ctrex::ctrex_utils::types::Scalar centerYInPlace(Eigen::MatrixBase<Derived>& y) {
    const ctrex::ctrex_utils::types::Scalar mean = y.mean();
    y.array() -= mean;
    return mean;
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_ml_methods::scaler_methods */

#endif /* CTREX_ML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP */
