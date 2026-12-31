// ===================================================================================
// complex_scaler.hpp
// ===================================================================================
#ifndef CML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP
#define CML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP
// ===================================================================================
/**
 * @file complex_scaler.hpp
 *
 * @brief Complex matrix centering and scaling.
 *
 * @details Performs:
 * 1. Column-wise complex mean centering.
 * 2. Scaling by magnitude-based standard deviations
 *    `col_std = sqrt(sum(|x_c|^2) / (n - 1))` (denominator n for n < 2).
 * 3. Protection of constant columns: a column whose centered norm is at most
 *    `sqrt(eps)` times its raw norm is set to the constant `eps * sqrt(n)`.
 *    What centering leaves of it is the rounding of its mean. With the default
 *    eps this is the test of the selectors under center = true.
 *
 * After scaling, well-conditioned columns have zero mean and squared norm
 * approximately n - 1 (i.e. unit magnitude-based standard deviation).
 *
 * Also provides complex response centering (y - mean(y)).
 */
// ===================================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/buffer_registry.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cml_methods::scaler_methods
namespace ctrex::cml_methods::scaler_methods {

// ===================================================================================

namespace detail {

/** @brief Refuses a write into memory that a live CT-Rex selector or CT-solver holds preprocessed in place
 *  (cutils/buffer_registry.hpp): throws std::logic_error that starts with @p owner if any byte between the
 *  first and the last entry of @p x is held. An expression without direct access to its memory cannot be
 *  asked and passes. */
template <typename Derived>
void refuse_held_memory(const Eigen::MatrixBase<Derived>& x, const std::string& owner) {
    if constexpr (requires(const Derived& d) { d.data(); d.innerStride(); d.outerStride(); }) {
        const Derived& d = x.derived();
        if (d.size() == 0) { return; }
        const Eigen::Index last = (d.outerSize() - 1) * d.outerStride() + (d.innerSize() - 1) * d.innerStride();
        const std::size_t bytes = (static_cast<std::size_t>(last) + 1) * sizeof(typename Derived::Scalar);
        if (ctrex::cutils::buffer_registry::is_claimed(d.data(), bytes)) {
            throw std::logic_error(
                owner + " shares memory with a matrix that a live CT-Rex selector or CT-solver holds "
                "preprocessed in place, so a write into it would corrupt both. Transform a copy, or restore() "
                "that object first.");
        }
    }
}

} // namespace detail

/**
 * @brief Center and scale a complex matrix in place.
 *
 * @tparam Derived Dense complex Eigen matrix expression (mutable).
 *
 * @param x Complex matrix (n x p), modified in place.
 * @param eps Threshold of the constant-column test, which is relative and so does not depend on the units
 * of a column (default: machine epsilon).
 *
 * @return Vector of the magnitude-based column standard deviations that were
 * applied (entries of constant columns hold the std that centering left).
 *
 * @throws std::logic_error if a live selector or solver holds memory of x (nothing is written).
 */
template <typename Derived>
inline ctrex::cutils::types::VectorXd scale_X_in_place(
    Eigen::MatrixBase<Derived>& x,
    double eps = ctrex::cutils::types::epsilon
) {
    using ctrex::cutils::types::Scalar;
    using ctrex::cutils::types::VectorXd;

    const Eigen::Index n = x.rows();
    const Eigen::Index p = x.cols();
    if (n < 1) {
        throw std::invalid_argument("scale_X_in_place: X must have at least one row. Got: 0 rows.");
    }
    detail::refuse_held_memory(x, "scale_X_in_place: X");

    const double denum = (n < 2) ? static_cast<double>(n)
                                 : static_cast<double>(n - 1);
    const double sqrt_n = std::sqrt(static_cast<double>(n));
    const double constant_column_ratio = std::sqrt(eps);

    VectorXd col_stds(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const double raw_norm = std::sqrt(x.col(j).squaredNorm());

        // 1. Center by the complex column mean
        const Scalar mean = x.col(j).mean();
        x.col(j).array() -= mean;

        // 2. Magnitude-based standard deviation
        const double centered_squared = x.col(j).squaredNorm();
        const double col_std = std::sqrt(centered_squared / denum);
        col_stds(j) = col_std;

        // 3. Normalize, and protect a constant column. A raw norm that overflows measures nothing.
        if (ctrex::cutils::fp_classify::isfinite(raw_norm) &&
            std::sqrt(centered_squared) <= constant_column_ratio * raw_norm) {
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
 *
 * @throws std::logic_error if a live selector or solver holds memory of y (nothing is written).
 */
template <typename Derived>
inline ctrex::cutils::types::Scalar center_y_in_place(Eigen::MatrixBase<Derived>& y) {
    detail::refuse_held_memory(y, "center_y_in_place: y");
    const ctrex::cutils::types::Scalar mean = y.mean();
    y.array() -= mean;
    return mean;
}

// ===================================================================================

} /* End of namespace ctrex::cml_methods::scaler_methods */

#endif /* CML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP */
