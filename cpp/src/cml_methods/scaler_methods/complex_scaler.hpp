// ===================================================================================
// complex_scaler.hpp
// ===================================================================================
#ifndef CML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP
#define CML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP
// ===================================================================================
/**
 * @file complex_scaler.hpp
 *
 * @brief Complex response centering (y - mean(y)). ZScoreScaler and LpNormScaler scale a matrix.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/buffer_registry.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::scaler_methods
namespace ctrex::ml_methods::scaler_methods {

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
        if (ctrex::utils::buffer_registry::is_claimed(d.data(), bytes)) {
            throw std::logic_error(
                owner + " shares memory with a matrix that a live CT-Rex selector or CT-solver holds "
                "preprocessed in place, so a write into it would corrupt both. Transform a copy, or restore() "
                "that object first.");
        }
    }
}

} // namespace detail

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
inline ct::Scalar center_y_inplace(Eigen::MatrixBase<Derived>& y) {
    detail::refuse_held_memory(y, "center_y_inplace: y");
    const ct::Scalar mean = y.mean();
    y.array() -= mean;
    return mean;
}

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */

#endif /* CML_METHODS_SCALER_METHODS_COMPLEX_SCALER_HPP */
