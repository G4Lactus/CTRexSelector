// ===================================================================================
// utils_cereal_eigen.hpp
// ===================================================================================
#ifndef CUTILS_SERIALIZATION_UTILS_CEREAL_EIGEN_HPP
#define CUTILS_SERIALIZATION_UTILS_CEREAL_EIGEN_HPP
// ===================================================================================
/**
 * @file utils_cereal_eigen.hpp
 *
 * @brief Augment Eigen namespace for CEREAL serialization support for dense
 * matrices.
 *
 * @details Unlike the real-valued TRexSelector reference, the scalar guard
 * admits std::complex<T> of arithmetic T in addition to plain arithmetic
 * scalars, since the whole CTRexSelector stack works on Eigen::MatrixXcd.
 * An entry of a complex matrix is written as two reals, its real and its
 * imaginary part, so a machine of the other byte order reads the same entry.
 */
// ===================================================================================

// std includes
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

// Eigen includes
#include <Eigen/Dense>

// CEREAL includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/complex.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/vector.hpp>

// ===================================================================================
// Scalar admissibility trait (arithmetic or complex-of-arithmetic)
// ===================================================================================
namespace ctrex::cutils::serialization {

/** @brief True for plain arithmetic scalar types. */
template <typename T>
struct is_serializable_scalar : std::is_arithmetic<T> {};

/** @brief True for std::complex<T> with arithmetic T. */
template <typename T>
struct is_serializable_scalar<std::complex<T>> : std::is_arithmetic<T> {};

template <typename T>
inline constexpr bool is_serializable_scalar_v = is_serializable_scalar<T>::value;

} /* End of namespace ctrex::cutils::serialization */


// ===================================================================================
// Augment Eigen namespace for CEREAL serialization support
// ===================================================================================
namespace Eigen {

// ===================================================================================

// Dense Matrix/Vector support
// -----------------------------------------------------------------------------

/**
 * @brief Save an Eigen dense matrix to a CEREAL archive.
 *
 * @tparam Archive Serial CEREAL archive type.
 * @tparam Derived Eigen matrix derived type (captures RowMajor/ColMajor/Sizes).
 *
 * @param ar CEREAL archive.
 * @param m Eigen matrix to be saved.
 */
template <class Archive, class Derived>
void save(Archive &ar, const Eigen::PlainObjectBase<Derived>& m) {
    using Scalar = typename Derived::Scalar;
    static_assert(ctrex::cutils::serialization::is_serializable_scalar_v<Scalar>,
                 "Scalar must be an arithmetic or complex arithmetic type");
    std::size_t rows = m.rows();
    std::size_t cols = m.cols();
    ar(rows, cols);
    // The archive swaps the bytes of each value, so the parts of a complex entry go in as two values
    using Real = typename Eigen::NumTraits<Scalar>::Real;
    ar(cereal::binary_data(reinterpret_cast<const Real*>(m.data()), rows * cols * sizeof(Scalar)));
}


/**
 * @brief Load an Eigen dense matrix/vector from a CEREAL archive.
 *
 * @tparam Archive Serial CEREAL archive type.
 * @tparam Derived Eigen matrix derived type (captures RowMajor/ColMajor/Sizes).
 *
 * @param ar CEREAL archive.
 * @param m Eigen matrix to be loaded.
 */
template <class Archive, class Derived>
void load(Archive &ar, Eigen::PlainObjectBase<Derived>& m) {
    using Scalar = typename Derived::Scalar;
    static_assert(ctrex::cutils::serialization::is_serializable_scalar_v<Scalar>,
                 "Scalar must be an arithmetic or complex arithmetic type");
    std::size_t rows, cols;
    ar(rows, cols);
    // A damaged file can state a size that Eigen takes as a negative one, or that this type cannot have. The
    // read would then write outside of the memory of the matrix, so it is refused.
    constexpr std::size_t max_entries =
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()) / sizeof(Scalar);
    const auto fits = [](std::size_t size, int fixed) {
        return size <= max_entries && (fixed == Eigen::Dynamic || size == static_cast<std::size_t>(fixed));
    };
    if (!fits(rows, Derived::RowsAtCompileTime) || !fits(cols, Derived::ColsAtCompileTime) ||
        (rows > 0 && cols > max_entries / rows)) {
        throw std::runtime_error("the archive states a matrix of " + std::to_string(rows) + " x " +
                                 std::to_string(cols) + " entries.");
    }
    // CheckedInputArchive knows the bytes that are left and refuses the size before the memory is allocated
    const std::size_t bytes = rows * cols * sizeof(Scalar);
    if constexpr (requires { ar.require_bytes(bytes); }) { ar.require_bytes(bytes); }
    m.resize(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    using Real = typename Eigen::NumTraits<Scalar>::Real;
    ar(cereal::binary_data(reinterpret_cast<Real*>(m.data()), bytes));
}

// ===================================================================================

} /* End of namespace Eigen */

#endif /* CUTILS_SERIALIZATION_UTILS_CEREAL_EIGEN_HPP */
