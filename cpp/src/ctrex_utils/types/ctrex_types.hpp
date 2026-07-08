// ===================================================================================
// ctrex_types.hpp
// ===================================================================================
#ifndef CTREX_UTILS_TYPES_CTREX_TYPES_HPP
#define CTREX_UTILS_TYPES_CTREX_TYPES_HPP
// ===================================================================================
/**
 * @file ctrex_types.hpp
 *
 * @brief Central scalar and linear-algebra type aliases for the complex-valued
 * T-Rex framework.
 *
 * @details The whole CTRexSelector stack is hardcoded to complex double
 * precision (mirroring the real-valued TRexSelector reference project, which
 * is hardcoded to double). All modules should use these aliases instead of
 * spelling out Eigen types so the conventions stay in one place:
 *
 * - Scalar:  std::complex<double> — the complex scalar type.
 * - Real:    double — the associated real (magnitude) type.
 * - Matrices/vectors: column-major dynamic Eigen types over Scalar / Real.
 *
 * Complex conventions used throughout the framework:
 * - Inner product: Euclidean inner product over C^n, `<p, q> = p^H q`
 *   (left-conjugate linear), following Graff et al. (LARS4DMD, Algorithm 2).
 * - "Correlation" magnitudes, residual norms, and R^2 values are Real.
 * - Complex signum: `sgn_C(z) = z / |z|` generalizes the real sign function.
 */
// ===================================================================================

// std includes
#include <complex>
#include <limits>

// Eigen includes
#include <Eigen/Dense>

// ===================================================================================

namespace ctrex::ctrex_utils::types {

// ===================================================================================

/** @brief Complex scalar type used across the entire CTRexSelector stack. */
using Scalar = std::complex<double>;

/** @brief Real scalar type associated with Scalar (magnitudes, norms, R^2). */
using Real = double;

/** @brief Dense dynamic complex matrix (column-major). */
using MatrixXcd = Eigen::MatrixXcd;

/** @brief Dense dynamic complex vector. */
using VectorXcd = Eigen::VectorXcd;

/** @brief Dense dynamic real matrix (voting/FDP grids, occurrence matrices). */
using MatrixXd = Eigen::MatrixXd;

/** @brief Dense dynamic real vector. */
using VectorXd = Eigen::VectorXd;

/** @brief Dense dynamic integer vector (selection indicators, indices). */
using VectorXi = Eigen::VectorXi;

/** @brief Non-owning map over a complex matrix (large X is never copied). */
using MapMatrixXcd = Eigen::Map<MatrixXcd>;

/** @brief Non-owning map over a complex vector. */
using MapVectorXcd = Eigen::Map<VectorXcd>;

/** @brief Machine epsilon of the Real type (default numerical tolerance). */
inline constexpr Real kEps = std::numeric_limits<Real>::epsilon();

/**
 * @brief Complex signum: `sgn_C(z) = z / |z|`, and 0 for z == 0.
 *
 * @details Complex generalization of the real sign function (Graff et al.,
 * LARS4DMD, Eq. (15)). Returns a unit-modulus phase factor used to align
 * active covariates with their correlation phases.
 *
 * @param z Complex value.
 *
 * @return `z / |z|` on the unit circle, or 0 if `|z| == 0`.
 */
inline Scalar complexSignum(const Scalar& z) {
    const Real mod = std::abs(z);
    if (mod == Real(0)) { return Scalar(0, 0); }
    return z / mod;
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_utils::types */


#endif /* CTREX_UTILS_TYPES_CTREX_TYPES_HPP */
