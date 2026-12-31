// =============================================================================
// solver_preprocessing.hpp
// =============================================================================
#ifndef CTSOLVERS_AD_SOLVER_UTILS_SOLVER_PREPROCESSING_HPP
#define CTSOLVERS_AD_SOLVER_UTILS_SOLVER_PREPROCESSING_HPP
// =============================================================================
/**
 * @file solver_preprocessing.hpp
 *
 * @brief Stateless, reusable preprocessing utilities for the complex solvers,
 * including complex centering and magnitude-based normalization, for unified
 * data standardization across all solvers.
 *
 * @details Complex conventions: column means are complex; the column divisor
 * is real — either the L2 norm sqrt(sum |x|^2) (CTSolverScalingMode::L2) or the
 * magnitude-based sample standard deviation sqrt(sum |x|^2 / (n - 1))
 * (CTSolverScalingMode::ZSCORE, matching the ctlars R reference's scale_x).
 *
 * This layer is the solvers' OWN on-demand standardization: intercept
 * centers, normalize scales. The CT-Rex selector methods never route
 * through it: their ExperimentRunner constructs every solver as a reader
 * (normalize = false, intercept = false) and hands over
 * selector-standardized data (see ctrex_data_normalizer for the selector's
 * scaling policy, including ScalingMode::NONE).
 */
 // ============================================================================

// std includes
#include <cstddef>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/types/ctrex_types.hpp>

// =============================================================================

// Embedded into ctrex::ctsolvers::ad::solver_utils::preprocessing namespace
namespace ctrex::ctsolvers::ad::solver_utils::preprocessing {

// =============================================================================

/**
 * @brief Column-scaling convention applied during normalization.
 *
 * @details
 *  - `L2`     : each column is divided by its L2-norm  ->  unit-L2.
 *  - `ZSCORE` : each column is divided by its L2-norm / sqrt(n - 1), which
 *               is the magnitude-based sample standard deviation when the
 *               column is centered (ctlars R reference convention).
 *
 *  Because the divisor stored in `X_scales` is the value actually used, the
 *  restore and beta de-normalization paths are identical for both modes.
 */
enum class CTSolverScalingMode {
    L2,      /* Divide the columns by their L2-norm (unit-L2). */
    ZSCORE   /* Divide the columns by their L2-norm / sqrt(n - 1), the sample SD of a centered column. */
};

// =============================================================================

/** @brief Returns the squared norm that @p mode gives every column with variation in @p n rows, centered or not:
 *  1 under L2 and n - 1 under ZSCORE (1 for a single row, which ZSCORE scales as L2 does). */
[[nodiscard]] double scaled_squared_norm(CTSolverScalingMode mode, Eigen::Index n) noexcept;


/**
 * @brief Centers and/or normalizes a complex data matrix in-place and reports its columns without variation.
 *
 * @details A column has no variation when its norm lies below eps * sqrt(n) or, after centering, below
 * eps * n * |mean| or below 2^-53 * n^1.5 * |mean|, the rounding error of its mean: a zero column, and with
 * @p center a constant one. The test runs when @p center or @p normalize is set. A call with both off tests
 * nothing.
 *
 * @param X Complex matrix to transform (in-place).
 * @param center If true, subtracts complex column means.
 * @param normalize If true, scales columns (see @p mode).
 * @param eps Tolerance of the test for variation.
 *
 * @param[out] X_means Populated with complex column means.
 * @param[out] X_scales Populated with the real divisor actually applied per
 *             column (L2-norm for CTSolverScalingMode::L2, sample SD for ZSCORE).
 * @param[out] dropped_indices Receives the indices of the columns without variation, sorted. Empty when it is
 *             handed over.
 * @param mode Column-scaling convention (default: CTSolverScalingMode::L2).
 * @param n_threads Team size of the column passes, decided by the caller (default 1, serial).
 */
void preprocess_mat_statistics(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
    bool center,
    bool normalize,
    double eps,
    ctrex::cutils::types::VectorXcd& X_means,
    ctrex::cutils::types::VectorXd& X_scales,
    std::vector<std::size_t>& dropped_indices,
    CTSolverScalingMode mode = CTSolverScalingMode::L2,
    int n_threads = 1
);


/**
 * @brief Reverses the centering and normalization of a complex matrix in-place.
 *
 * @param X Complex matrix to restore (in-place).
 * @param centered If true, adds back complex column means.
 * @param X_means Vector of complex column means to add back.
 * @param normalized If true, multiplies back real column norms.
 * @param X_scales Vector of real column norms to multiply back.
 * @param n_threads Team size of the column passes (default 1, serial).
 */
void restore_mat_statistics(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
    bool centered,
    const ctrex::cutils::types::VectorXcd& X_means,
    bool normalized,
    const ctrex::cutils::types::VectorXd& X_scales,
    int n_threads = 1
);


/** @brief Centers a complex response vector in place and returns whether it has variation. A response whose
 *  norm after centering lies below eps * n * |mean| or below 2^-53 * n^1.5 * |mean|, the rounding error of its
 *  mean, has none and is set to zero: what is left of a constant response is rounding.
 *  @param y_mean Receives the mean that was subtracted. @param eps Tolerance of the test for variation. */
[[nodiscard]] bool center_response(Eigen::Ref<ctrex::cutils::types::VectorXcd> y,
                                   ctrex::cutils::types::Scalar& y_mean, double eps);


// ============================================================================

} // namespace ctrex::ctsolvers::ad::solver_utils::preprocessing

#endif /* CTSOLVERS_AD_SOLVER_UTILS_SOLVER_PREPROCESSING_HPP */
