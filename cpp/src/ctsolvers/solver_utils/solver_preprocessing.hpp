// =============================================================================
// solver_preprocessing.hpp
// =============================================================================
#ifndef CTSOLVERS_SOLVER_UTILS_SOLVER_PREPROCESSING_HPP
#define CTSOLVERS_SOLVER_UTILS_SOLVER_PREPROCESSING_HPP
// =============================================================================
/**
 * @file solver_preprocessing.hpp
 *
 * @brief Stateless, reusable preprocessing utilities for the complex solvers,
 * including complex centering and magnitude-based normalization, for unified
 * data standardization across all solvers.
 *
 * @details Complex conventions: column means are complex; the column divisor
 * is real — either the L2 norm sqrt(sum |x|^2) (ScalingMode::L2) or the
 * magnitude-based sample standard deviation sqrt(sum |x|^2 / (n - 1))
 * (ScalingMode::ZSCORE, matching the ctlars R reference's scale_x).
 *
 * This layer is the solvers' OWN on-demand standardize option (the coupled
 * normalize flag centers AND scales, R ctlars semantics). The CT-Rex
 * selector methods never route through it: their ExperimentRunner
 * constructs every solver with normalize = false and hands over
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
#include <ctrex_utils/types/ctrex_types.hpp>

// =============================================================================

// Embedded into ctrex::ctsolvers::solver_utils::preprocessing namespace
namespace ctrex::ctsolvers::solver_utils::preprocessing {

// =============================================================================

/**
 * @brief Column-scaling convention applied during normalization.
 *
 * @details
 *  - `L2`     : each (centered) column is divided by its L2-norm  ->  unit-L2.
 *  - `ZSCORE` : each (centered) column is divided by its magnitude-based
 *               sample standard deviation (= L2-norm / sqrt(n - 1)) -> unit
 *               complex variance (ctlars R reference convention).
 *
 *  Because the divisor stored in `normsx` is the value actually used, the
 *  restore and beta de-normalization paths are identical for both modes.
 */
enum class ScalingMode {
    L2,      /* Divide centered columns by their L2-norm (unit-L2). */
    ZSCORE   /* Divide centered columns by their magnitude-based sample SD. */
};

// =============================================================================

/**
 * @brief Centers and/or normalizes a complex data matrix in-place.
 *
 * @param X Complex matrix to transform (in-place).
 * @param center If true, subtracts complex column means.
 * @param normalize If true, scales columns (see @p mode).
 * @param eps Tolerance threshold for dropping zero-variance columns.
 *
 * @param[out] meansx Populated with complex column means.
 * @param[out] normsx Populated with the real divisor actually applied per
 *             column (L2-norm for ScalingMode::L2, sample SD for ZSCORE).
 * @param[in,out] dropped_indices Appended with indices of zero-variance columns.
 * @param mode Column-scaling convention (default: ScalingMode::ZSCORE).
 */
void preprocessMatStatistics(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    bool center,
    bool normalize,
    double eps,
    ctrex::ctrex_utils::types::VectorXcd& meansx,
    ctrex::ctrex_utils::types::VectorXd& normsx,
    std::vector<std::size_t>& dropped_indices,
    ScalingMode mode = ScalingMode::ZSCORE
);


/**
 * @brief Reverses the centering and normalization of a complex matrix in-place.
 *
 * @param X Complex matrix to restore (in-place).
 * @param centered If true, adds back complex column means.
 * @param meansx Vector of complex column means to add back.
 * @param normalized If true, multiplies back real column norms.
 * @param normsx Vector of real column norms to multiply back.
 */
void restoreMatStatistics(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    bool centered,
    const ctrex::ctrex_utils::types::VectorXcd& meansx,
    bool normalized,
    const ctrex::ctrex_utils::types::VectorXd& normsx
);


/**
 * @brief Centers a complex response vector y.
 *
 * @param y Complex response vector to center (in-place).
 * @param mu_y Complex mean of the response vector that was subtracted.
 */
void centerResponse(Eigen::Ref<ctrex::ctrex_utils::types::VectorXcd> y,
                    ctrex::ctrex_utils::types::Scalar& mu_y);


/**
 * @brief Restores a centered complex response vector y.
 *
 * @param y Complex response vector to restore (in-place).
 * @param mu_y Complex mean of the response vector to add back.
 */
void restoreResponse(Eigen::Ref<ctrex::ctrex_utils::types::VectorXcd> y,
                     ctrex::ctrex_utils::types::Scalar mu_y);

// ============================================================================

} // namespace ctrex::ctsolvers::solver_utils::preprocessing

#endif /* CTSOLVERS_SOLVER_UTILS_SOLVER_PREPROCESSING_HPP */
