// ===================================================================================
// ctrex_data_normalizer.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP
#define CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP
// ===================================================================================
/**
 * @file ctrex_data_normalizer.hpp
 *
 * @brief In-place data normalization for the Complex T-Rex selector: centers
 * the columns of X and scales them (L2 norm or z-score), invertibly.
 *
 * @details Complex port of the real-valued TRexSelector ctrex_data_normalizer.
 * The selector operates on the caller's buffer through an Eigen::Map, so
 * every normalization stores its parameters (complex column means, real scale
 * divisors) and is exactly reversed by denormalizeX() when the selector
 * finishes or is destroyed.
 */
// ===================================================================================

// std includes
#include <limits>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer {

// ===================================================================================

/**
 * @brief Column scaling convention applied after centering.
 */
enum class ScalingMode {
    /** @brief Divide each centered column by its L2 norm (||x_j||_2 = 1).
     *  Default, matching the real-valued TRexSelector. */
    L2,
    /** @brief Divide each centered column by its sample standard deviation
     *  sqrt(sum |x_c|^2 / (n-1)), i.e. z-scoring to unit variance. Matches
     *  the CTrex R reference (scale_x); a unit-SD column equals sqrt(n-1)
     *  times the corresponding unit-L2 column. */
    ZSCORE
};


/**
 * @brief Normalization parameters of X and y (needed to invert the scaling).
 */
struct NormalizationParams {
    /** @brief Complex means of each column in X. */
    ctrex::ctrex_utils::types::VectorXcd X_means;

    /** @brief Per-column real scale divisor actually applied (the L2 norm in
     *  ScalingMode::L2, the sample SD in ScalingMode::ZSCORE). Used as-is by
     *  denormalizeX to invert the scaling regardless of mode. */
    ctrex::ctrex_utils::types::VectorXd X_scales;

    /** @brief Complex mean of y. */
    ctrex::ctrex_utils::types::Scalar y_mean{};
};


/**
 * @brief Centers and scales the columns of X in place, storing the parameters.
 *
 * @details Per column: complex mean -> center -> scale divisor -> divide.
 * Columns with near-zero scale get divisor 1.0 (no scaling). Parallel across
 * columns via OpenMP for large p.
 *
 * @param X Complex matrix to normalize (modified in place).
 * @param params Output: column means and scale divisors.
 * @param eps Tolerance for zero-scale detection.
 * @param verbose Warn about near-zero-scale columns.
 * @param mode Column scaling convention (default L2).
 */
void centerAndNormalizeX(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    NormalizationParams& params,
    double eps = std::numeric_limits<double>::epsilon(),
    bool verbose = false,
    ScalingMode mode = ScalingMode::L2);

/**
 * @brief Centers and scales an arbitrary complex matrix in place (e.g. a
 * dummy block or an augmented design) without storing parameters.
 *
 * @param M Complex matrix to normalize (modified in place).
 * @param eps Tolerance for zero-scale detection.
 * @param verbose Warn about near-zero-scale columns.
 * @param mode Column scaling convention (default L2).
 */
void centerAndNormalizeMatrix(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> M,
    double eps = std::numeric_limits<double>::epsilon(),
    bool verbose = false,
    ScalingMode mode = ScalingMode::L2);

/**
 * @brief Reverses the column normalization: X = X_normalized * scale + mean.
 *
 * @param X Complex matrix to denormalize (modified in place).
 * @param params Parameters from a prior centerAndNormalizeX call.
 */
void denormalizeX(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
                  const NormalizationParams& params);

/**
 * @brief Centers y in place; stores the complex mean in params.
 */
void centerY(ctrex::ctrex_utils::types::VectorXcd& y, NormalizationParams& params);

/**
 * @brief Reverses the centering: y = y_centered + y_mean.
 */
void decenterY(ctrex::ctrex_utils::types::VectorXcd& y,
               const NormalizationParams& params);

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer */

#endif /* CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP */
