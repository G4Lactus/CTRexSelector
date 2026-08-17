// ===================================================================================
// ctrex_data_normalizer.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP
#define CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP
// ===================================================================================
/**
 * @file ctrex_data_normalizer.hpp
 *
 * @brief In-place data normalization for the Complex T-Rex selector: scales
 * the columns of X (L2 norm, z-score, or none) with OPTIONAL centering,
 * invertibly.
 *
 * @details The selector operates on the caller's buffer through an
 * Eigen::Map, so every normalization stores its parameters (complex column
 * means, real scale divisors) and is exactly reversed by denormalizeX() when
 * the selector finishes or is destroyed.
 *
 * Centering is a MODEL statement, not data hygiene: subtracting the column
 * means (and the mean of y) implicitly fits an unpenalized complex intercept.
 * The complex sensing models this library targets (steering / Vandermonde /
 * Fourier dictionaries) have no intercept, and centering annihilates any
 * constant atom (e.g. the broadside steering vector), leaving an exactly-zero
 * column whose coherence is 0/0. Centering is therefore an explicit opt-in
 * (CTRexControlParameter::center), applied to X and y together or not at all.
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
 * @brief Column scaling convention (applied after the optional centering).
 */
enum class ScalingMode {
    /** @brief Divide each column by its L2 norm (||x_j||_2 = 1). Default. */
    L2,
    /** @brief Divide each column by its sample standard deviation
     *  sqrt(sum |x|^2 / (n-1)), i.e. z-scoring to unit variance. A unit-SD
     *  column equals sqrt(n-1) times the corresponding unit-L2 column. */
    ZSCORE,
    /** @brief Leave the design columns untouched (user-managed scaling).
     *  CONTRACT: the design should be unit-L2-commensurate — the selector's
     *  dummy blocks follow the unit-L2 standard under NONE, so a unit-L2
     *  design behaves identically to ScalingMode::L2. normalizeX warns once
     *  when column norms stray far from 1 (z-scored data should use
     *  ScalingMode::ZSCORE instead). */
    NONE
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
 * @brief Scales (and optionally centers) the columns of X in place, storing
 * the parameters.
 *
 * @details Per column: optional complex-mean centering -> scale divisor ->
 * divide. Columns with near-zero scale get divisor 1.0 (no scaling); without
 * centering this can only happen for an all-zero column, with centering it
 * silently kills any constant column — hence centering is opt-in. Parallel
 * across columns via OpenMP for large p. When centering is off, the stored
 * means are exactly zero, so denormalizeX() inverts both variants uniformly.
 * Under ScalingMode::NONE the columns stay untouched, but the unit-L2
 * contract check warns once when column norms stray far from 1 and the
 * dead-predictor warning stays active (keyed on the raw column norm).
 *
 * @param X Complex matrix to normalize (modified in place).
 * @param params Output: column means (zero when center == false) and scale
 * divisors (1.0 in ScalingMode::NONE).
 * @param center Subtract the complex column means (intercept absorption).
 * @param eps Tolerance for zero-scale detection. Near-zero-scale columns
 * always warn (dead predictors are a modeling accident, not a verbosity
 * question).
 * @param mode Column scaling convention (default L2).
 */
void normalizeX(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    NormalizationParams& params,
    bool center,
    double eps = std::numeric_limits<double>::epsilon(),
    ScalingMode mode = ScalingMode::L2);

/**
 * @brief Scales (and optionally centers) an arbitrary complex matrix in
 * place (e.g. a dummy block or an augmented design) without storing
 * parameters.
 *
 * @param M Complex matrix to normalize (modified in place).
 * @param center Subtract the complex column means.
 * @param eps Tolerance for zero-scale detection.
 * @param verbose Warn about near-zero-scale columns.
 * @param mode Column scaling convention (default L2).
 */
void normalizeMatrix(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> M,
    bool center,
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
 * @brief Optionally centers y in place; stores the complex mean in params.
 *
 * @details With center == false, y is left untouched and the stored mean is
 * exactly zero, so decenterY() inverts both variants uniformly. Centering y
 * is the same intercept statement as centering X — the selector applies both
 * together or neither.
 */
void centerY(ctrex::ctrex_utils::types::VectorXcd& y, NormalizationParams& params,
             bool center);

/**
 * @brief Reverses the centering: y = y_centered + y_mean.
 */
void decenterY(ctrex::ctrex_utils::types::VectorXcd& y,
               const NormalizationParams& params);

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer */

#endif /* CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP */
