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
 * constant atom (e.g. the broadside steering vector), leaving zero or rounding
 * residue, which normalizeX() refuses. Centering is therefore an explicit opt-in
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


/** @brief Bound of the constant-column test under centering: sqrt(machine
 *  epsilon) = 2^-26. A centered norm at most this fraction of the raw norm
 *  keeps less than half of the significant digits; the rest is rounding
 *  residue of the mean. */
inline constexpr double constantColumnRatio = 0x1p-26;

/**
 * @brief Checks a design matrix before anything is written to it.
 *
 * @details Refuses, with std::invalid_argument, the lowest failing column
 * (0-based): a non-finite entry (real or imaginary part, first row named); a
 * zero column; a squared norm that underflows to 0 or overflows; with center,
 * a constant column (centered norm <= constantColumnRatio * raw norm). The
 * test is relative, so it does not depend on the units of the data. Reads X only.
 *
 * @param X Complex design matrix (n x p).
 * @param center Whether the working column is centered.
 * @param mode Column scaling convention.
 * @param owner Name that starts the error texts.
 *
 * @return The number of columns whose norm lies outside [0.25, 4] under
 * ScalingMode::NONE (0 in the other modes).
 */
Eigen::Index validateX(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
    bool center,
    ScalingMode mode = ScalingMode::L2,
    const char* owner = "validateX");

/**
 * @brief Scales (and optionally centers) the columns of X in place, storing
 * the parameters.
 *
 * @details Pass 1 is validateX() on the untouched matrix: on a throw X keeps
 * its bits. Pass 2, per column: optional centering -> divisor -> divide; with
 * centering off the stored means are zero, so denormalizeX() inverts both
 * variants. Under ScalingMode::NONE the divisor is 1, and one warning counts
 * the columns whose norm strays outside [0.25, 4] (unit-L2 contract).
 *
 * @param X Complex matrix to normalize (modified in place).
 * @param params Output: column means (zero when center == false) and scale
 * divisors (1.0 in ScalingMode::NONE).
 * @param center Subtract the complex column means (intercept absorption).
 * @param mode Column scaling convention (default L2).
 * @param owner Name that starts the error texts.
 */
void normalizeX(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    NormalizationParams& params,
    bool center,
    ScalingMode mode = ScalingMode::L2,
    const char* owner = "normalizeX");

/**
 * @brief Scales (and optionally centers) an arbitrary complex matrix in
 * place (e.g. a dummy block or an augmented design) without storing
 * parameters.
 *
 * @details No validation: a column with near-zero scale keeps divisor 1
 * (with a warning when verbose).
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
 * @details A non-finite entry (real or imaginary part) throws
 * std::invalid_argument naming its 0-based index, before y is written. With
 * center == false, y is left untouched and the stored mean is exactly zero,
 * so decenterY() inverts both variants uniformly. Centering y is the same
 * intercept statement as centering X: the selector applies both or neither.
 *
 * @param y Complex response (modified in place when center is true).
 * @param params Output: the complex mean of y (zero when center == false).
 * @param center Subtract the complex mean.
 * @param owner Name that starts the error text.
 */
void centerY(ctrex::ctrex_utils::types::VectorXcd& y, NormalizationParams& params,
             bool center, const char* owner = "centerY");

/**
 * @brief Reverses the centering: y = y_centered + y_mean.
 */
void decenterY(ctrex::ctrex_utils::types::VectorXcd& y,
               const NormalizationParams& params);

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer */

#endif /* CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP */
