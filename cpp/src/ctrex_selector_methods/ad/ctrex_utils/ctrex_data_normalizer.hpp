// ===================================================================================
// ctrex_data_normalizer.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP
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
 * means, real scale divisors) and is exactly reversed by denormalize_X() when
 * the selector finishes or is destroyed.
 *
 * Centering is a MODEL statement, not data hygiene: subtracting the column
 * means (and the mean of y) implicitly fits an unpenalized complex intercept.
 * The complex sensing models this library targets (steering / Vandermonde /
 * Fourier dictionaries) have no intercept, and centering annihilates any
 * constant atom (e.g. the broadside steering vector), leaving zero or rounding
 * residue, which normalize_X() refuses. Centering is therefore an explicit opt-in
 * (CTRexControl::center), applied to X and y together or not at all. The dummy
 * blocks follow the columns of X: relative_column_means() reads their means, and
 * shrink_column_means() leaves the dummies the same share of theirs.
 * circularity_quotients() reads the pattern that a matched dummy takes over.
 */
// ===================================================================================

// std includes
#include <limits>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer {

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
     *  design behaves identically to ScalingMode::L2. normalize_X warns once
     *  when column norms stray far from 1 (z-scored data should use
     *  ScalingMode::ZSCORE instead). */
    NONE
};


/**
 * @brief Normalization parameters of X and y (needed to invert the scaling).
 */
struct NormalizationParams {
    /** @brief Complex means of each column in X. */
    ctrex::cutils::types::VectorXcd X_means;

    /** @brief Per-column real scale divisor actually applied (the L2 norm in
     *  ScalingMode::L2, the sample SD in ScalingMode::ZSCORE). Used as-is by
     *  denormalize_X to invert the scaling regardless of mode. */
    ctrex::cutils::types::VectorXd X_scales;

    /** @brief Complex mean of y. */
    ctrex::cutils::types::Scalar y_mean{};
};


/** @brief Bound of the constant-column test under centering: sqrt(machine
 *  epsilon) = 2^-26. A centered norm at most this fraction of the raw norm
 *  keeps less than half of the significant digits; the rest is rounding
 *  residue of the mean. */
inline constexpr double constant_column_ratio = 0x1p-26;

// Bounds of the warnings about the column means under center = false. They change no result. The level of a
// column is the modulus of its relative mean (relative_column_means()), 1 for a random column.

/** @brief Level of the typical column (the lower median) above which the columns count as carrying a mean. */
inline constexpr double typical_mean_level_warning = 2.0;

/** @brief Modulus of the average relative mean above which the columns can carry a common mean. For q
 *  independent random columns it is about 1 / sqrt(q), so few columns need more:
 *  common_mean_level_sigmas / sqrt(q). */
inline constexpr double common_mean_level_warning = 0.75;
inline constexpr double common_mean_level_sigmas = 3.0;

/** @brief Level of the average of the scaled columns above which a large average mean counts as a common
 *  mean. A factor of mean zero that the columns share leaves this level near 1. */
inline constexpr double average_column_level_warning = 3.0;

/** @brief Level up to which a column counts as centered beside others that are not. It covers centering in
 *  single precision and z-scored data stored with three decimals. */
inline constexpr double centered_mean_level = 3e-3;

/** @brief Fraction of the largest level sqrt(n) from which a column counts as constant. */
inline constexpr double constant_mean_level_ratio = 1.0 - 1e-6;

// Every column pass below takes a thread budget and stays serial while the matrix has fewer entries than
// the parallel work threshold. One thread computes a column, so no result depends on the budget.

/**
 * @brief Checks a design matrix before anything is written to it.
 *
 * @details Refuses, with std::invalid_argument, the lowest failing column
 * (0-based): a non-finite entry (real or imaginary part, first row named); a
 * zero column; a squared norm that underflows to 0 or overflows; with center,
 * a constant column (centered norm <= constant_column_ratio * raw norm). The
 * test is relative, so it does not depend on the units of the data. Reads X only.
 *
 * @param X Complex design matrix (n x p).
 * @param center Whether the working column is centered.
 * @param mode Column scaling convention.
 * @param n_threads Thread budget of the column pass (default: the budget of the library).
 * @param owner Name that starts the error texts.
 *
 * @return The number of columns whose norm lies outside [0.25, 4] under
 * ScalingMode::NONE (0 in the other modes).
 */
Eigen::Index validate_X(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
    bool center,
    ScalingMode mode = ScalingMode::L2,
    int n_threads = ctrex::cutils::openmp::get_num_threads(),
    const char* owner = "validate_X");

/**
 * @brief Returns the relative mean of each column, n mean_j / ||x_j||: its mean measured against that of a
 * random column of the same norm.
 *
 * @details The modulus is 1 in root mean square for a column of independent entries with mean zero, 0 up to
 * rounding for a centered column, sqrt(n) for a constant one and 0 for a zero column. Reads X only.
 *
 * @param X Complex matrix (n x p) with finite entries.
 * @param n_threads Thread budget of the column pass (default: the budget of the library).
 */
ctrex::cutils::types::VectorXcd relative_column_means(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
    int n_threads = ctrex::cutils::openmp::get_num_threads());

/** @brief Returns the circularity quotient of each column of X, sum c^2 / sum |c|^2 with c the column minus its
 *  mean: 1 for a real column, -1 for a purely imaginary one, near 0 for a proper one, of modulus at most 1.
 *  0 for a zero column and for a constant one, by the test of validate_X() under centering.
 *  @param X Complex matrix (n x p) with finite entries, read only.
 *  @param n_threads Thread budget of the column pass (default: the budget of the library). */
[[nodiscard]] ctrex::cutils::types::VectorXcd circularity_quotients(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
    int n_threads = ctrex::cutils::openmp::get_num_threads());

/**
 * @brief Leaves each column the given share of its mean: subtracts (1 - share) * mean_j in place.
 *
 * @param M Complex matrix (modified in place).
 * @param share Share of the mean that a column keeps, in [0, 1]: 0 centers the columns, 1 changes nothing.
 * @param n_threads Thread budget of the column pass (default: the budget of the library).
 */
void shrink_column_means(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> M,
    double share,
    int n_threads = ctrex::cutils::openmp::get_num_threads());

/**
 * @brief Scales (and optionally centers) the columns of X in place, storing
 * the parameters.
 *
 * @details Pass 1 is validate_X() on the untouched matrix: on a throw X keeps
 * its bits. Pass 2, per column: optional centering -> divisor -> divide; with
 * centering off the stored means are zero, so denormalize_X() inverts both
 * variants. Under ScalingMode::NONE the divisor is 1, and one warning counts
 * the columns whose norm strays outside [0.25, 4] (unit-L2 contract).
 *
 * @param X Complex matrix to normalize (modified in place).
 * @param params Output: column means (zero when center == false) and scale
 * divisors (1.0 in ScalingMode::NONE).
 * @param center Subtract the complex column means (intercept absorption).
 * @param mode Column scaling convention (default L2).
 * @param n_threads Thread budget of the column passes (default: the budget of the library).
 * @param owner Name that starts the error texts.
 */
void normalize_X(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
    NormalizationParams& params,
    bool center,
    ScalingMode mode = ScalingMode::L2,
    int n_threads = ctrex::cutils::openmp::get_num_threads(),
    const char* owner = "normalize_X");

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
 * @param n_threads Thread budget of the column pass (default: the budget of the library).
 */
void normalize_matrix(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> M,
    bool center,
    double eps = std::numeric_limits<double>::epsilon(),
    bool verbose = false,
    ScalingMode mode = ScalingMode::L2,
    int n_threads = ctrex::cutils::openmp::get_num_threads());

/**
 * @brief Reverses the column normalization: X = X_normalized * scale + mean.
 *
 * @param X Complex matrix to denormalize (modified in place).
 * @param params Parameters from a prior normalize_X call.
 * @param n_threads Thread budget of the column pass (default: the budget of the library).
 */
void denormalize_X(Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
                  const NormalizationParams& params,
                  int n_threads = ctrex::cutils::openmp::get_num_threads());

/**
 * @brief Optionally centers y in place; stores the complex mean in params.
 *
 * @details A non-finite entry (real or imaginary part) throws
 * std::invalid_argument naming its 0-based index, before y is written. With
 * center == false, y is left untouched and the stored mean is exactly zero,
 * so decenter_y() inverts both variants uniformly. Centering y is the same
 * intercept statement as centering X: the selector applies both or neither.
 *
 * @param y Complex response (modified in place when center is true).
 * @param params Output: the complex mean of y (zero when center == false).
 * @param center Subtract the complex mean.
 * @param owner Name that starts the error text.
 */
void center_y(ctrex::cutils::types::VectorXcd& y, NormalizationParams& params,
             bool center, const char* owner = "center_y");

/**
 * @brief Reverses the centering: y = y_centered + y_mean.
 */
void decenter_y(ctrex::cutils::types::VectorXcd& y,
               const NormalizationParams& params);

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_DATA_NORMALIZER_HPP */
