// ===================================================================================
// utils_datagen.hpp
// ===================================================================================
#ifndef CUTILS_DATAGENERATION_UTILS_DATAGEN_HPP
#define CUTILS_DATAGENERATION_UTILS_DATAGEN_HPP
// ===================================================================================
/**
 * @file utils_datagen.hpp
 *
 * @brief Synthetic complex-valued regression data generation.
 *
 * @details C++ port of the ctlars R reference generator
 * (generate_ccg_data.R): white circularly-symmetric complex Gaussian (WCCCG)
 * predictors, a sparse complex coefficient vector (entries 1 + 1i on a random
 * support), and circular complex Gaussian noise scaled to a target SNR.
 *
 * Used by tests and demos as the behavioral reference data model.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/datageneration/utils_noisegen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cutils::datageneration::datagen
namespace ctrex::cutils::datageneration::datagen {

// ===================================================================================

/**
 * @brief Container for a synthetic complex regression problem.
 */
struct SyntheticCCGData {
    /** @brief Complex design matrix (n x p), WCCCG predictors. */
    ctrex::cutils::types::MatrixXcd X;

    /** @brief Noisy complex response vector (n). */
    ctrex::cutils::types::VectorXcd y;

    /** @brief Noise-free response X * beta (n). */
    ctrex::cutils::types::VectorXcd y_true;

    /** @brief True complex coefficient vector (p), sparse. */
    ctrex::cutils::types::VectorXcd beta;

    /** @brief Indices of the true support (0-based, sorted). */
    std::vector<std::size_t> support;

    /** @brief Realized linear SNR used for the noise. */
    double snr_linear{};

    /** @brief Realized total complex noise power E[|z|^2]. */
    double noise_power{};
};


/**
 * @brief Configuration for the synthetic data generator.
 *
 * @details Defaults follow generate_ccg_data.R: unit-variance components for
 * real and imaginary predictor parts, 5 active coefficients of value 1 + 1i,
 * and a linear target SNR of 2.
 */
struct SyntheticCCGConfig {
    /** @brief Standard deviation of the real predictor component, finite and >= 0. */
    double sd_xr = 1.0;

    /** @brief Standard deviation of the imaginary predictor component, finite and >= 0. */
    double sd_xi = 1.0;

    /** @brief Number of active (non-zero) coefficients. */
    std::size_t beta_cardinality = 5;

    /** @brief Value assigned to active coefficients. */
    ctrex::cutils::types::Scalar beta_value{1.0, 1.0};

    /** @brief If true, derive noise power from the target SNR. A model without a signal has no SNR and
     *  needs false. */
    bool set_snr = true;

    /** @brief Target linear SNR (used when set_snr is true). */
    double snr_linear = 2.0;

    /** @brief Explicit noise power (used when set_snr is false). */
    double noise_power = 1.0;
};


/**
 * @brief Generate a synthetic complex-valued sparse regression problem.
 *
 * @details Port of ctlars::generate_ccg_data:
 * 1. X entries have independent real/imaginary parts N(0, sd^2) each.
 * 2. beta has `beta_cardinality` entries equal to `beta_value` on a random
 *    support, the rest are zero.
 * 3. y_true = X * beta; noise ~ CN(0, noise_power) with noise_power chosen
 *    from the target SNR (or given explicitly).
 *
 * @param n Number of samples (rows).
 * @param p Number of predictors (columns).
 * @param seed Seed for the random number generator.
 * @param config Generator configuration (see SyntheticCCGConfig).
 *
 * @return SyntheticCCGData with X, y, y_true, beta, support and noise stats.
 *
 * @throws std::invalid_argument on invalid dimensions or cardinality, for a standard deviation that is
 *         negative or not finite, and for a target SNR where X * beta is zero.
 */
inline SyntheticCCGData generate_ccg_data(
    Eigen::Index n,
    Eigen::Index p,
    unsigned int seed,
    const SyntheticCCGConfig& config = SyntheticCCGConfig()
) {
    using ctrex::cutils::types::MatrixXcd;
    using ctrex::cutils::types::Scalar;
    using ctrex::cutils::types::VectorXcd;
    namespace noisegen = ctrex::cutils::datageneration::noisegen;

    if (n < 1 || p < 1) {
        throw std::invalid_argument("generate_ccg_data: n and p must be >= 1. Got: n = " + std::to_string(n) +
                                    ", p = " + std::to_string(p));
    }
    if (config.beta_cardinality > static_cast<std::size_t>(p)) {
        throw std::invalid_argument("generate_ccg_data: beta_cardinality must be <= p. Got: beta_cardinality = " +
                                    std::to_string(config.beta_cardinality) + ", p = " + std::to_string(p));
    }

    for (const auto& [sd, name] : {std::pair{config.sd_xr, "sd_xr"}, std::pair{config.sd_xi, "sd_xi"}}) {
        if (!ctrex::cutils::fp_classify::isfinite(sd) || sd < 0.0) {
            throw std::invalid_argument(std::string("generate_ccg_data: ") + name +
                                        " must be >= 0 and finite. Got: " + ctrex::cutils::text::number(sd));
        }
    }

    std::mt19937 gen(seed);

    SyntheticCCGData data;

    // 1. WCCCG design matrix: independent real/imag components per entry
    //    (one portable normal pair per entry: real part first)
    data.X.resize(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const auto [zr, zi] = ctrex::cutils::random::normal_pair(gen);
            data.X(i, j) = Scalar(config.sd_xr * zr, config.sd_xi * zi);
        }
    }

    // 2. Sparse complex coefficient vector on a random support
    //    (portable Fisher-Yates; std::shuffle is implementation-defined)
    std::vector<std::size_t> indices(static_cast<std::size_t>(p));
    std::iota(indices.begin(), indices.end(), 0);
    ctrex::cutils::random::shuffle(indices.begin(), indices.end(), gen);
    data.support.assign(indices.begin(),
                        indices.begin() +
                            static_cast<std::ptrdiff_t>(config.beta_cardinality));
    std::sort(data.support.begin(), data.support.end());

    data.beta = VectorXcd::Zero(p);
    for (auto idx : data.support) {
        data.beta(static_cast<Eigen::Index>(idx)) = config.beta_value;
    }

    // 3. Noise-free response and SNR-calibrated circular noise
    data.y_true = data.X * data.beta;

    if (config.set_snr) {
        if (noisegen::signal_power(data.y_true) == 0.0) {
            throw std::invalid_argument(
                "generate_ccg_data: a target SNR needs a signal, and X * beta is zero. Set set_snr = false and "
                "give noise_power. Got: beta_cardinality = " + std::to_string(config.beta_cardinality) +
                ", beta_value = " + ctrex::cutils::text::number(config.beta_value));
        }
        data.snr_linear = config.snr_linear;
        data.noise_power = noisegen::noise_power_for_snr(data.y_true,
                                                         config.snr_linear);
    } else {
        data.noise_power = config.noise_power;
        // Finite sentinel for the noise-free case (no infinity sentinels:
        // a consumer may compile this header with -ffast-math)
        data.snr_linear = (data.noise_power > 0.0)
            ? noisegen::signal_power(data.y_true) / data.noise_power
            : std::numeric_limits<double>::max();
    }

    const auto noise = noisegen::generate_ccg_noise(
        n, data.noise_power, gen());
    data.y = data.y_true + noise;

    return data;
}

// ===================================================================================

} /* End of namespace ctrex::cutils::datageneration::datagen */

#endif /* CUTILS_DATAGENERATION_UTILS_DATAGEN_HPP */
