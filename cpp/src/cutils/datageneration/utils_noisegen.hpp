// ===================================================================================
// utils_noisegen.hpp
// ===================================================================================
#ifndef CUTILS_DATAGENERATION_UTILS_NOISEGEN_HPP
#define CUTILS_DATAGENERATION_UTILS_NOISEGEN_HPP
// ===================================================================================
/**
 * @file utils_noisegen.hpp
 *
 * @brief Circularly-symmetric complex Gaussian noise generation with SNR helpers.
 *
 * @details Follows the conventions of the ctlars R reference
 * (generate_ccg_data.R): noise z ~ CN(0, noise_power) is drawn with
 * independent real and imaginary components, each N(0, noise_power / 2),
 * so that E[|z|^2] = noise_power. The SNR helpers convert between linear
 * and dB scales and derive the noise power from a signal and a target SNR.
 */
// ===================================================================================

// std includes
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cutils::datageneration::noisegen
namespace ctrex::cutils::datageneration::noisegen {

// ===================================================================================

/**
 * @brief Convert an SNR value from dB to linear scale.
 *
 * @param snr_db SNR in decibels.
 *
 * @return Linear SNR = 10^(snr_db / 10).
 */
inline double snr_db_to_linear(double snr_db) {
    return std::pow(10.0, snr_db / 10.0);
}


/**
 * @brief Convert an SNR value from linear scale to dB.
 *
 * @param snr_linear Linear SNR (must be > 0).
 *
 * @return SNR in decibels = 10 * log10(snr_linear).
 *
 * @throws std::invalid_argument if snr_linear is not > 0 (NaN included).
 */
inline double snr_linear_to_db(double snr_linear) {
    if (ctrex::cutils::fp_classify::isnan(snr_linear) || snr_linear <= 0.0) {
        throw std::invalid_argument("snr_linear_to_db: snr_linear must be > 0. Got: " +
                                    ctrex::cutils::text::number(snr_linear));
    }
    return 10.0 * std::log10(snr_linear);
}


/**
 * @brief Average power of a complex signal: mean(|y|^2).
 *
 * @param y Complex signal vector.
 *
 * @return Mean squared modulus of the entries.
 */
inline double signal_power(const ctrex::cutils::types::VectorXcd& y) {
    if (y.size() == 0) {
        throw std::invalid_argument("signal_power: y must have at least one entry. Got: 0 entries.");
    }
    return y.squaredNorm() / static_cast<double>(y.size());
}


/**
 * @brief Noise power needed to reach a target linear SNR for a given signal.
 *
 * @param y_true Noise-free complex signal.
 * @param snr_linear Target linear SNR (must be > 0).
 *
 * @return noise_power = signal_power(y_true) / snr_linear.
 *
 * @throws std::invalid_argument if snr_linear is not > 0 (NaN included).
 */
inline double noise_power_for_snr(
    const ctrex::cutils::types::VectorXcd& y_true,
    double snr_linear
) {
    if (ctrex::cutils::fp_classify::isnan(snr_linear) || snr_linear <= 0.0) {
        throw std::invalid_argument("noise_power_for_snr: snr_linear must be > 0. Got: " +
                                    ctrex::cutils::text::number(snr_linear));
    }
    return signal_power(y_true) / snr_linear;
}


/**
 * @brief Generate circularly-symmetric complex Gaussian noise CN(0, noise_power).
 *
 * @details Real and imaginary components are independent
 * N(0, noise_power / 2), so E[|z|^2] = noise_power (the theory-consistent
 * convention of generate_ccg_data.R, lines 80-81).
 *
 * @param n Number of noise samples.
 * @param noise_power Total complex noise variance (must be >= 0).
 * @param seed Seed for the random number generator.
 *
 * @return Complex noise vector of length n.
 *
 * @throws std::invalid_argument if noise_power is not >= 0 (NaN included).
 */
inline ctrex::cutils::types::VectorXcd generate_ccg_noise(
    Eigen::Index n,
    double noise_power,
    unsigned int seed
) {
    using ctrex::cutils::types::Scalar;
    using ctrex::cutils::types::VectorXcd;

    if (ctrex::cutils::fp_classify::isnan(noise_power) || noise_power < 0.0) {
        throw std::invalid_argument("generate_ccg_noise: noise_power must be >= 0. Got: " +
                                    ctrex::cutils::text::number(noise_power));
    }

    const double component_sd = std::sqrt(noise_power / 2.0);
    std::mt19937 gen(seed);

    VectorXcd z(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto [re, im] = ctrex::cutils::random::normal_pair(gen);
        z(i) = Scalar(component_sd * re, component_sd * im);
    }
    return z;
}

// ===================================================================================

} /* End of namespace ctrex::cutils::datageneration::noisegen */

#endif /* CUTILS_DATAGENERATION_UTILS_NOISEGEN_HPP */
