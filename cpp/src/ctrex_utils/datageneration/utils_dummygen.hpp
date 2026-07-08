// ===================================================================================
// utils_dummygen.hpp
// ===================================================================================
#ifndef CTREX_UTILS_DATAGENERATION_DUMMYGEN_HPP
#define CTREX_UTILS_DATAGENERATION_DUMMYGEN_HPP
// ===================================================================================
/**
 * @file utils_dummygen.hpp
 *
 * @brief Complex-valued dummy variable generation.
 *
 * @details Provides distribution types and parallel generation functions for
 * dummy variable generation and augmentation of complex feature matrices.
 *
 * All distributions are centered (mean ≈ 0) and scaled appropriately
 * for use as null features in false discovery rate control methods.
 *
 * Distributions must satisfy:
 * - Exchangeability: No inherent ordering or correlation structure
 * - Centered: E[D] ≈ 0 to avoid spurious correlation with response
 * - Appropriate variance: Similar scale to real predictors
 *
 * Complex-valued distributions (following the CTrex R reference,
 * complex_random_experiments.R):
 * - ComplexGaussian: circularly-symmetric complex normal CN(0, 1),
 *   generated as (N(0,1) + i N(0,1)) / sqrt(2) so the total complex
 *   variance E[|z|^2] = 1 (variance 1/2 per real/imaginary component).
 * - ComplexCircularUniform: unit-modulus phase noise exp(i U(0, 2*pi)),
 *   uniformly distributed on the complex unit circle.
 *
 * Note: In the Complex T-Rex, dummy variables are L2-normalized after
 * generation.
 */
// ===================================================================================

// std includes
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <ctrex_utils/openmp/utils_openmp.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_utils::datageneration::dummygen
namespace ctrex::ctrex_utils::datageneration::dummygen {

// ===================================================================================

// ============================================
// Seeding Helper
// ============================================

/**
 * @brief High-quality integer mixer (MurmurHash3 finalizer).
 *
 * @details Converts a (base, index) pair into a statistically independent random seed.
 * This is O(1) and extremely fast (bitwise ops only).
 * It ensures that sequential inputs (e.g., k=1, k=2) produce widely
 * separated, uncorrelated seeds, preventing overlap or thread collisions.
 *
 * @see https://en.wikipedia.org/wiki/MurmurHash
 *
 * @param base The base identifier (e.g., experiment seed).
 * @param index The second identifier (e.g., column index or loop index).
 *
 * @return std::uint32_t Unique mixed seed.
 */
inline std::uint32_t mix_seed(std::uint32_t base, std::size_t index) {
    // 1. Combine inputs non-linearly (Standard hash combine)
    //  0x9e3779b9 is the golden ratio constant (prevents zero-stuck states)
    std::uint32_t h = base ^ (static_cast<std::uint32_t>(index) + 0x9e3779b9 +
                      (base << 6) + (base >> 2));

    // 2. Apply MurmurHash3 finalizer
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h;
}


// ============================================
// Unified Distribution Configuration
// ============================================

/**
 * @brief Configuration for complex-valued dummy variable distribution.
 *
 * @details Administration structure to specify distribution type and parameters.
 */
struct Distribution {

    // ============================================
    // Enumeration for distribution types
    // ============================================
    /**
     * @brief Distribution type enumeration.
     */
    enum class Type {
        /** @brief Circularly-symmetric complex Gaussian CN(0, 1). */
        ComplexGaussian,

        /** @brief Unit-modulus uniform phase exp(i U(0, 2*pi)). */
        ComplexCircularUniform
    };


    // ============================================
    // Core member: distribution type
    // ============================================
    /** @brief Distribution type (Default: ComplexGaussian). */
    Type type = Type::ComplexGaussian;


    // ============================================
    // Constructors
    // ============================================

    /** @brief Default constructor (ComplexGaussian distribution). */
    Distribution() : type(Type::ComplexGaussian) {};

    /** @brief Construct with specific type, using default parameters. */
    explicit Distribution(Type t): type(t) {};

    // ============================================
    // Named constructors (factory pattern)
    // ============================================

    /**
     * @brief Create circularly-symmetric complex Gaussian CN(0, 1).
     *
     * @details Real and imaginary parts are independent N(0, 1/2), so the
     * total complex variance E[|z|^2] = 1 and E[z^2] = 0 (circular symmetry).
     * Matches the "Complex Gaussian" dummy type of the CTrex R reference,
     * which draws (rnorm + 1i * rnorm) / sqrt(2).
     *
     * @see https://en.wikipedia.org/wiki/Complex_normal_distribution
     *
     * @return Distribution instance for the complex Gaussian distribution.
     */
    static Distribution ComplexGaussian() {
        return Distribution(Type::ComplexGaussian);
    }


    /**
     * @brief Create complex circular uniform distribution exp(i U(0, 2*pi)).
     *
     * @details Unit-modulus samples with uniformly random phase: |z| = 1,
     * E[z] = 0, E[|z|^2] = 1. Matches the "Complex Circular Uniform" dummy
     * type of the CTrex R reference.
     *
     * @return Distribution instance for the circular uniform distribution.
     */
    static Distribution ComplexCircularUniform() {
        return Distribution(Type::ComplexCircularUniform);
    }


    // ============================================
    // Accessors
    // ============================================

    /** @brief Get distribution type. */
    Type get_type() const { return type; }
};


// ============================================
// Core Functionalities
// ============================================

/**
 * @brief Generate complex dummy variables using hashed seeding for uniqueness.
 *
 * @details Avoid the overflow/overlap risk of linear seeding (base + i).
 *
 * @tparam MatrixType Eigen-compatible complex matrix type
 * (e.g. Eigen::MatrixXcd or Eigen::Map<Eigen::MatrixXcd>).
 *
 * @param D Reference to the matrix to be filled with dummies.
 * @param n Number of rows.
 * @param p Number of columns (number of dummies).
 * @param base_seed Base seed for random number generation.
 * @param dist Distribution configuration.
 */
template<typename MatrixType>
inline void generate_dummies(
    MatrixType& D,
    std::size_t n,
    std::size_t p,
    unsigned int base_seed,
    const Distribution& dist = Distribution::ComplexGaussian()
) {
    using Scalar = ctrex::ctrex_utils::types::Scalar;

    // OpenMP Safety:
    // Each column iteration uses a local PRNG.
    // The seed is mix_seed(base, j), which is deterministic and unique per column.
    // Threads cannot generate duplicates or race on the PRNG state.

    // Choose generation method based on distribution type
    switch (dist.get_type()) {

        /** @brief Generate circularly-symmetric complex Gaussian dummies. */
        case Distribution::Type::ComplexGaussian: {
            const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
            #pragma omp parallel for schedule(static)
            for (std::size_t j = 0; j < p; ++j) {
                std::mt19937 gen(mix_seed(base_seed, j));
                std::normal_distribution<double> distribution(0.0, 1.0);
                for (std::size_t i = 0; i < n; ++i) {
                    const double re = distribution(gen);
                    const double im = distribution(gen);
                    D(i, j) = Scalar(re * inv_sqrt2, im * inv_sqrt2);
                }
            }
            break;
        }


        /** @brief Generate unit-modulus uniform-phase dummies. */
        case Distribution::Type::ComplexCircularUniform: {
            #pragma omp parallel for schedule(static)
            for (std::size_t j = 0; j < p; ++j) {
                std::mt19937 gen(mix_seed(base_seed, j));
                std::uniform_real_distribution<double> distribution(
                    0.0, 2.0 * std::numbers::pi);
                for (std::size_t i = 0; i < n; ++i) {
                    const double phase = distribution(gen);
                    D(i, j) = Scalar(std::cos(phase), std::sin(phase));
                }
            }
            break;
        }


        default: {
            throw std::invalid_argument("Unsupported dummy distribution.");
        }
    }
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_utils::datageneration::dummygen */

#endif /* CTREX_UTILS_DATAGENERATION_DUMMYGEN_HPP */
