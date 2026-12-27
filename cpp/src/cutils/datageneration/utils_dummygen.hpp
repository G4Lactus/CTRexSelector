// ===================================================================================
// utils_dummygen.hpp
// ===================================================================================
#ifndef CUTILS_DATAGENERATION_UTILS_DUMMYGEN_HPP
#define CUTILS_DATAGENERATION_UTILS_DUMMYGEN_HPP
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
 * - COMPLEX_GAUSSIAN: circularly-symmetric complex normal CN(0, 1),
 *   generated as (N(0,1) + i N(0,1)) / sqrt(2) so the total complex
 *   variance E[|z|^2] = 1 (variance 1/2 per real/imaginary component).
 * - COMPLEX_CIRCULAR_UNIFORM: unit-modulus phase noise exp(i U(0, 2*pi)),
 *   uniformly distributed on the complex unit circle.
 *
 * Note: In the Complex T-Rex, dummy variables are scaled after generation per
 * the configured scaling mode (unit L2 or z-score), and they keep the share of
 * their mean that the columns of X have.
 *
 * Draws go through the portable transforms of
 * cutils/random/portable_distributions.hpp (the engine is std::mt19937,
 * whose bit stream the standard fixes), so a seeded dummy matrix is the same
 * on every platform.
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
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cutils::datageneration::dummygen
namespace ctrex::cutils::datageneration::dummygen {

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


/**
 * @brief 64-bit integer mixer (splitmix64 finalizer).
 *
 * @details 64-bit companion of mix_seed(). Combines a (base, index) pair into
 * a well-mixed 64-bit seed. INJECTIVITY: for a FIXED base, index -> result is
 * a bijection of the 64-bit space (index + c is injective mod 2^64, XOR with
 * a constant is bijective, and the splitmix64 finalizer is bijective), so two
 * distinct indices under the same base can NEVER collide. Across different
 * bases collisions are probabilistic at the 2^-64 scale — negligible even for
 * simulation studies with billions of generated columns. This is the reason
 * dummy generation derives per-column seeds through THIS mixer and not the
 * 32-bit mix_seed(), whose 2^32 output space produces real-world collisions
 * (bit-identical dummy columns) at the ~10^4-columns-per-design scale.
 *
 * @param base The base identifier (e.g., resolved experiment seed).
 * @param index The second identifier (e.g., global column index).
 *
 * @return std::uint64_t Mixed 64-bit seed.
 */
inline std::uint64_t mix_seed64(std::uint64_t base, std::uint64_t index) {
    // 1. Combine inputs non-linearly (64-bit golden ratio constant)
    std::uint64_t z = base ^ (index + 0x9e3779b97f4a7c15ULL +
                      (base << 12) + (base >> 4));

    // 2. Apply splitmix64 finalizer
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return z;
}


/**
 * @brief Construct a per-column mt19937 engine from a 64-bit (base, column) pair.
 *
 * @details Derives the 64-bit column seed via mix_seed64() and feeds BOTH
 * 32-bit halves into a std::seed_seq, so the full 64 bits of seed entropy
 * reach the engine state (a plain mt19937(uint32) constructor would truncate
 * back to the collision-prone 32-bit space).
 *
 * @param base_seed 64-bit block base seed.
 * @param column Global column index within the block's seed domain.
 *
 * @return std::mt19937 Freshly seeded engine for this column.
 */
inline std::mt19937 make_column_engine(std::uint64_t base_seed, std::uint64_t column) {
    const std::uint64_t s = mix_seed64(base_seed, column);
    std::seed_seq seq{
        static_cast<std::uint32_t>(s & 0xFFFFFFFFu),
        static_cast<std::uint32_t>(s >> 32)
    };
    return std::mt19937(seq);
}


// ============================================
// Work of a loop of seeded engines
// ============================================

// The unit is that of cutils::openmp::parallel_work_threshold: one entry of a plain pass over a matrix,
// about 0.2 ns. A loop of seeded engines reaches the threshold from a few thousand draws.

/** @brief Cost of one random draw, in entries of a plain pass. */
inline constexpr double draw_work = 80.0;

/** @brief Cost of seeding one std::mt19937 through a std::seed_seq, in entries of a plain pass. */
inline constexpr double seed_seq_engine_work = 32'000.0;

/** @brief Returns the work of a loop of seeded engines, to compare with the parallel work threshold.
 *  @param engines Number of engines seeded (the columns of the loop).
 *  @param draws_per_engine Draws that each engine makes.
 *  @param engine_work Cost of one seeding (seed_seq_engine_work). */
[[nodiscard]] inline double seeded_loop_work(std::size_t engines, std::size_t draws_per_engine,
                                             double engine_work) noexcept {
    return static_cast<double>(engines) * (static_cast<double>(draws_per_engine) * draw_work + engine_work);
}


// ============================================
// Unified Distribution Configuration
// ============================================

/**
 * @brief Configuration for complex-valued dummy variable distribution.
 *
 * @details Administration structure to specify distribution type and parameters.
 */
struct DummyDistribution {

    // ============================================
    // Enumeration for distribution types
    // ============================================
    /**
     * @brief Distribution type enumeration.
     */
    enum class Type {
        /** @brief Circularly-symmetric complex Gaussian CN(0, 1). */
        COMPLEX_GAUSSIAN,

        /** @brief Unit-modulus uniform phase exp(i U(0, 2*pi)). */
        COMPLEX_CIRCULAR_UNIFORM
    };


    // ============================================
    // Core member: distribution type
    // ============================================
    /** @brief Distribution type (Default: COMPLEX_GAUSSIAN). */
    Type type = Type::COMPLEX_GAUSSIAN;


    // ============================================
    // Constructors
    // ============================================

    /** @brief Default constructor (COMPLEX_GAUSSIAN distribution). */
    DummyDistribution() : type(Type::COMPLEX_GAUSSIAN) {};

    /** @brief Construct with specific type, using default parameters. */
    explicit DummyDistribution(Type t): type(t) {};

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
    static DummyDistribution complex_gaussian() {
        return DummyDistribution(Type::COMPLEX_GAUSSIAN);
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
    static DummyDistribution complex_circular_uniform() {
        return DummyDistribution(Type::COMPLEX_CIRCULAR_UNIFORM);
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
 * @brief Generate complex dummy variables using hashed 64-bit seeding for uniqueness.
 *
 * @details Avoid the overflow/overlap risk of linear seeding (base + i).
 *
 * Per-column seeds are derived as mix_seed64(base_seed, col_offset + j):
 * injective in the column index for a fixed base (see mix_seed64), so columns
 * generated under the SAME base can never be bit-identical. `col_offset`
 * exists for callers that grow a design incrementally (HCONCAT expansions):
 * by generating appended blocks under the SAME base with the global column
 * index, the whole grown matrix stays inside one injective seed domain —
 * duplicate columns are impossible by construction, and the first p columns
 * are prefix-stable (identical to a smaller earlier call).
 *
 * Real and imaginary parts are consecutive variates from the same per-column
 * engine, so the injectivity argument covers the full complex column.
 *
 * @tparam MatrixType Eigen-compatible complex matrix type
 * (e.g. Eigen::MatrixXcd or Eigen::Map<Eigen::MatrixXcd>).
 *
 * @param D Reference to the matrix to be filled with dummies (n x p).
 * @param n Number of rows.
 * @param p Number of columns to generate (number of dummies in D).
 * @param base_seed 64-bit base seed for random number generation.
 * @param dist Distribution configuration.
 * @param col_offset Global column index of D's first column within the
 *                   base's seed domain (0 for standalone matrices).
 * @param n_threads Thread budget of the column loop (default: the budget of the library). The draws do
 *                  not depend on it.
 */
template<typename MatrixType>
inline void generate_dummies(
    MatrixType& D,
    std::size_t n,
    std::size_t p,
    std::uint64_t base_seed,
    const DummyDistribution& dist = DummyDistribution::complex_gaussian(),
    std::size_t col_offset = 0,
    int n_threads = ctrex::cutils::openmp::get_num_threads()
) {
    using Scalar = ctrex::cutils::types::Scalar;

    // OpenMP Safety:
    // Each column iteration uses a local PRNG.
    // The seed is mix_seed64(base, col_offset + j): deterministic, and unique
    // per column WITHIN a base (injective; cross-base collisions are 2^-64).
    // Threads cannot generate duplicates or race on the PRNG state.

    // Team of the column loop: the budget, or 1 below the work threshold. A complex entry is two draws.
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, seeded_loop_work(p, 2 * n, seed_seq_engine_work));

    // Choose generation method based on distribution type
    switch (dist.get_type()) {

        /** @brief Generate circularly-symmetric complex Gaussian dummies. */
        case DummyDistribution::Type::COMPLEX_GAUSSIAN: {
            const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
            #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
            for (std::size_t j = 0; j < p; ++j) {
                ctrex::cutils::openmp::team_probe::record();
                std::mt19937 gen = make_column_engine(base_seed, col_offset + j);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto [re, im] =
                        ctrex::cutils::random::normal_pair(gen);
                    D(i, j) = Scalar(re * inv_sqrt2, im * inv_sqrt2);
                }
            }
            break;
        }


        /** @brief Generate unit-modulus uniform-phase dummies. */
        case DummyDistribution::Type::COMPLEX_CIRCULAR_UNIFORM: {
            #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
            for (std::size_t j = 0; j < p; ++j) {
                ctrex::cutils::openmp::team_probe::record();
                std::mt19937 gen = make_column_engine(base_seed, col_offset + j);
                for (std::size_t i = 0; i < n; ++i) {
                    const double phase = ctrex::cutils::random::uniform_real(
                        gen, 0.0, 2.0 * std::numbers::pi);
                    D(i, j) = Scalar(std::cos(phase), std::sin(phase));
                }
            }
            break;
        }


        default: {
            throw std::invalid_argument("generate_dummies: unknown dummy distribution.");
        }
    }
}

// ===================================================================================

} /* End of namespace ctrex::cutils::datageneration::dummygen */

#endif /* CUTILS_DATAGENERATION_UTILS_DUMMYGEN_HPP */
