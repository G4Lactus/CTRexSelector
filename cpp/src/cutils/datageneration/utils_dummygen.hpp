// ===================================================================================
// utils_dummygen.hpp
// ===================================================================================
#ifndef CUTILS_DATAGENERATION_UTILS_DUMMYGEN_HPP
#define CUTILS_DATAGENERATION_UTILS_DUMMYGEN_HPP
// ===================================================================================
/**
 * @file utils_dummygen.hpp
 *
 * @brief Dummy variable generation for complex-valued feature matrices.
 *
 * @details A dummy stands for a null column of X. The count of the dummies that
 * enter a forward solver controls the false discovery rate only when a dummy and
 * a null column enter on equal terms, so the kind of the dummy matters:
 * - MATCHED: the dummy holds the circularity quotient sum c^2 / sum |c|^2 of a
 *   column of X exactly (c is the centered column) and is random otherwise. A
 *   real column gets a real dummy, a constant one a proper dummy
 *   (generate_matched_dummies()).
 * - COMPLEX_GAUSSIAN: proper complex normal CN(0, 1), generated as
 *   (N(0,1) + i N(0,1)) / sqrt(2), so that E[|z|^2] = 1 and E[z^2] = 0. It is
 *   the dummy of the CTrex R reference (complex_random_experiments.R) and
 *   matches proper columns only (generate_dummies()).
 *
 * In every selector a dummy keeps the share of its mean that the columns of X
 * have. The plain selector and T-Rex+DA scale the dummies after the draw by
 * the configured scaling mode.
 *
 * T-Rex+GVS draws its cluster dummies itself and reads the type alone. MATCHED
 * gives them the covariance and the pseudo-covariance of their cluster on
 * average, COMPLEX_GAUSSIAN the covariance alone. Their norms stay as drawn,
 * up to one common factor that comes with the share of the mean.
 *
 * Draws go through the portable transforms of
 * cutils/random/portable_distributions.hpp (the engine is std::mt19937,
 * whose bit stream the standard fixes), so a seeded dummy matrix is the same
 * on every platform.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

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
// Kind of the dummies
// ============================================

/** @brief The kind of the dummies that a selector draws. */
struct DummyDistribution {

    // ============================================
    // Enumeration for distribution types
    // ============================================
    /**
     * @brief Distribution type enumeration.
     */
    enum class Type {
        /** @brief Each dummy holds the circularity quotient of a column of X exactly and is random otherwise.
         *  Drawn by generate_matched_dummies(), which takes the quotients. generate_dummies() refuses it.
         *  In T-Rex+GVS a Gaussian draw with the covariance and the pseudo-covariance of the cluster. */
        MATCHED,

        /** @brief Proper (circularly-symmetric) complex Gaussian CN(0, 1), whatever X is. In T-Rex+GVS a proper
         *  draw with the covariance of the cluster. */
        COMPLEX_GAUSSIAN
    };


    // ============================================
    // Core member: distribution type
    // ============================================
    /** @brief Distribution type (default MATCHED). */
    Type type = Type::MATCHED;


    // ============================================
    // Constructors
    // ============================================

    /** @brief Default constructor (MATCHED). */
    DummyDistribution() = default;

    /** @brief Constructs from a type. */
    explicit DummyDistribution(Type t): type(t) {}

    // ============================================
    // Named constructors (factory pattern)
    // ============================================

    /** @brief Returns the matched type: a dummy follows a column of X, and in T-Rex+GVS its cluster. */
    static DummyDistribution matched() {
        return DummyDistribution(Type::MATCHED);
    }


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


    // ============================================
    // Accessors
    // ============================================

    /** @brief Get distribution type. */
    Type get_type() const { return type; }
};


// ============================================
// Core Functionalities
// ============================================

/** @brief Refuses a matrix D of other sizes than the n rows and p columns that @p caller was asked to fill.
 *  @throws std::invalid_argument naming @p caller and both sizes. */
template<typename MatrixType>
void refuse_other_sizes(const MatrixType& D, std::size_t n, std::size_t p, const char* caller) {
    if (static_cast<std::size_t>(D.rows()) == n && static_cast<std::size_t>(D.cols()) == p) { return; }
    throw std::invalid_argument(
        std::string(caller) + ": D must have n rows and p columns. Got: " + std::to_string(D.rows()) + " x " +
        std::to_string(D.cols()) + ", n = " + std::to_string(n) + ", p = " + std::to_string(p));
}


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
 * @param dist Kind of the dummies: COMPLEX_GAUSSIAN (the default here). MATCHED is refused with
 *             std::invalid_argument, because it needs the quotients (generate_matched_dummies()).
 * @param col_offset Global column index of D's first column within the
 *                   base's seed domain (0 for standalone matrices).
 * @param n_threads Thread budget of the column loop (default: the budget of the library). The draws do
 *                  not depend on it.
 *
 * @throws std::invalid_argument before D is written if D is not n x p, or for a kind that it refuses.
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

    refuse_other_sizes(D, n, p, "generate_dummies");

    // OpenMP Safety:
    // Each column iteration uses a local PRNG.
    // The seed is mix_seed64(base, col_offset + j): deterministic, and unique
    // per column WITHIN a base (injective; cross-base collisions are 2^-64).
    // Threads cannot generate duplicates or race on the PRNG state.

    // Team of the column loop: the budget, or 1 below the work threshold. A complex entry is two draws.
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, seeded_loop_work(p, 2 * n, seed_seq_engine_work));

    // No default label: the compiler reports a type that has no case
    switch (dist.get_type()) {

        case DummyDistribution::Type::MATCHED:
            throw std::invalid_argument(
                "generate_dummies: MATCHED dummies need the circularity quotients of the columns they stand for. "
                "Call generate_matched_dummies().");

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
            return;
        }
    }
    throw std::invalid_argument("generate_dummies: unknown dummy distribution.");
}


// ============================================
// Matched dummies
// ============================================

/** @brief Weights of a matched dummy c = h (along_u u + i along_v v), with u and v orthonormal, centered and
 *  real: c has norm 1 and sum c^2 = h^2 (along_u^2 - along_v^2), the circularity quotient. */
struct MatchedWeights {
    /** @brief Weight of u: sqrt((1 + kappa) / 2), kappa the modulus of the quotient. */
    double along_u = 0.0;
    /** @brief Weight of v: sqrt((1 - kappa) / 2), exactly 0 for a quotient of modulus 1. */
    double along_v = 0.0;
    /** @brief Phase factor h: the square root of quotient / kappa with a nonnegative real part, 1 for 0. */
    ctrex::cutils::types::Scalar h{1.0, 0.0};
};


/** @brief Returns the weights of a matched dummy for a quotient of modulus at most 1 (a modulus above 1 counts as
 *  1). Real square roots and divisions alone, in the form of h that does not cancel: the last bits of a
 *  complex square root and of a trigonometric function differ between platforms. */
[[nodiscard]] inline MatchedWeights matched_weights(const ctrex::cutils::types::Scalar& quotient) {
    // A squared modulus below the normal range has no exact root, and such a quotient is 0 up to rounding.
    // The products and their sum are separate statements, so a compiler that contracts within a statement
    // alone fuses nothing here.
    const double squared_re = quotient.real() * quotient.real();
    const double squared_im = quotient.imag() * quotient.imag();
    const double squared = squared_re + squared_im;
    const bool has_phase = squared >= std::numeric_limits<double>::min();
    const double modulus = has_phase ? std::sqrt(squared) : 0.0;
    const double kappa = std::min(modulus, 1.0);

    MatchedWeights weights;
    weights.along_u = std::sqrt((1.0 + kappa) / 2.0);
    weights.along_v = std::sqrt((1.0 - kappa) / 2.0);
    if (has_phase) {
        const double z_re = quotient.real() / modulus;
        const double z_im = quotient.imag() / modulus;
        if (z_re >= 0.0) {
            const double h_re = std::sqrt((1.0 + z_re) / 2.0);
            weights.h = {h_re, z_im / (2.0 * h_re)};
        } else {
            const double h_im_modulus = std::sqrt((1.0 - z_re) / 2.0);
            const double h_im = z_im < 0.0 ? -h_im_modulus : h_im_modulus;
            weights.h = {z_im / (2.0 * h_im), h_im};
        }
    }
    return weights;
}


/** @brief Fills D (n x p) with dummies that hold given circularity quotients: column j takes the quotient
 *  q = quotients((col_offset + j) mod quotients.size()), of modulus at most 1. Minus its mean the column has norm
 *  1 and sum c^2 / sum |c|^2 = q, both up to rounding. Its mean is that of its draw. The draws are those of
 *  COMPLEX_GAUSSIAN for the same base_seed and col_offset, whatever n_threads, and for n < 3 so are the columns.
 *  Throws std::invalid_argument, before D is written, when quotients is empty or D is not n x p. */
template<typename MatrixType>
void generate_matched_dummies(
    MatrixType& D,
    std::size_t n,
    std::size_t p,
    std::uint64_t base_seed,
    const Eigen::Ref<const ctrex::cutils::types::VectorXcd>& quotients,
    std::size_t col_offset = 0,
    int n_threads = ctrex::cutils::openmp::get_num_threads()
) {
    using Scalar = ctrex::cutils::types::Scalar;

    // The source column is taken modulo the number of quotients
    const auto num_quotients = static_cast<std::size_t>(quotients.size());
    if (num_quotients == 0) {
        throw std::invalid_argument(
            "generate_matched_dummies: quotients is empty. It needs one circularity quotient per column of X.");
    }
    refuse_other_sizes(D, n, p, "generate_matched_dummies");

    // Two orthonormal centered columns need three rows
    if (n < 3) {
        generate_dummies(D, n, p, base_seed, DummyDistribution::complex_gaussian(), col_offset, n_threads);
        return;
    }

    // Team of the column loop, as in generate_dummies()
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, seeded_loop_work(p, 2 * n, seed_seq_engine_work));
    const auto rows = static_cast<Eigen::Index>(n);

    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        const std::size_t column = col_offset + j;
        const MatchedWeights weights =
            matched_weights(quotients(static_cast<Eigen::Index>(column % num_quotients)));

        // Both draws are made for every quotient, so the stream of the engine does not depend on it
        std::mt19937 gen = make_column_engine(base_seed, column);
        Eigen::VectorXd u(rows);
        Eigen::VectorXd v(rows);
        for (Eigen::Index i = 0; i < rows; ++i) {
            const auto [a, b] = ctrex::cutils::random::normal_pair(gen);
            u(i) = a;
            v(i) = b;
        }

        // u: the first draw, centered, at norm 1. Its mean in the same units goes back at the end.
        const double mean_a = u.mean();
        u.array() -= mean_a;
        const double norm_u = u.norm();
        u /= norm_u;
        const double mean_along_u = weights.along_u * (mean_a / norm_u);

        // v: the second draw, centered, orthogonal to u, at norm 1. A quotient of modulus 1 does without it, so
        // the column of the quotient 1 is exactly real and that of -1 exactly imaginary.
        const bool with_v = weights.along_v > 0.0;
        double mean_along_v = 0.0;
        if (with_v) {
            const double mean_b = v.mean();
            v.array() -= mean_b;
            const double overlap = u.dot(v);
            v -= overlap * u;
            const double norm_v = v.norm();
            v /= norm_v;
            mean_along_v = weights.along_v * (mean_b / norm_v);
        }

        // Every product is its own statement: a compiler that contracts within a statement alone fuses none
        for (std::size_t i = 0; i < n; ++i) {
            const auto row = static_cast<Eigen::Index>(i);
            const double along_u = weights.along_u * u(row);
            const double along_v = with_v ? weights.along_v * v(row) : 0.0;
            const double x = along_u + mean_along_u;
            const double y = along_v + mean_along_v;
            const double re_x = weights.h.real() * x;
            const double re_y = weights.h.imag() * y;
            const double im_x = weights.h.imag() * x;
            const double im_y = weights.h.real() * y;
            D(i, j) = Scalar(re_x - re_y, im_y + im_x);
        }
    }
}

// ===================================================================================

} /* End of namespace ctrex::cutils::datageneration::dummygen */

#endif /* CUTILS_DATAGENERATION_UTILS_DUMMYGEN_HPP */
