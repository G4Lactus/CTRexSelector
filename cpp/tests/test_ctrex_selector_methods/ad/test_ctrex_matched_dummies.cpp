// The matched dummies of the plain selector and of T-Rex+DA. A dummy holds the circularity quotient
// sum c^2 / sum |c|^2 of its column of X (c is the column minus its mean) and is random otherwise.
// The expected dummies are recomputed here from the normal pairs that the engine of each column draws.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/quiet_control.hpp"

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
namespace dn = ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace bufreg = ctrex::cutils::buffer_registry;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace fpc = ctrex::cutils::fp_classify;
namespace lg = ctrex::cutils::logging;
namespace omp_utils = ctrex::cutils::openmp;
namespace rnd = ctrex::cutils::random;
namespace ct = ctrex::cutils::types;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods {

namespace {

using DummyType = dg::DummyDistribution::Type;
using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

// ------------------------------------------------------------------------------------------------
// The expected values, recomputed
// ------------------------------------------------------------------------------------------------

/** @brief A column split into the part without its mean and the mean. */
struct SplitColumn {
    ct::VectorXcd centered;
    ct::Scalar mean;

    /** @brief Returns the column with the given share of its mean. */
    ct::VectorXcd with_share(double share) const { return centered.array() + share * mean; }
};

/** @brief Splits a column by a plain sum over its rows. */
SplitColumn split(const ct::VectorXcd& x) {
    ct::Scalar sum(0.0, 0.0);
    for (Eigen::Index i = 0; i < x.size(); ++i) { sum += x(i); }
    const ct::Scalar mean = sum / static_cast<double>(x.size());
    return {x.array() - mean, mean};
}

/** @brief Returns sum c^2 / sum |c|^2 of a column minus its mean, from the definition. */
ct::Scalar quotient_of(const ct::VectorXcd& x) {
    const ct::VectorXcd c = split(x).centered;
    ct::Scalar squares(0.0, 0.0);
    double moduli = 0.0;
    for (Eigen::Index i = 0; i < c.size(); ++i) {
        squares += c(i) * c(i);
        moduli += std::norm(c(i));
    }
    return squares / moduli;
}

/** @brief The draws of one dummy column: row i holds the normal pair number i of the engine of the column. */
struct ColumnDraws {
    std::vector<double> a, b;
    ColumnDraws(std::size_t n, std::uint64_t base_seed, std::uint64_t column) : a(n), b(n) {
        std::mt19937 gen = dg::make_column_engine(base_seed, column);
        for (std::size_t i = 0; i < n; ++i) {
            const auto [first, second] = rnd::normal_pair(gen);
            a[i] = first;
            b[i] = second;
        }
    }
};

/** @brief Returns the mean of the values. */
double mean_of(const std::vector<double>& values) {
    double sum = 0.0;
    for (const double value : values) { sum += value; }
    return sum / static_cast<double>(values.size());
}

/** @brief Returns the values minus their mean. */
std::vector<double> without_mean(std::vector<double> values) {
    const double mean = mean_of(values);
    for (double& value : values) { value -= mean; }
    return values;
}

/** @brief Returns the inner product of two real columns. */
double dot(const std::vector<double>& x, const std::vector<double>& y) {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) { sum += x[i] * y[i]; }
    return sum;
}

/** @brief Returns the square root of q / |q| with a nonnegative real part, i for a negative real q, 1 for 0. */
ct::Scalar half_phase(const ct::Scalar& q) {
    if (q == ct::Scalar(0.0, 0.0)) { return {1.0, 0.0}; }
    if (q.imag() == 0.0) { return q.real() > 0.0 ? ct::Scalar(1.0, 0.0) : ct::Scalar(0.0, 1.0); }
    return std::polar(1.0, 0.5 * std::arg(q));
}

/** @brief Returns the matched dummy of the quotient q: with the orthonormal centered pair u, v of the draws,
 *  h (sqrt((1 + |q|) / 2) u + i sqrt((1 - |q|) / 2) v), and the mean of the draws in the same units. */
SplitColumn expected_matched_dummy(std::size_t n, std::uint64_t base_seed, std::uint64_t column,
                                   const ct::Scalar& q) {
    const ColumnDraws draws(n, base_seed, column);
    const std::vector<double> u0 = without_mean(draws.a);
    const double length_u0 = std::sqrt(dot(u0, u0));
    std::vector<double> w = without_mean(draws.b);
    const double along_u0 = dot(u0, w) / (length_u0 * length_u0);
    for (std::size_t i = 0; i < n; ++i) { w[i] -= along_u0 * u0[i]; }
    const double length_w = std::sqrt(dot(w, w));

    const double kappa = std::min(1.0, std::abs(q));
    const double major = std::sqrt(0.5 * (1.0 + kappa)) / length_u0;
    const double minor = kappa < 1.0 ? std::sqrt(0.5 * (1.0 - kappa)) / length_w : 0.0;
    const ct::Scalar h = half_phase(q);
    SplitColumn dummy{ct::VectorXcd(static_cast<Eigen::Index>(n)),
                      h * ct::Scalar(major * mean_of(draws.a), minor * mean_of(draws.b))};
    for (std::size_t i = 0; i < n; ++i) {
        dummy.centered(static_cast<Eigen::Index>(i)) = h * ct::Scalar(major * u0[i], minor * w[i]);
    }
    return dummy;
}

/** @brief Returns the proper complex Gaussian dummy (a + i b) / sqrt(2) of the same draws. */
SplitColumn expected_proper_dummy(std::size_t n, std::uint64_t base_seed, std::uint64_t column) {
    const ColumnDraws draws(n, base_seed, column);
    ct::VectorXcd dummy(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        dummy(static_cast<Eigen::Index>(i)) = ct::Scalar(draws.a[i], draws.b[i]) / std::sqrt(2.0);
    }
    return split(dummy);
}

/** @brief Returns the largest modulus of the difference of two columns. */
double largest_difference(const ct::VectorXcd& x, const ct::VectorXcd& y) {
    return (x - y).cwiseAbs().maxCoeff();
}

/** @brief True when two matrices hold the same bits. */
bool same_bits(const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
}

/** @brief True when every entry is finite, in both parts. */
bool all_finite(const ct::MatrixXcd& A) {
    for (Eigen::Index j = 0; j < A.cols(); ++j) {
        for (Eigen::Index i = 0; i < A.rows(); ++i) {
            if (!fpc::isfinite(A(i, j))) { return false; }
        }
    }
    return true;
}

/** @brief True when every imaginary part is zero. */
bool exactly_real(const ct::MatrixXcd& A) { return (A.imag().array() == 0.0).all(); }

/** @brief True when every real part is zero. */
bool exactly_imaginary(const ct::MatrixXcd& A) { return (A.real().array() == 0.0).all(); }

/** @brief Returns a quotient as text. */
std::string text_of(const ct::Scalar& q) {
    return "(" + std::to_string(q.real()) + ", " + std::to_string(q.imag()) + ")";
}

// ------------------------------------------------------------------------------------------------
// Columns of known kinds
// ------------------------------------------------------------------------------------------------

/** @brief The kind of a column: real, imaginary, real times a phase, proper, or in between. */
enum class Kind { REAL, IMAGINARY, ROTATED, PROPER, BETWEEN };

/** @brief Returns a random column of the given kind. */
ct::VectorXcd random_column(Kind kind, Eigen::Index n, std::mt19937_64& gen) {
    rnd::Normal normal;
    const double phase = rnd::uniform_real(gen, 0.0, 6.0);
    ct::VectorXcd x(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double re = normal(gen);
        const double im = normal(gen);
        switch (kind) {
            case Kind::REAL: x(i) = {re, 0.0}; break;
            case Kind::IMAGINARY: x(i) = {0.0, im}; break;
            case Kind::ROTATED: x(i) = re * std::polar(1.0, phase); break;
            case Kind::PROPER: x(i) = {re, im}; break;
            case Kind::BETWEEN: x(i) = ct::Scalar(re, 0.4 * im) * std::polar(1.0, phase); break;
        }
    }
    return x;
}

/** @brief A design with one column per kind of the list, and a complex response of noise. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
};
Data data_of_kinds(Eigen::Index n, const std::vector<Kind>& kinds, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    Data d{ct::MatrixXcd(n, static_cast<Eigen::Index>(kinds.size())), random_column(Kind::PROPER, n, gen)};
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        d.X.col(j) = random_column(kinds[static_cast<std::size_t>(j)], n, gen);
    }
    return d;
}

/** @brief The five kinds, each at least twice, in an order without a period. */
const std::vector<Kind> every_kind = {Kind::REAL, Kind::PROPER, Kind::BETWEEN, Kind::IMAGINARY, Kind::ROTATED,
                                      Kind::PROPER, Kind::REAL, Kind::ROTATED, Kind::BETWEEN, Kind::IMAGINARY,
                                      Kind::BETWEEN};

// ------------------------------------------------------------------------------------------------
// Refusals and teams
// ------------------------------------------------------------------------------------------------

/** @brief Expects @p call to throw exactly an Error with the text @p expected. */
template <class Error, class Call>
void expect_refusal(Call&& call, const std::string& expected) {
    try {
        call();
        ADD_FAILURE() << "accepted, where this text is expected: " << expected;
    } catch (const std::exception& e) {
        EXPECT_EQ(std::string(e.what()), expected);
        EXPECT_EQ(typeid(e), typeid(Error)) << e.what();
    }
}

/** @brief Returns the size of a team that asks for two threads: 2 where the runtime gives them, else 1. */
int size_of_a_team_of_two() {
    int team = 1;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    return team;
}

/** @brief Returns the largest team that the regions of the library ran on while @p run was executed. */
template <class Run>
int largest_team_during(Run&& run) {
    omp_utils::team_probe::enable(true);
    omp_utils::team_probe::reset();
    run();
    const int team = omp_utils::team_probe::max_team();
    omp_utils::team_probe::enable(false);
    omp_utils::team_probe::reset();
    return team;
}

// ------------------------------------------------------------------------------------------------
// The names of the circular uniform
// ------------------------------------------------------------------------------------------------

template <class T>
concept HasTheTypeCircularUniform = requires { T::Type::COMPLEX_CIRCULAR_UNIFORM; };

template <class T>
concept CreatesTheCircularUniform = requires { T::complex_circular_uniform(); };

/** @brief A type with both names: the two concepts find them where they are. */
struct WithACircularUniform {
    enum class Type { COMPLEX_CIRCULAR_UNIFORM };
    static WithACircularUniform complex_circular_uniform() { return {}; }
};

}  // namespace

// ------------------------------------------------------------------------------------------------
// The two types
// ------------------------------------------------------------------------------------------------

/** @brief A default distribution is MATCHED, and so is the one in a default control of the plain selector and of
 *  T-Rex+DA. Each named constructor gives its type. */
TEST(MatchedDummyTypes, MatchedIsTheDefault) {
    EXPECT_EQ(dg::DummyDistribution{}.get_type(), DummyType::MATCHED);
    EXPECT_EQ(dg::DummyDistribution{}.type, DummyType::MATCHED);
    EXPECT_EQ(tc::CTRexControl{}.dummy_distribution.get_type(), DummyType::MATCHED);
    EXPECT_EQ(da::CTRexDAControl{}.dummy_distribution.get_type(), DummyType::MATCHED);
    EXPECT_EQ(dg::DummyDistribution::matched().get_type(), DummyType::MATCHED);
    EXPECT_EQ(dg::DummyDistribution::complex_gaussian().get_type(), DummyType::COMPLEX_GAUSSIAN);
    EXPECT_EQ(dg::DummyDistribution(DummyType::COMPLEX_GAUSSIAN).get_type(), DummyType::COMPLEX_GAUSSIAN);
    EXPECT_NE(DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN);
}

/** @brief Neither the type nor the named constructor of the circular uniform exists, and the distribution holds
 *  its type alone. */
TEST(MatchedDummyTypes, TheCircularUniformIsGone) {
    EXPECT_TRUE(HasTheTypeCircularUniform<WithACircularUniform>);
    EXPECT_TRUE(CreatesTheCircularUniform<WithACircularUniform>);
    EXPECT_FALSE(HasTheTypeCircularUniform<dg::DummyDistribution>);
    EXPECT_FALSE(CreatesTheCircularUniform<dg::DummyDistribution>);
    EXPECT_EQ(sizeof(dg::DummyDistribution), sizeof(DummyType));
}

// ------------------------------------------------------------------------------------------------
// The circularity quotient of a column
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief Returns the quotient that the library gives a single column. */
ct::Scalar library_quotient(const ct::VectorXcd& x) {
    const ct::MatrixXcd X = x;
    const ct::VectorXcd quotients = dn::circularity_quotients(X);
    EXPECT_EQ(quotients.size(), 1);
    return quotients(0);
}

/** @brief Returns the column of the given entries. */
ct::VectorXcd column_of(const std::vector<ct::Scalar>& entries) {
    ct::VectorXcd x(static_cast<Eigen::Index>(entries.size()));
    for (Eigen::Index i = 0; i < x.size(); ++i) { x(i) = entries[static_cast<std::size_t>(i)]; }
    return x;
}

}  // namespace

/** @brief A real column has the quotient 1 and an imaginary one the quotient -1, both exactly and with a mean. */
TEST(CircularityQuotient, ARealColumnGivesOneAndAnImaginaryOneMinusOne) {
    std::mt19937_64 gen(21);
    for (const Eigen::Index n : {2, 3, 40, 41}) {
        for (int repeat = 0; repeat < 10; ++repeat) {
            const ct::VectorXcd real = random_column(Kind::REAL, n, gen).array() + ct::Scalar(0.7, 0.0);
            const ct::VectorXcd imaginary = random_column(Kind::IMAGINARY, n, gen).array() + ct::Scalar(0.0, -0.7);
            EXPECT_EQ(library_quotient(real), ct::Scalar(1.0, 0.0)) << "n = " << n;
            EXPECT_EQ(library_quotient(imaginary), ct::Scalar(-1.0, 0.0)) << "n = " << n;
        }
    }
}

/** @brief A real column times exp(i phi) has the quotient exp(2 i phi). Rounding lifts the modulus of the three
 *  sums above 1, the more the longer the column is, and the function sets it back: 1,000 rows show that. */
TEST(CircularityQuotient, APhaseTurnsTheQuotientByTwiceItsAngle) {
    std::mt19937_64 gen(22);
    for (const Eigen::Index n : {40, 41, 1000}) {
        for (int k = 0; k < 60; ++k) {
            const double phase = -3.1 + 0.105 * k;
            const ct::Scalar q = library_quotient(random_column(Kind::REAL, n, gen) * std::polar(1.0, phase));
            EXPECT_LT(std::abs(q - std::polar(1.0, 2.0 * phase)), 1e-12) << "phase " << phase;
            EXPECT_LE(std::abs(q), 1.0 + 4.0 * ct::epsilon) << "phase " << phase;
        }
    }
}

/** @brief Columns of small integers with a known quotient, of even and odd length, with both signs of either part.
 *  The mean of the last three is not zero. */
TEST(CircularityQuotient, HandMadeColumnsHaveTheirKnownQuotient) {
    const ct::Scalar i(0.0, 1.0);
    const std::vector<std::pair<std::vector<ct::Scalar>, ct::Scalar>> cases = {
        {{2.0 + i, -2.0 + i, 2.0 - i, -2.0 - i}, {0.6, 0.0}},           // A = 16, B = 4, C = 0
        {{1.0 + 2.0 * i, -1.0 + 2.0 * i, 1.0 - 2.0 * i, -1.0 - 2.0 * i}, {-0.6, 0.0}},
        {{1.0 + i, -1.0 + i, 1.0 - i, -1.0 - i}, {0.0, 0.0}},           // proper, and not constant
        {{1.0 + i, 0.0, -1.0 - i}, {0.0, 1.0}},                         // A = B = C
        {{1.0 - i, 0.0, -1.0 + i}, {0.0, -1.0}},
        {{3.0 + i, -2.0 * i, -3.0 + i}, {0.5, 0.0}},                    // A = 18, B = 6, C = 0
        {{5.0 + 4.0 * i, 6.0 + 2.0 * i, 4.0 + 3.0 * i}, {0.0, -0.5}},   // A = 2, B = 2, C = -1
        {{5.0 + 2.0 * i, 6.0 + 4.0 * i, 4.0 + 3.0 * i}, {0.0, 0.5}},    // the imaginary parts in another order
        {{5.0 - 4.0 * i, 6.0 - 2.0 * i, 4.0 - 3.0 * i}, {0.0, 0.5}}};   // the conjugate of the first of them
    for (std::size_t c = 0; c < cases.size(); ++c) {
        const auto& [entries, expected] = cases[c];
        EXPECT_LT(std::abs(library_quotient(column_of(entries)) - expected), 1e-15) << "case " << c;
    }
}

/** @brief A constant, a zero and a nearly constant column have no pattern and the quotient 0, by the relative test
 *  of validate_X() under centering. Just above its bound a real column has the quotient 1 again. */
TEST(CircularityQuotient, AConstantColumnHasTheQuotientZero) {
    const ct::Scalar zero(0.0, 0.0);
    for (const Eigen::Index n : {1, 2, 40, 41}) {
        EXPECT_EQ(library_quotient(ct::VectorXcd::Zero(n)), zero) << "n = " << n;
        for (const ct::Scalar value : {ct::Scalar(1.0, 0.0), ct::Scalar(0.3, -2.0), ct::Scalar(0.0, 1e-3),
                                       ct::Scalar(0.1e6, 0.7e6)}) {
            EXPECT_EQ(library_quotient(ct::VectorXcd::Constant(n, value)), zero) << "n = " << n;
        }
    }
    // 1 plus and minus t in turn: the centered norm is t times the raw norm. The scale of the column is free.
    for (const Eigen::Index n : {40, 42}) {
        for (const double scale : {1.0, 1e3, 1e-3}) {
            for (const bool constant : {true, false}) {
                const double t = dn::constant_column_ratio * (constant ? 0.5 : 2.0);
                ct::MatrixXcd X(n, 1);
                for (Eigen::Index i = 0; i < n; ++i) { X(i, 0) = scale * (1.0 + (i % 2 == 0 ? t : -t)); }
                EXPECT_EQ(library_quotient(X.col(0)), constant ? zero : ct::Scalar(1.0, 0.0)) << "scale " << scale;
                if (constant) {
                    EXPECT_THROW((void)dn::validate_X(X, /*center=*/true), std::invalid_argument);
                } else {
                    EXPECT_NO_THROW((void)dn::validate_X(X, /*center=*/true));
                }
            }
        }
    }
}

/** @brief A constant that is added and a real factor leave the quotient. A complex factor z turns it as z does. */
TEST(CircularityQuotient, AShiftAndAScaleDoNotMoveIt) {
    std::mt19937_64 gen(23);
    for (const Eigen::Index n : {40, 41}) {
        for (const Kind kind : every_kind) {
            const ct::VectorXcd x = random_column(kind, n, gen);
            const ct::Scalar q = quotient_of(x);
            EXPECT_LT(std::abs(library_quotient(x) - q), 1e-12);
            EXPECT_LT(std::abs(library_quotient(x.array() + ct::Scalar(3.0, -2.0)) - q), 1e-12);
            for (const double factor : {-1.0, 2.5, 1e-3, 1e150, 1e-150}) {
                EXPECT_LT(std::abs(library_quotient(factor * x) - q), 1e-12) << "factor " << factor;
            }
            const ct::Scalar z(1.2, -0.5);
            EXPECT_LT(std::abs(library_quotient(z * x) - q * z * z / std::norm(z)), 1e-12);
        }
    }
}

/** @brief Every row and every column counts, for odd and even n: column r is real but for one imaginary part in
 *  row r, of either sign, and a small one counts as well. Views of a matrix give the quotients of their columns,
 *  and X keeps its bits. */
TEST(CircularityQuotient, EveryRowAndEveryColumnCounts) {
    std::mt19937_64 gen(24);
    for (const Eigen::Index n : {6, 7}) {
        ct::MatrixXcd base(n, n);
        for (Eigen::Index j = 0; j < n; ++j) {
            base.col(j) = random_column(Kind::REAL, n, gen);
            base(j, j) += 4.0;  // far above the mean, so the quotient takes the sign of the imaginary part
        }
        for (const double part : {0.5, -0.5, 1e-6, -1e-6}) {
            ct::MatrixXcd X = base;
            for (Eigen::Index r = 0; r < n; ++r) { X(r, r) += ct::Scalar(0.0, part); }
            const ct::MatrixXcd before = X;
            const ct::VectorXcd quotients = dn::circularity_quotients(X);
            ASSERT_EQ(quotients.size(), n);
            for (Eigen::Index r = 0; r < n; ++r) {
                EXPECT_LT(std::abs(quotients(r) - quotient_of(X.col(r))), 1e-12) << "row " << r << " of " << n;
                EXPECT_GT(quotients(r).imag() / part, 0.05) << "row " << r << " of " << n;
            }
            const ct::VectorXcd of_a_view = dn::circularity_quotients(X.middleCols(2, 3));
            EXPECT_TRUE(same_bits(of_a_view, quotients.segment(2, 3)));
            const ct::VectorXcd of_fewer_rows = dn::circularity_quotients(X.topRows(n - 1));
            EXPECT_LT(std::abs(of_fewer_rows(n - 1) - ct::Scalar(1.0, 0.0)), 1e-15);
            EXPECT_TRUE(same_bits(X, before));
        }
    }
}

/** @brief The quotients have the same bits for every thread budget, on a matrix above the parallel work threshold,
 *  and X keeps its bits. */
TEST(CircularityQuotient, TheThreadBudgetDoesNotChangeABit) {
    constexpr Eigen::Index n = 1001, p = 1000;
    ASSERT_GE(static_cast<double>(n * p), omp_utils::parallel_work_threshold);
    std::mt19937_64 gen(25);
    ct::MatrixXcd X(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double re = rnd::uniform01(gen);
            X(i, j) = {re, 0.25 * re + rnd::uniform01(gen)};
        }
    }
    const ct::MatrixXcd before = X;
    const ct::VectorXcd one_thread = dn::circularity_quotients(X, 1);
    for (const Eigen::Index j : {Eigen::Index{0}, p - 1}) {
        EXPECT_LT(std::abs(one_thread(j) - quotient_of(X.col(j))), 1e-12) << "column " << j;
    }
    for (const int budget : {2, 3, 4}) {
        EXPECT_TRUE(same_bits(dn::circularity_quotients(X, budget), one_thread)) << budget << " threads";
    }
    EXPECT_TRUE(same_bits(dn::circularity_quotients(X), one_thread)) << "the budget of the library";
    EXPECT_TRUE(same_bits(X, before));
}

/** @brief The column pass of the quotients forms the team of its budget, above the work threshold and not below. */
TEST(CircularityQuotient, ThePassFollowsItsBudget) {
    ct::MatrixXcd X(1001, 1000);
    dg::generate_dummies(X, 1001, 1000, 83);
    EXPECT_EQ(largest_team_during([&] { (void)dn::circularity_quotients(X); }), 1);
    EXPECT_EQ(largest_team_during([&] { (void)dn::circularity_quotients(X, 2); }), size_of_a_team_of_two());
    const ct::MatrixXcd small = X.leftCols(100);
    EXPECT_EQ(largest_team_during([&] { (void)dn::circularity_quotients(small, 2); }), 1);
}

/** @brief A column that is nearly real or nearly imaginary keeps its own quotient, close to the ends as well. */
TEST(CircularityQuotient, ANearlyRealColumnIsNotARealOne) {
    // Rows (1, t), (-1, t), (1, -t), (-1, -t), and the same times i: A = 4, B = 4 t^2, C = 0
    for (const double t : {1e-1, 1e-2, 1e-3}) {
        const double modulus = (1.0 - t * t) / (1.0 + t * t);
        ct::MatrixXcd X(4, 2);
        X << ct::Scalar(1.0, t), ct::Scalar(-t, 1.0), ct::Scalar(-1.0, t), ct::Scalar(-t, -1.0),
            ct::Scalar(1.0, -t), ct::Scalar(t, 1.0), ct::Scalar(-1.0, -t), ct::Scalar(t, -1.0);
        const ct::VectorXcd quotients = dn::circularity_quotients(X);
        EXPECT_LT(std::abs(quotients(0) - modulus), 1e-14) << "t = " << t;
        EXPECT_LT(std::abs(quotients(1) + modulus), 1e-14) << "t = " << t;
    }
}

// ------------------------------------------------------------------------------------------------
// The generator of the matched dummies
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief Returns p matched dummies of the library. */
ct::MatrixXcd library_dummies(std::size_t n, std::size_t p, std::uint64_t base_seed, const ct::VectorXcd& quotients,
                              std::size_t col_offset = 0, int n_threads = 1) {
    ct::MatrixXcd D(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(p));
    dg::generate_matched_dummies(D, n, p, base_seed, quotients, col_offset, n_threads);
    return D;
}

/** @brief Quotients whose modulus is known without a rounding error or lies well below 1: the ends, their neighbours
 *  within 1e-15, and moduli in between with phases in every quadrant. */
ct::VectorXcd quotients_below_one() {
    std::vector<ct::Scalar> list = {{0.0, 0.0}, {1.0, 0.0},  {-1.0, 0.0}, {0.0, 1.0},
                                    {0.0, -1.0}, {0.6, 0.0}, {-0.6, 0.0}};
    const double nearly_one = 1.0 - 1e-15;
    for (const double sign : {1.0, -1.0}) {
        list.emplace_back(sign * nearly_one, 0.0);
        list.emplace_back(0.0, sign * nearly_one);
    }
    for (const double modulus : {1e-9, 0.1, 0.5, 0.9}) {
        for (const double phase : {0.4, 1.9, 3.0, -0.8, -2.2, -3.1}) { list.push_back(std::polar(modulus, phase)); }
    }
    return column_of(list);
}

/** @brief Expects column @p x minus its mean to have the norm 1 and the quotient @p q. */
void expect_matched(const ct::VectorXcd& x, const ct::Scalar& q, const std::string& where) {
    ASSERT_TRUE(all_finite(x)) << where;
    EXPECT_NEAR(split(x).centered.norm(), 1.0, 1e-12) << where;
    EXPECT_LT(std::abs(quotient_of(x) - q), 1e-12) << where;
}

}  // namespace

/** @brief A dummy minus its mean has the norm 1 and the quotient it was given, for odd and even n from 3 on. */
TEST(MatchedDummyGenerator, ADummyHasTheNormOneAndItsQuotient) {
    const ct::VectorXcd quotients = quotients_below_one();
    const auto p = static_cast<std::size_t>(quotients.size());
    for (const std::size_t n : {std::size_t{3}, std::size_t{4}, std::size_t{40}, std::size_t{41}}) {
        const ct::MatrixXcd D = library_dummies(n, p, 42, quotients);
        for (Eigen::Index j = 0; j < D.cols(); ++j) {
            expect_matched(D.col(j), quotients(j), "q = " + text_of(quotients(j)) + ", n = " + std::to_string(n));
        }
    }
}

/** @brief A quotient of the modulus 1 with a phase, also one that rounding put a little below or above 1, gives a
 *  finite dummy with that quotient. */
TEST(MatchedDummyGenerator, AModulusNextToOneGivesFiniteDummies) {
    std::vector<ct::Scalar> list;
    for (const double modulus : {1.0 - 1e-15, 1.0, 1.0 + 2.0 * ct::epsilon}) {
        for (int k = 0; k < 40; ++k) { list.push_back(modulus * std::polar(1.0, -3.1 + 0.155 * k)); }
    }
    const ct::VectorXcd quotients = column_of(list);
    ASSERT_GT(quotients.cwiseAbs().maxCoeff(), 1.0);
    for (const std::size_t n : {std::size_t{40}, std::size_t{41}}) {
        const ct::MatrixXcd D = library_dummies(n, list.size(), 43, quotients);
        for (Eigen::Index j = 0; j < D.cols(); ++j) {
            expect_matched(D.col(j), quotients(j), "column " + std::to_string(j) + ", n = " + std::to_string(n));
        }
    }
}

/** @brief Close to a negative real quotient the phase factor keeps its digits: a form of the square root that
 *  subtracts nearly equal numbers would lose half of them. */
TEST(MatchedDummyGenerator, AQuotientNextToANegativeRealOneIsHeld) {
    for (const double distance : {1e-3, 1e-6, 1e-9}) {
        for (const double sign : {1.0, -1.0}) {
            const ct::Scalar q = 0.8 * ct::Scalar(-std::cos(distance), sign * std::sin(distance));
            const ct::VectorXcd quotients = ct::VectorXcd::Constant(1, q);
            ct::MatrixXcd D(40, 5);
            dg::generate_matched_dummies(D, 40, 5, 84, quotients);
            const ct::VectorXcd held = dn::circularity_quotients(D);
            EXPECT_LT((held.array() - q).abs().maxCoeff(), 1e-14) << "distance " << sign * distance;
        }
    }
}

/** @brief The dummies of q = 1 are exactly real and those of q = -1 exactly imaginary, with every row drawn. A
 *  negative zero in the imaginary part of q is a zero. */
TEST(MatchedDummyGenerator, TheEndsAreExactlyRealAndExactlyImaginary) {
    const ct::VectorXcd one = column_of({{1.0, 0.0}}), minus_one = column_of({{-1.0, 0.0}});
    for (const std::size_t n : {std::size_t{3}, std::size_t{40}, std::size_t{41}}) {
        const ct::MatrixXcd real = library_dummies(n, 12, 44, one);
        EXPECT_TRUE(exactly_real(real)) << "n = " << n;
        EXPECT_GT(real.real().cwiseAbs().minCoeff(), 0.0) << "n = " << n;
        const ct::MatrixXcd imaginary = library_dummies(n, 12, 44, minus_one);
        EXPECT_TRUE(exactly_imaginary(imaginary)) << "n = " << n;
        EXPECT_GT(imaginary.imag().cwiseAbs().minCoeff(), 0.0) << "n = " << n;

        const ct::MatrixXcd real_again = library_dummies(n, 12, 44, column_of({{1.0, -0.0}}));
        const ct::MatrixXcd imaginary_again = library_dummies(n, 12, 44, column_of({{-1.0, -0.0}}));
        EXPECT_TRUE((real_again.array() == real.array()).all()) << "n = " << n;
        EXPECT_TRUE((imaginary_again.array() == imaginary.array()).all()) << "n = " << n;
    }
}

/** @brief The whole column, its mean included, is the formula on the normal pairs of the engine of the column: the
 *  first values of the pairs give u, the second ones v. The seed is 64 bits wide, the offset moves the engine. */
TEST(MatchedDummyGenerator, ADummyIsTheFormulaOnTheDrawsOfItsEngine) {
    const ct::VectorXcd quotients = quotients_below_one();
    const auto p = static_cast<std::size_t>(quotients.size());
    for (const std::size_t n : {std::size_t{3}, std::size_t{4}, std::size_t{40}, std::size_t{41}}) {
        for (const std::uint64_t base_seed : {std::uint64_t{42}, (std::uint64_t{1} << 40) + 42}) {
            for (const std::size_t offset : {std::size_t{0}, std::size_t{9}}) {
                const ct::MatrixXcd D = library_dummies(n, p, base_seed, quotients, offset);
                for (std::size_t j = 0; j < p; ++j) {
                    const ct::Scalar q = quotients(static_cast<Eigen::Index>((offset + j) % p));
                    const ct::VectorXcd expected =
                        expected_matched_dummy(n, base_seed, offset + j, q).with_share(1.0);
                    const double size = std::max(1.0, expected.cwiseAbs().maxCoeff());
                    EXPECT_LT(largest_difference(D.col(static_cast<Eigen::Index>(j)), expected), 1e-12 * size)
                        << "q = " << text_of(q) << ", n = " << n << ", column " << offset + j;
                }
            }
        }
    }
}

/** @brief Blocks that grow under one base with the column offset give the one-shot matrix, bit for bit. The
 *  quotient of a dummy follows its global index, also where a block starts inside a round of the quotients. */
TEST(MatchedDummyGenerator, GrowthGivesTheOneShotMatrix) {
    constexpr std::size_t n = 41, p = 13;
    const ct::VectorXcd quotients = column_of({{1.0, 0.0}, {0.0, 0.0}, {-0.3, 0.4}, {-1.0, 0.0}, {0.2, -0.7}});
    const ct::MatrixXcd whole = library_dummies(n, p, 4711, quotients);
    for (Eigen::Index j = 0; j < whole.cols(); ++j) {
        expect_matched(whole.col(j), quotients(j % quotients.size()), "column " + std::to_string(j));
    }
    for (const std::size_t first : {std::size_t{1}, std::size_t{5}, std::size_t{7}, std::size_t{12}}) {
        ct::MatrixXcd grown(whole.rows(), whole.cols());
        grown << library_dummies(n, first, 4711, quotients), library_dummies(n, p - first, 4711, quotients, first);
        EXPECT_TRUE(same_bits(grown, whole)) << "the first block has " << first << " columns";

        // A view of a larger matrix is filled as well, and nothing beside it is written
        ct::MatrixXcd wide = ct::MatrixXcd::Zero(whole.rows(), whole.cols());
        auto right = wide.rightCols(static_cast<Eigen::Index>(p - first));
        dg::generate_matched_dummies(right, n, p - first, 4711, quotients, first);
        const auto rest = static_cast<Eigen::Index>(p - first);
        EXPECT_LT((wide.rightCols(rest) - whole.rightCols(rest)).cwiseAbs().maxCoeff(), 1e-14);
        EXPECT_EQ(wide.leftCols(static_cast<Eigen::Index>(first)).cwiseAbs().maxCoeff(), 0.0);
    }
}

/** @brief The dummies have the same bits for every thread budget. The loop forms its team from the work that the
 *  proper generator counts, and stays on one thread by default and below the threshold. */
TEST(MatchedDummyGenerator, TheThreadBudgetDoesNotChangeABit) {
    constexpr std::size_t n = 151, p = 40, small_n = 25, small_p = 20;
    ASSERT_GE(dg::seeded_loop_work(p, 2 * n, dg::seed_seq_engine_work), omp_utils::parallel_work_threshold);
    ASSERT_LT(dg::seeded_loop_work(p, n, 0.0), omp_utils::parallel_work_threshold);
    ASSERT_LT(dg::seeded_loop_work(small_p, 2 * small_n, dg::seed_seq_engine_work),
              omp_utils::parallel_work_threshold);
    const ct::VectorXcd quotients = quotients_below_one();
    const ct::MatrixXcd one_thread = library_dummies(n, p, 45, quotients);
    for (const int budget : {2, 3, 4}) {
        EXPECT_TRUE(same_bits(library_dummies(n, p, 45, quotients, 0, budget), one_thread)) << budget << " threads";
    }

    ct::MatrixXcd D(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(p));
    EXPECT_EQ(largest_team_during([&] { dg::generate_matched_dummies(D, n, p, 45, quotients); }), 1);
    EXPECT_TRUE(same_bits(D, one_thread));
    EXPECT_EQ(largest_team_during([&] { (void)library_dummies(n, p, 45, quotients, 0, 2); }), size_of_a_team_of_two());
    EXPECT_EQ(largest_team_during([&] { (void)library_dummies(small_n, small_p, 45, quotients, 0, 2); }), 1);
}

/** @brief With one or two rows no orthonormal centered pair exists: the dummies are the proper ones, bit for bit. */
TEST(MatchedDummyGenerator, FewerThanThreeRowsGiveTheProperDummies) {
    const ct::VectorXcd quotients = quotients_below_one();
    for (const std::size_t n : {std::size_t{1}, std::size_t{2}}) {
        for (const std::size_t offset : {std::size_t{0}, std::size_t{6}}) {
            ct::MatrixXcd proper(static_cast<Eigen::Index>(n), 15);
            dg::generate_dummies(proper, n, 15, 46, dg::DummyDistribution::complex_gaussian(), offset);
            EXPECT_TRUE(same_bits(library_dummies(n, 15, 46, quotients, offset), proper)) << "n = " << n;
        }
    }
}

/** @brief generate_dummies() has no quotients: it refuses MATCHED by name and as the default distribution, and a
 *  value outside the enumeration with a text of its own. */
TEST(MatchedDummyGenerator, TheGeneratorWithoutQuotientsRefusesMatched) {
    const std::string matched_text =
        "generate_dummies: MATCHED dummies need the circularity quotients of the columns they stand for. "
        "Call generate_matched_dummies().";
    ct::MatrixXcd D = ct::MatrixXcd::Zero(10, 4);
    expect_refusal<std::invalid_argument>(
        [&] { dg::generate_dummies(D, 10, 4, 47, dg::DummyDistribution::matched()); }, matched_text);
    expect_refusal<std::invalid_argument>(
        [&] { dg::generate_dummies(D, 10, 4, 47, dg::DummyDistribution{}, /*col_offset=*/3, /*n_threads=*/2); },
        matched_text);
    expect_refusal<std::invalid_argument>(
        [&] { dg::generate_dummies(D, 10, 4, 47, dg::DummyDistribution(static_cast<DummyType>(99))); },
        "generate_dummies: unknown dummy distribution.");
}

/** @brief generate_matched_dummies() refuses an empty vector of quotients before it writes D, for every n and
 *  also when no column is asked for. */
TEST(MatchedDummyGenerator, AnEmptyVectorOfQuotientsIsRefused) {
    const std::string text =
        "generate_matched_dummies: quotients is empty. It needs one circularity quotient per column of X.";
    const ct::VectorXcd none(0);
    for (const std::size_t n : {std::size_t{2}, std::size_t{10}}) {
        const ct::MatrixXcd before = ct::MatrixXcd::Constant(static_cast<Eigen::Index>(n), 4, ct::Scalar(7.0, -3.0));
        ct::MatrixXcd D = before;
        expect_refusal<std::invalid_argument>([&] { dg::generate_matched_dummies(D, n, 4, 47, none); }, text);
        expect_refusal<std::invalid_argument>(
            [&] { dg::generate_matched_dummies(D, n, 0, 47, none, /*col_offset=*/3, /*n_threads=*/2); }, text);
        EXPECT_TRUE(same_bits(D, before));
    }
}

/** @brief generate_dummies() draws the proper complex Gaussian by default, with the bits of its name and the
 *  values (a + i b) / sqrt(2) of the normal pairs. */
TEST(MatchedDummyGenerator, TheGeneratorWithoutQuotientsDrawsTheProperGaussianByDefault) {
    constexpr std::size_t n = 41, p = 9, offset = 4;
    ct::MatrixXcd by_default(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(p)), named = by_default;
    dg::generate_dummies(by_default, n, p, 48);
    dg::generate_dummies(named, n, p, 48, dg::DummyDistribution::complex_gaussian());
    EXPECT_TRUE(same_bits(by_default, named));
    dg::generate_dummies(named, n, p, 48, dg::DummyDistribution::complex_gaussian(), offset);
    for (std::size_t j = 0; j < p; ++j) {
        const auto column = static_cast<Eigen::Index>(j);
        EXPECT_LT(largest_difference(by_default.col(column), expected_proper_dummy(n, 48, j).with_share(1.0)), 1e-14);
        EXPECT_LT(largest_difference(named.col(column), expected_proper_dummy(n, 48, offset + j).with_share(1.0)),
                  1e-14);
    }
}

// ------------------------------------------------------------------------------------------------
// The dummy blocks of a selector
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief A selector that shows its dummy blocks, their base seeds and the quotients it keeps. */
template <class Selector>
class DummyProbe : public Selector {
public:
    using Selector::Selector;
    using Selector::build_design;
    using Selector::derive_block_seed64;

    const std::vector<ct::MatrixXcd>& dummy_blocks() const { return this->runner_->get_dummy_blocks(); }
    const ct::VectorXcd& dummy_quotients() const { return this->dummy_quotients_; }
};

/** @brief What a selector holds after two L iterations. */
struct BuiltBlocks {
    ct::MatrixXcd X;                    // the working design, which the selector and its solvers see
    std::vector<ct::MatrixXcd> blocks;  // one block of dummies per experiment
    std::vector<std::uint64_t> seeds;   // the base seed of each block
    ct::VectorXcd quotients;
};

/** @brief The numbers of dummies of the two L iterations. They are no multiples of p, so the global index of an
 *  appended dummy and its index in the appended block stand for different columns. */
Eigen::Index dummies_of_the_first_iteration(Eigen::Index p) { return p + 3; }
Eigen::Index dummies_of_the_second_iteration(Eigen::Index p) { return 2 * p + 5; }

/** @brief Builds a selector on a copy of the data and returns its blocks after two L iterations. */
template <class Selector = tc::CTRexSelector, class Control>
BuiltBlocks built_blocks(Data d, const Control& control) {
    const lg::ScopedWarningsOff quiet(true);
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    DummyProbe<Selector> probe(X_map, y_map, control);
    probe.build_design(dummies_of_the_first_iteration(d.X.cols()), /*lloop_iteration=*/1);
    probe.build_design(dummies_of_the_second_iteration(d.X.cols()), /*lloop_iteration=*/2);
    BuiltBlocks built{d.X, probe.dummy_blocks(), {}, probe.dummy_quotients()};
    const std::size_t tag = control.lloop_strategy == tc::LLoopStrategy::HCONCAT ? 0 : 2;
    for (std::size_t k = 0; k < built.blocks.size(); ++k) { built.seeds.push_back(probe.derive_block_seed64(k, tag)); }
    return built;
}

/** @brief Returns a default control for two experiments: it does not name the distribution of the dummies. */
template <class Control = tc::CTRexControl>
Control small_control(bool center) {
    Control control = fx::quiet_control<Control>(0.2, 7);
    control.K = 2;
    control.center = center;
    return control;
}

/** @brief Calls @p test with the control in the three scaling modes and the three L-loop strategies. */
template <class Control, class Test>
void for_every_setting(Control control, Test&& test) {
    for (const auto& [mode, mode_name] : {std::pair{dn::ScalingMode::L2, "L2"},
                                          std::pair{dn::ScalingMode::ZSCORE, "ZSCORE"},
                                          std::pair{dn::ScalingMode::NONE, "NONE"}}) {
        for (const auto& [strategy, strategy_name] : {std::pair{tc::LLoopStrategy::STANDARD, "STANDARD"},
                                                      std::pair{tc::LLoopStrategy::SKIPL, "SKIPL"},
                                                      std::pair{tc::LLoopStrategy::HCONCAT, "HCONCAT"}}) {
            SCOPED_TRACE(std::string(mode_name) + ", " + strategy_name + (control.center ? ", center" : ", no center"));
            control.scaling_mode = mode;
            control.lloop_strategy = strategy;
            test(control);
        }
    }
}

/** @brief Returns the norm of a dummy: the one of a working column, and 1 where the caller scales X. */
double norm_of_a_dummy(const tc::CTRexControl& control, Eigen::Index n) {
    return control.scaling_mode == dn::ScalingMode::ZSCORE ? std::sqrt(static_cast<double>(n - 1)) : 1.0;
}

/** @brief Expects the blocks to have the size of the second L iteration. */
void expect_the_size_of_the_blocks(const BuiltBlocks& built, const tc::CTRexControl& control) {
    ASSERT_EQ(built.blocks.size(), control.K);
    for (const ct::MatrixXcd& block : built.blocks) {
        ASSERT_EQ(block.rows(), built.X.rows());
        ASSERT_EQ(block.cols(), dummies_of_the_second_iteration(built.X.cols()));
        ASSERT_TRUE(all_finite(block));
    }
}

/** @brief Expects every dummy l, minus its mean, to have the quotient of column l mod p of the working X. A dummy has
 *  the norm of the scaling mode, and the mean 0 under center. */
void expect_the_quotients_of_the_columns(const BuiltBlocks& built, const tc::CTRexControl& control) {
    ASSERT_NO_FATAL_FAILURE(expect_the_size_of_the_blocks(built, control));
    const double norm = norm_of_a_dummy(control, built.X.rows());
    for (const ct::MatrixXcd& block : built.blocks) {
        for (Eigen::Index l = 0; l < block.cols(); ++l) {
            const ct::Scalar expected = quotient_of(built.X.col(l % built.X.cols()));
            EXPECT_LT(std::abs(quotient_of(block.col(l)) - expected), 1e-10) << "dummy " << l;
            EXPECT_NEAR(block.col(l).norm(), norm, 1e-12 * norm) << "dummy " << l;
            if (control.center) { EXPECT_LT(std::abs(split(block.col(l)).mean), 1e-13 * norm) << "dummy " << l; }
        }
    }
}

/** @brief Expects dummy l of block k to be @p expected_dummy(seed of block k, l), with the share min(1, largest
 *  relative column mean of the working X) of its mean, 0 under center, and scaled to the norm of the mode. */
template <class ExpectedDummy>
void expect_the_draws(const BuiltBlocks& built, const tc::CTRexControl& control, ExpectedDummy&& expected_dummy) {
    ASSERT_NO_FATAL_FAILURE(expect_the_size_of_the_blocks(built, control));
    const Eigen::Index n = built.X.rows();
    const double norm = norm_of_a_dummy(control, n);
    double share = 0.0;
    for (Eigen::Index j = 0; j < built.X.cols() && !control.center; ++j) {
        const double sum = std::abs(split(built.X.col(j)).mean) * static_cast<double>(n);
        share = std::max(share, std::min(1.0, sum / built.X.col(j).norm()));
    }
    for (std::size_t k = 0; k < built.blocks.size(); ++k) {
        for (Eigen::Index l = 0; l < built.blocks[k].cols(); ++l) {
            ct::VectorXcd expected = expected_dummy(built.seeds[k], l).with_share(share);
            expected *= norm / expected.norm();
            EXPECT_LT(largest_difference(built.blocks[k].col(l), expected), 1e-10 * norm)
                << "dummy " << l << " of block " << k << ", share " << share;
        }
    }
}

/** @brief Returns the data with the given share of each column mean of X. */
Data with_share_of_the_means(Data d, double share) {
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) { d.X.col(j) = split(d.X.col(j)).with_share(share); }
    return d;
}

/** @brief Returns whether every block satisfies the property. */
bool holds_for_all(const std::vector<ct::MatrixXcd>& blocks, bool (*property)(const ct::MatrixXcd&)) {
    return !blocks.empty() && std::all_of(blocks.begin(), blocks.end(), property);
}

/** @brief The methods of T-Rex+DA. */
const std::vector<da::DAMethod> da_methods = {da::DAMethod::AR1, da::DAMethod::EQUI, da::DAMethod::BT,
                                              da::DAMethod::NN, da::DAMethod::PRIOR_GROUPS};

/** @brief Returns a default control of T-Rex+DA for a method, with neighbours as the prior groups. */
da::CTRexDAControl da_control(da::DAMethod method, bool center, Eigen::Index p) {
    auto control = small_control<da::CTRexDAControl>(center);
    control.da_method = method;
    if (method == da::DAMethod::PRIOR_GROUPS) {
        control.prior_groups.emplace_back();
        for (Eigen::Index j = 0; j < p; ++j) { control.prior_groups.front().push_back(j / 3); }
    }
    return control;
}

}  // namespace

/** @brief Every dummy has the quotient of its column, l mod p, by default: in the three scaling modes and the three
 *  L-loop strategies, with the columns that HCONCAT appends, and also where the caller left X uncentered. */
TEST(MatchedDummiesOfASelector, EveryDummyHasTheQuotientOfItsColumn) {
    for (const Eigen::Index n : {40, 41}) {
        const Data d = data_of_kinds(n, every_kind, 61);
        for (const bool center : {true, false}) {
            for_every_setting(small_control(center), [&](const tc::CTRexControl& control) {
                expect_the_quotients_of_the_columns(built_blocks(d, control), control);
            });
        }
    }
}

/** @brief The dummies are the matched draws of the seed of their block and of their global index. They keep the
 *  share of their mean that the columns of X have: none under center or for centered columns, all of it for random
 *  columns, and a part for small means. */
TEST(MatchedDummiesOfASelector, TheDummiesAreTheDrawsOfTheirSeedsWithTheShareOfTheirMean) {
    // No column with a modulus next to 1 and a phase: there 1 - |q| holds no correct digit to recompute
    const std::vector<Kind> kinds = {Kind::REAL, Kind::PROPER, Kind::BETWEEN, Kind::IMAGINARY, Kind::BETWEEN,
                                     Kind::REAL, Kind::PROPER};
    const Data random = data_of_kinds(41, kinds, 62);
    const auto expect_matched_draws = [](const Data& d, const tc::CTRexControl& control) {
        const BuiltBlocks built = built_blocks(d, control);
        expect_the_draws(built, control, [&](std::uint64_t seed, Eigen::Index l) {
            return expected_matched_dummy(static_cast<std::size_t>(built.X.rows()), seed,
                                          static_cast<std::uint64_t>(l), quotient_of(built.X.col(l % built.X.cols())));
        });
    };
    for (const double share_of_the_columns : {1.0, 0.1, 0.0}) {
        SCOPED_TRACE("columns with " + std::to_string(share_of_the_columns) + " of their means");
        const Data d = with_share_of_the_means(random, share_of_the_columns);
        for_every_setting(small_control(false),
                          [&](const tc::CTRexControl& control) { expect_matched_draws(d, control); });
    }
    for_every_setting(small_control(true),
                      [&](const tc::CTRexControl& control) { expect_matched_draws(random, control); });
}

/** @brief A real X gives exactly real dummies and an imaginary X exactly imaginary ones. The response is complex and
 *  decides nothing. */
TEST(MatchedDummiesOfASelector, ARealXGivesRealDummiesAndAnImaginaryXImaginaryOnes) {
    const Data real = data_of_kinds(41, std::vector<Kind>(7, Kind::REAL), 63);
    const Data imaginary = data_of_kinds(41, std::vector<Kind>(7, Kind::IMAGINARY), 64);
    ASSERT_GT(real.y.imag().cwiseAbs().maxCoeff(), 0.0);
    for (const bool center : {true, false}) {
        for_every_setting(small_control(center), [&](const tc::CTRexControl& control) {
            const BuiltBlocks of_real = built_blocks(real, control), of_imaginary = built_blocks(imaginary, control);
            ASSERT_NO_FATAL_FAILURE(expect_the_size_of_the_blocks(of_real, control));
            ASSERT_NO_FATAL_FAILURE(expect_the_size_of_the_blocks(of_imaginary, control));
            EXPECT_TRUE(holds_for_all(of_real.blocks, exactly_real));
            EXPECT_TRUE(holds_for_all(of_imaginary.blocks, exactly_imaginary));
        });
    }
}

/** @brief Beside each other, a real column gets a real dummy and a proper column one with both parts. */
TEST(MatchedDummiesOfASelector, EachDummyIsOfTheKindOfItsColumn) {
    const std::vector<Kind> kinds = {Kind::REAL, Kind::PROPER, Kind::PROPER, Kind::REAL, Kind::PROPER};
    const Data d = data_of_kinds(40, kinds, 65);
    for (const bool center : {true, false}) {
        for_every_setting(small_control(center), [&](const tc::CTRexControl& control) {
            const BuiltBlocks built = built_blocks(d, control);
            ASSERT_NO_FATAL_FAILURE(expect_the_size_of_the_blocks(built, control));
            for (const ct::MatrixXcd& block : built.blocks) {
                for (Eigen::Index l = 0; l < block.cols(); ++l) {
                    const bool real = kinds[static_cast<std::size_t>(l) % kinds.size()] == Kind::REAL;
                    EXPECT_EQ(exactly_real(block.col(l)), real) << "dummy " << l;
                    EXPECT_GT(block.col(l).real().cwiseAbs().maxCoeff(), 0.0) << "dummy " << l;
                }
            }
        });
    }
}

/** @brief Many real columns with a phase each: the modulus of their quotient is 1 up to rounding, and every dummy is
 *  finite and holds it. */
TEST(MatchedDummiesOfASelector, RealColumnsTimesAPhaseGiveFiniteDummies) {
    const Data d = data_of_kinds(30, std::vector<Kind>(120, Kind::ROTATED), 66);
    for (const bool center : {true, false}) {
        SCOPED_TRACE(center ? "center" : "no center");
        const tc::CTRexControl control = small_control(center);
        expect_the_quotients_of_the_columns(built_blocks(d, control), control);
    }
}

/** @brief Without center a constant column is a legitimate atom. It has no pattern, and its dummies are proper: their
 *  quotient is 0. The dummies of its neighbours follow their own columns. */
TEST(MatchedDummiesOfASelector, AConstantAtomGetsProperDummies) {
    Data d = data_of_kinds(41, {Kind::REAL, Kind::PROPER, Kind::REAL, Kind::BETWEEN}, 67);
    d.X.col(1).setConstant(ct::Scalar(0.6, -0.2));
    for_every_setting(small_control(false), [&](const tc::CTRexControl& control) {
        const BuiltBlocks built = built_blocks(d, control);
        ASSERT_NO_FATAL_FAILURE(expect_the_size_of_the_blocks(built, control));
        for (const ct::MatrixXcd& block : built.blocks) {
            for (Eigen::Index l = 0; l < block.cols(); ++l) {
                const Eigen::Index j = l % built.X.cols();
                const ct::Scalar expected = j == 1 ? ct::Scalar(0.0, 0.0) : quotient_of(built.X.col(j));
                EXPECT_LT(std::abs(quotient_of(block.col(l)) - expected), 1e-10) << "dummy " << l;
            }
        }
    });
}

/** @brief The selector keeps the quotients of its working columns for MATCHED, and forms none for COMPLEX_GAUSSIAN. */
TEST(MatchedDummiesOfASelector, TheQuotientsAreFormedForMatchedAlone) {
    const Data d = data_of_kinds(41, every_kind, 68);
    for (const bool center : {true, false}) {
        SCOPED_TRACE(center ? "center" : "no center");
        tc::CTRexControl control = small_control(center);
        const BuiltBlocks matched = built_blocks(d, control);
        ASSERT_EQ(matched.quotients.size(), d.X.cols());
        for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
            EXPECT_LT(std::abs(matched.quotients(j) - quotient_of(d.X.col(j))), 1e-12) << "column " << j;
        }
        control.dummy_distribution = dg::DummyDistribution::complex_gaussian();
        EXPECT_EQ(built_blocks(d, control).quotients.size(), 0);
    }
}

/** @brief The blocks have the same bits for every thread budget of the selector, above the parallel work threshold. */
TEST(MatchedDummiesOfASelector, TheThreadBudgetDoesNotChangeABit) {
    std::vector<Kind> kinds;
    for (int repeat = 0; repeat < 3; ++repeat) { kinds.insert(kinds.end(), every_kind.begin(), every_kind.end()); }
    const Data d = data_of_kinds(61, kinds, 69);
    ASSERT_GE(dg::seeded_loop_work(kinds.size() + 3, 2 * 61, dg::seed_seq_engine_work),
              omp_utils::parallel_work_threshold);
    for (const bool center : {true, false}) {
        tc::CTRexControl control = small_control(center);
        const BuiltBlocks one_thread = built_blocks(d, control);
        for (const int budget : {2, 3, 4}) {
            control.max_inner_threads = budget;
            BuiltBlocks built;
            const int team = largest_team_during([&] { built = built_blocks(d, control); });
            if (budget == 2) { EXPECT_EQ(team, size_of_a_team_of_two()); }
            for (std::size_t k = 0; k < one_thread.blocks.size(); ++k) {
                EXPECT_TRUE(same_bits(built.blocks[k], one_thread.blocks[k])) << budget << " threads, block " << k;
            }
        }
    }
}

/** @brief T-Rex+DA draws the dummies of the plain selector, bit for bit, with every method and for both types. */
TEST(MatchedDummiesOfASelector, TRexDADrawsTheDummiesOfThePlainSelector) {
    const Data d = data_of_kinds(41, every_kind, 70);
    for (const da::DAMethod method : da_methods) {
        for (const DummyType type : {DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN}) {
            for (const bool center : {true, false}) {
                SCOPED_TRACE("method " + std::to_string(static_cast<int>(method)) + ", type " +
                             std::to_string(static_cast<int>(type)));
                da::CTRexDAControl control = da_control(method, center, d.X.cols());
                if (type != DummyType::MATCHED) { control.dummy_distribution = dg::DummyDistribution(type); }
                for_every_setting(control, [&](const da::CTRexDAControl& setting) {
                    const BuiltBlocks dependent = built_blocks<da::CTRexDASelector>(d, setting);
                    const BuiltBlocks plain = built_blocks(d, static_cast<const tc::CTRexControl&>(setting));
                    ASSERT_EQ(dependent.blocks.size(), plain.blocks.size());
                    for (std::size_t k = 0; k < plain.blocks.size(); ++k) {
                        EXPECT_TRUE(same_bits(dependent.blocks[k], plain.blocks[k])) << "block " << k;
                    }
                });
            }
        }
    }
}

namespace {

/** @brief Runs a selector on a copy of the data and returns the dummy blocks of its last L iteration. */
template <class Selector, class Control>
std::vector<ct::MatrixXcd> blocks_after_a_run(Data d, const Control& control) {
    const lg::ScopedWarningsOff quiet(true);
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    DummyProbe<Selector> probe(X_map, y_map, control);
    (void)probe.select();
    return probe.dummy_blocks();
}

/** @brief Expects a run on a real X to end with exactly real dummies under the control as it is, and with proper ones
 *  when it names COMPLEX_GAUSSIAN, for every L-loop strategy. */
template <class Selector, class Control>
void expect_runs_that_follow_the_type(const Data& d, Control control) {
    control.max_dummy_multiplier = 2;
    for (const auto strategy : {tc::LLoopStrategy::STANDARD, tc::LLoopStrategy::SKIPL, tc::LLoopStrategy::HCONCAT}) {
        control.lloop_strategy = strategy;
        EXPECT_TRUE(holds_for_all(blocks_after_a_run<Selector>(d, control), exactly_real));
        Control named = control;
        named.dummy_distribution = dg::DummyDistribution::complex_gaussian();
        for (const ct::MatrixXcd& block : blocks_after_a_run<Selector>(d, named)) {
            EXPECT_GT(block.imag().cwiseAbs().minCoeff(), 0.0);
        }
    }
}

}  // namespace

/** @brief A whole run follows the type of the control: on a real X the dummies of the plain selector and of T-Rex+DA
 *  are exactly real by default, and proper when COMPLEX_GAUSSIAN is named. */
TEST(MatchedDummiesOfASelector, ARunFollowsTheTypeOfTheControl) {
    const Data d = data_of_kinds(40, std::vector<Kind>(9, Kind::REAL), 71);
    for (const bool center : {true, false}) {
        expect_runs_that_follow_the_type<tc::CTRexSelector>(d, small_control(center));
        for (const da::DAMethod method : da_methods) {
            SCOPED_TRACE("T-Rex+DA, method " + std::to_string(static_cast<int>(method)));
            expect_runs_that_follow_the_type<da::CTRexDASelector>(d, da_control(method, center, d.X.cols()));
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The order of the constructor: refusals come first, and X keeps its bits
// ------------------------------------------------------------------------------------------------

/** @brief A second live selector on the same real X is refused with the text of the claim. No warning comes before
 *  it, and the working X of the first one keeps its bits. */
TEST(MatchedDummiesOfASelector, ASecondSelectorOnTheSameXIsRefusedByTheClaimAlone) {
    Data d = data_of_kinds(40, std::vector<Kind>(9, Kind::REAL), 72);
    d.X.array() += 1.0;  // the means give a warning when a selector is built
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    const auto claim_text = [](const std::string& selector) {
        return selector + ": the input matrix X is already held by another live CT-Rex selector or CT-solver, which "
            "preprocesses X in place, also through a view that shares its memory. Constructing a second one on the "
            "same matrix would corrupt both. Give each its own copy of X, restore() the holder first, or run them one "
            "at a time (construct, select, and let each go out of scope before creating the next).";
    };
    lg::ScopedWarningCollector collector;
    const tc::CTRexSelector first(X_map, y_map, small_control(false));
    EXPECT_FALSE(collector.take().empty());
    const ct::MatrixXcd working = d.X;
    expect_refusal<std::logic_error>([&] { const tc::CTRexSelector second(X_map, y_map, small_control(false)); },
                                     claim_text("CTRexSelector"));
    expect_refusal<std::logic_error>(
        [&] { const da::CTRexDASelector second(X_map, y_map, small_control<da::CTRexDAControl>(false)); },
        claim_text("CTRexDASelector"));
    EXPECT_EQ(collector.take(), std::vector<std::string>{});
    EXPECT_TRUE(same_bits(d.X, working));
    EXPECT_TRUE(bufreg::is_claimed(d.X.data()));
}

/** @brief A selector that the claim refuses has made no pass over the columns of X: every pass reports to the team
 *  probe, so the probe stays at 0. */
TEST(MatchedDummiesOfASelector, NoColumnOfXIsReadBeforeTheClaim) {
    ct::MatrixXcd X(40, 9);
    ct::VectorXcd y(40);
    dg::generate_dummies(X, 40, 9, 81);
    dg::generate_dummies(y, 40, 1, 82);
    MatMap X_map(X.data(), X.rows(), X.cols());
    const VecMap y_map(y.data(), y.size());
    const lg::ScopedWarningsOff quiet(true);
    const auto build = [&] { const tc::CTRexSelector selector(X_map, y_map, tc::CTRexControl{}); };
    EXPECT_EQ(largest_team_during(build), 1);  // the passes of a constructor that succeeds
    const tc::CTRexSelector first(X_map, y_map, tc::CTRexControl{});
    EXPECT_EQ(largest_team_during([&] { EXPECT_THROW(build(), std::logic_error); }), 0);
    EXPECT_EQ(largest_team_during([&] {
                  EXPECT_THROW(da::CTRexDASelector(X_map, y_map, da::CTRexDAControl{}), std::logic_error);
              }), 0);
}

namespace {

/** @brief A wrong value in the data or in the control, and how its refusal starts behind the name of the selector. */
struct Refusal {
    std::string text;
    std::function<void(Data&, tc::CTRexControl&)> spoil;
};

/** @brief Expects each refusal from a selector on a real X with means, without a warning before it, with the bits of
 *  X as they were and with X held by nobody. */
template <class Selector, class Control>
void expect_refusals_that_keep_X(const std::vector<Refusal>& refusals, const Control& valid, const std::string& name) {
    for (const Refusal& refusal : refusals) {
        SCOPED_TRACE(name + refusal.text);
        Data d = data_of_kinds(40, std::vector<Kind>(9, Kind::REAL), 73);
        d.X.array() += 1.0;
        Control control = valid;
        refusal.spoil(d, control);
        const ct::MatrixXcd before = d.X;
        MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
        const VecMap y_map(d.y.data(), d.y.size());
        lg::ScopedWarningCollector collector;
        try {
            const Selector selector(X_map, y_map, control);
            ADD_FAILURE() << "accepted";
        } catch (const std::exception& e) {
            EXPECT_EQ(std::string(e.what()).rfind(name + refusal.text, 0), 0u) << e.what();
            EXPECT_EQ(typeid(e), typeid(std::invalid_argument)) << e.what();
        }
        EXPECT_EQ(collector.take(), std::vector<std::string>{});
        EXPECT_TRUE(same_bits(d.X, before));
        EXPECT_FALSE(bufreg::is_claimed(d.X.data()));
    }
}

}  // namespace

/** @brief A refusal of the data or of the control leaves X with its bits, held by nobody, and no warning comes
 *  before it. A constant column is refused under center, although its quotient is defined. */
TEST(MatchedDummiesOfASelector, XKeepsItsBitsAfterEveryRefusal) {
    constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf_value = std::numeric_limits<double>::infinity();
    const std::vector<Refusal> refusals = {
        {": X(39, 8) is not finite", [=](Data& d, tc::CTRexControl&) { d.X(39, 8) = {1.0, nan_value}; }},
        {": X(0, 0) is not finite", [=](Data& d, tc::CTRexControl&) { d.X(0, 0) = {-inf_value, 0.0}; }},
        {": column 3 (0-based) of X is zero", [](Data& d, tc::CTRexControl&) { d.X.col(3).setZero(); }},
        {": column 4 (0-based) of X is constant",
         [](Data& d, tc::CTRexControl& control) {
             d.X.col(4).setConstant(2.0);
             control.center = true;
         }},
        {": y(5) is not finite", [=](Data& d, tc::CTRexControl&) { d.y(5) = {0.0, nan_value}; }},
        {": K must be >= 2", [](Data&, tc::CTRexControl& control) { control.K = 1; }},
        {": solver_type = CTIENET needs a group assignment",
         [](Data&, tc::CTRexControl& control) { control.solver_type = tc::sd::CTSolverType::CTIENET; }}};
    expect_refusals_that_keep_X<tc::CTRexSelector>(refusals, small_control(false), "CTRexSelector");
    expect_refusals_that_keep_X<da::CTRexDASelector>(refusals, small_control<da::CTRexDAControl>(false),
                                                     "CTRexDASelector");
}

// ------------------------------------------------------------------------------------------------
// COMPLEX_GAUSSIAN in a selector
// ------------------------------------------------------------------------------------------------

/** @brief A control that names COMPLEX_GAUSSIAN gives the proper draws (a + i b) / sqrt(2) of the same seeds, scaled
 *  and with the share of their mean, also on a real X, where no imaginary part is zero. */
TEST(ComplexGaussianDummiesOfASelector, TheyAreTheProperDrawsOfTheirSeeds) {
    const Data real = data_of_kinds(41, std::vector<Kind>(7, Kind::REAL), 74);
    const Data mixed = with_share_of_the_means(data_of_kinds(40, every_kind, 75), 0.1);
    for (const Data* d : {&real, &mixed}) {
        for (const bool center : {true, false}) {
            auto named = small_control(center);
            named.dummy_distribution = dg::DummyDistribution::complex_gaussian();
            for_every_setting(named, [&](const tc::CTRexControl& control) {
                const BuiltBlocks built = built_blocks(*d, control);
                expect_the_draws(built, control, [&](std::uint64_t seed, Eigen::Index l) {
                    return expected_proper_dummy(static_cast<std::size_t>(built.X.rows()), seed,
                                                 static_cast<std::uint64_t>(l));
                });
                for (const ct::MatrixXcd& block : built.blocks) {
                    EXPECT_GT(block.imag().cwiseAbs().minCoeff(), 0.0);
                }
            });
        }
    }
}

/** @brief A real X gives no warning, neither with the default dummies nor with COMPLEX_GAUSSIAN. */
TEST(ComplexGaussianDummiesOfASelector, ARealXGivesNoWarning) {
    Data d = data_of_kinds(40, std::vector<Kind>(9, Kind::REAL), 76);
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    for (const DummyType type : {DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN}) {
        tc::CTRexControl control = small_control(/*center=*/true);
        control.dummy_distribution = dg::DummyDistribution(type);
        lg::ScopedWarningCollector collector;
        {
            DummyProbe<tc::CTRexSelector> probe(X_map, y_map, control);
            probe.build_design(d.X.cols(), 1);
        }
        EXPECT_EQ(collector.take(), std::vector<std::string>{}) << "type " << static_cast<int>(type);
    }
}

// ------------------------------------------------------------------------------------------------
// Equal terms
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief The null columns of a cell: real, or of a quotient with the modulus 0.75 and a phase per column. */
enum class NullColumns { REAL, BETWEEN };

/** @brief Centers the columns and scales them to the norm 1. */
void standardize(ct::MatrixXcd& A) {
    for (Eigen::Index j = 0; j < A.cols(); ++j) {
        A.col(j).array() -= A.col(j).mean();
        A.col(j) /= A.col(j).norm();
    }
}

/** @brief Returns the mean number of null columns that enter CT-LARS before the first dummy, over 300 data sets of
 *  40 null columns and 40 dummies of the given type. Real noise makes the response, with @p true_columns further
 *  columns that have complex coefficients of modulus 1. */
double mean_nulls_before_the_first_dummy(NullColumns null_columns, Eigen::Index true_columns, DummyType dummies) {
    constexpr Eigen::Index n = 50, num_nulls = 40, num_dummies = 40;
    constexpr int data_sets = 300;
    const Eigen::Index p = true_columns + num_nulls;
    double nulls = 0.0;
    for (int k = 0; k < data_sets; ++k) {
        const auto seed = static_cast<std::uint64_t>(1000 + k);
        std::mt19937_64 gen(seed);
        rnd::Normal normal;
        ct::MatrixXcd X(n, p), D(n, num_dummies);
        ct::VectorXcd y(n);
        for (Eigen::Index j = 0; j < p; ++j) {
            const ct::Scalar phase = std::polar(1.0, 0.4 * static_cast<double>(j));
            for (Eigen::Index i = 0; i < n; ++i) {
                const double major = normal(gen);
                X(i, j) = major;
                if (null_columns == NullColumns::BETWEEN) {  // (1 - 1 / 7) / (1 + 1 / 7) = 0.75
                    const double minor = normal(gen) / std::sqrt(7.0);
                    X(i, j) = phase * ct::Scalar(major, minor);
                }
            }
        }
        for (Eigen::Index i = 0; i < n; ++i) { y(i) = normal(gen); }
        for (Eigen::Index j = 0; j < true_columns; ++j) {
            y += std::polar(1.0, 0.9 * static_cast<double>(j + 1)) * X.col(j);
        }
        standardize(X);
        y.array() -= y.mean();
        if (dummies == DummyType::MATCHED) {
            dg::generate_matched_dummies(D, 50, 40, seed, dn::circularity_quotients(X));
        } else {
            dg::generate_dummies(D, 50, 40, seed, dg::DummyDistribution(dummies));
        }
        standardize(D);

        MatMap X_map(X.data(), n, p), D_map(D.data(), n, num_dummies);
        VecMap y_map(y.data(), n);
        lars::CTSolverLARS solver(X_map, D_map, y_map, {.normalize = false, .intercept = false, .precentered = true});
        solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        for (const std::size_t j : solver.get_actives()) {
            const auto column = static_cast<Eigen::Index>(j);
            if (column >= true_columns && column < p) { nulls += 1.0; }
        }
    }
    return nulls / data_sets;
}

}  // namespace

/** @brief Null columns and matched dummies enter on equal terms: 40 / 41 of 40 null columns on average before the
 *  first dummy, for a real X, also behind true columns with complex coefficients, and for columns between real and
 *  proper. Before a proper dummy 2.0, 1.6 and 1.6 enter. Over 20 groups of 300 data sets the means lie within 0.19
 *  of 40 / 41, and those of the proper dummies above 1.78, 1.45 and 1.39. */
TEST(MatchedDummiesOnEqualTerms, AsManyNullColumnsAsExpectedEnterBeforeTheFirstDummy) {
    constexpr double expected = 40.0 / 41.0, margin = 0.3;
    EXPECT_NEAR(mean_nulls_before_the_first_dummy(NullColumns::REAL, 0, DummyType::MATCHED), expected, margin);
    EXPECT_NEAR(mean_nulls_before_the_first_dummy(NullColumns::REAL, 3, DummyType::MATCHED), expected, margin);
    EXPECT_NEAR(mean_nulls_before_the_first_dummy(NullColumns::BETWEEN, 0, DummyType::MATCHED), expected, margin);
    EXPECT_GT(mean_nulls_before_the_first_dummy(NullColumns::REAL, 0, DummyType::COMPLEX_GAUSSIAN), 1.5);
}

// ------------------------------------------------------------------------------------------------
// T-Rex+GVS
// ------------------------------------------------------------------------------------------------

/** @brief A default control of T-Rex+GVS holds COMPLEX_GAUSSIAN, also where the base control holds MATCHED. */
TEST(MatchedDummiesAndTRexGVS, TheDefaultOfItsControlIsTheComplexGaussian) {
    EXPECT_EQ(tg::CTRexGVSControl{}.dummy_distribution.get_type(), DummyType::COMPLEX_GAUSSIAN);
    EXPECT_EQ(tc::CTRexControl{}.dummy_distribution.get_type(), DummyType::MATCHED);
}

/** @brief T-Rex+GVS refuses MATCHED on both tracks, with and without center. X and y keep their bits and X is held by
 *  nobody. The same control with COMPLEX_GAUSSIAN builds. */
TEST(MatchedDummiesAndTRexGVS, MatchedIsRefused) {
    const std::string text =
        "CTRexGVSSelector: dummy_distribution must be the default (COMPLEX_GAUSSIAN). T-Rex+GVS draws its dummies with "
        "the correlation of the clusters, which this library defines for Gaussian dummies alone.";
    Data d = data_of_kinds(40, every_kind, 77);
    const Data before = d;
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    for (const tg::GVSType type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        for (const bool center : {false, true}) {
            SCOPED_TRACE("type " + std::to_string(static_cast<int>(type)) + (center ? ", center" : ", no center"));
            auto control = small_control<tg::CTRexGVSControl>(center);
            control.gvs_type = type;
            control.lambda2 = 0.1;
            control.dummy_distribution = dg::DummyDistribution::matched();
            expect_refusal<std::invalid_argument>(
                [&] { const tg::CTRexGVSSelector selector(X_map, y_map, control); }, text);
            EXPECT_TRUE(same_bits(d.X, before.X));
            EXPECT_TRUE(same_bits(d.y, before.y));
            EXPECT_FALSE(bufreg::is_claimed(d.X.data()));
        }
    }
    for (const tg::GVSType type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        Data copy = before;
        MatMap X_copy(copy.X.data(), copy.X.rows(), copy.X.cols());
        const VecMap y_copy(copy.y.data(), copy.y.size());
        auto control = small_control<tg::CTRexGVSControl>(true);
        control.gvs_type = type;
        control.lambda2 = 0.1;
        control.dummy_distribution = dg::DummyDistribution::complex_gaussian();
        EXPECT_NO_THROW(tg::CTRexGVSSelector(X_copy, y_copy, control));
    }
}

} /* End of namespace ctrex::test::ctrex_selector_methods */
