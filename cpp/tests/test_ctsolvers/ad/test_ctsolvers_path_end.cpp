// The end of a path. A path ends at the level 0: where the active columns fit the response, and where the data
// have no further direction. Zero is measured against the level at which the path starts, so the units of the
// response change no step. The root of the step equation is exact at a full step, so that end is reached.
// A solver that was saved and loaded reaches the same end, bit for bit, and a cut or foreign file is refused.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <locale>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <cereal/archives/portable_binary.hpp>

#include <Eigen/Dense>

#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;
using ctrex::ctsolvers::ad::CTSolverBase;
using ctrex::ctsolvers::ad::CTSolverOptions;
using ctrex::ctsolvers::ad::CTSolverScalingMode;

namespace ctrex::test::ctsolvers::ad::path_end {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

/** @brief Opens the joining time of the base to the tests. */
struct StepProbe : lars::CTSolverLARS {
    using CTSolverBase::joining_fraction;
};

/** @brief A design matrix, a dummy matrix and a response. */
struct Design {
    ct::MatrixXcd X;
    ct::MatrixXcd D;
    ct::VectorXcd y;
};

/** @brief Seeded complex Gaussian columns. */
ct::MatrixXcd drawn(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    return M;
}

/** @brief 40 rows, 8 variables and 8 dummies of unit norm, and a response of three variables without noise. */
Design design_without_noise(std::uint64_t seed) {
    constexpr Eigen::Index n = 40, p = 8;
    Design d{drawn(n, p, seed), drawn(n, p, seed + 100000), {}};
    d.X.colwise().normalize();
    d.D.colwise().normalize();
    d.y = 2.0 * d.X.col(0) - d.X.col(1) + ct::Scalar(0.0, 1.0) * d.X.col(3);
    return d;
}

/** @brief 30 rows, 12 variables and 12 dummies as drawn, three active variables and noise. */
Design design_with_noise(std::uint64_t seed) {
    constexpr Eigen::Index n = 30, p = 12;
    Design d{drawn(n, p, seed), drawn(n, p, seed + 100000), drawn(n, 1, seed + 200000).col(0)};
    d.y += 2.0 * d.X.col(0) - d.X.col(1) + ct::Scalar(0.0, 1.0) * d.X.col(3);
    return d;
}

/** @brief 30 rows, 100 variables and 100 dummies with noise, all centered: the rank of the data is 29. */
Design centered_design(std::uint64_t seed) {
    constexpr Eigen::Index n = 30, p = 100;
    Design d{drawn(n, p, seed), drawn(n, p, seed + 100000), drawn(n, 1, seed + 200000).col(0)};
    d.y += 2.0 * d.X.col(0);
    d.X.rowwise() -= d.X.colwise().mean().eval();
    d.D.rowwise() -= d.D.colwise().mean().eval();
    d.y.array() -= d.y.mean();
    d.X.colwise().normalize();
    d.D.colwise().normalize();
    return d;
}

/** @brief Unit columns with more of them than an informed elastic net can hold: neighbouring variables
 *  correlated at @p rho, three active variables and noise, all centered where @p centered says so. */
Design design_above_the_bound(Eigen::Index n, Eigen::Index p, Eigen::Index L, double rho, bool centered,
                              std::uint64_t seed) {
    Design d{drawn(n, p, seed), drawn(n, L, seed + 100000), drawn(n, 1, seed + 200000).col(0)};
    const double fresh = std::sqrt(1.0 - rho * rho);
    for (Eigen::Index j = 1; j < p; ++j) { d.X.col(j) = rho * d.X.col(j - 1) + fresh * d.X.col(j); }
    d.y = 2.0 * d.X.col(0) - 1.5 * d.X.col(1) + d.X.col(2) + 0.5 * d.y;
    if (centered) {
        d.X.rowwise() -= d.X.colwise().mean().eval();
        d.D.rowwise() -= d.D.colwise().mean().eval();
        d.y.array() -= d.y.mean();
    }
    d.X.colwise().normalize();
    d.D.colwise().normalize();
    return d;
}

/** @brief 30 rows, 12 variables and 12 dummies with noise and three dependent columns: variable 11 is variable 0
 *  with another phase, variable 10 the sum of the variables 1 and 3, and dummy 7 is dummy 2 with another phase. */
Design design_with_refused_columns(std::uint64_t seed) {
    Design d = design_with_noise(seed);
    d.X.col(11) = std::polar(1.0, 0.7) * d.X.col(0);
    d.X.col(10) = d.X.col(1) + d.X.col(3);
    d.D.col(7) = std::polar(1.0, -1.1) * d.D.col(2);
    return d;
}

/** @brief The solvers that take groups. */
template <typename T>
constexpr bool is_informed = std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The solvers with a ridge. */
template <typename T>
constexpr bool has_a_ridge = !std::is_same_v<T, lars::CTSolverLARS> && !std::is_same_v<T, omp::CTSolverOMP>;

/** @brief The columns as given: no scaling, no centering, and no word about a centering in front. */
CTSolverOptions reader_options() { return CTSolverOptions{.normalize = false, .intercept = false, .lambda2 = 0.0}; }

/** @brief A solver of type T on a copy of the design, after its path to @p T_stop dummies (0: the whole path),
 *  without warnings on the console. An informed solver gets groups of @p group_size neighbouring columns. */
template <typename T>
struct Path {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    MatMap X_map, D_map;
    VecMap y_map;
    std::unique_ptr<T> solver;

    Path(const Design& d, const CTSolverOptions& options, std::size_t T_stop = 0, Eigen::Index group_size = 3)
        : X(d.X), D(d.D), y(d.y), X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()),
          y_map(y.data(), y.size()) {
        const lg::ScopedWarningsOff quiet(true);
        if constexpr (is_informed<T>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < X.cols(); ++j) { groups(j) = static_cast<int>(j / group_size); }
            solver = std::make_unique<T>(X_map, D_map, y_map, groups, options);
        } else {
            solver = std::make_unique<T>(X_map, D_map, y_map, options);
        }
        solver->execute_step(T_stop, /*early_stop=*/T_stop > 0);
    }
};

/** @brief A file name in the temporary folder of the tests, removed at the end. */
class TemporaryFile {
public:
    TemporaryFile() {
        std::random_device device;
        path_ = ::testing::TempDir() + "ctrex_path_end_" + std::to_string(device()) + "_" + std::to_string(device()) +
                ".bin";
    }
    ~TemporaryFile() { std::remove(path_.c_str()); }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    /** @brief Returns the path of the file. */
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

/** @brief Returns the bytes of a file. */
std::string bytes_of(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/** @brief Writes @p bytes into a file. */
void write_file(const std::string& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary | std::ios::trunc)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/** @brief The bytes of two neighbouring numbers as an archive holds them. */
std::string bytes_of_the_pair(double first, double second) {
    const std::array<double, 2> values{first, second};
    std::string bytes(sizeof(values), '\0');
    std::memcpy(bytes.data(), values.data(), sizeof(values));
    return bytes;
}

/** @brief The bytes of one number as an archive holds them. */
template <typename Number>
std::string bytes_of_the_number(const Number& number) {
    std::string bytes(sizeof(number), '\0');
    std::memcpy(bytes.data(), &number, sizeof(number));
    return bytes;
}

/** @brief The text of a tie-break engine in the classic locale, as an archive holds it. */
std::string text_of_the_engine(const std::mt19937& engine) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << engine;
    return out.str();
}

/** @brief A numeric punctuation that groups the digits of an integer, so the test needs no locale of the system. */
struct GroupedDigits : std::numpunct<char> {
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\3"; }
};

/** @brief Returns the archive of a solver as bytes. */
template <typename T>
std::string archive_of(const T& solver) {
    std::ostringstream out(std::ios::binary);
    {
        cereal::PortableBinaryOutputArchive archive(out);
        archive(solver);
    }
    return out.str();
}

/** @brief Loads the archive @p bytes into a solver that exists. */
template <typename T>
void load_into(T& solver, const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary);
    cereal::PortableBinaryInputArchive archive(in);
    archive(solver);
}

/** @brief Calls @p call with the type of every solver of a list. */
template <typename... Solvers, typename Call>
void for_each_solver(::testing::Types<Solvers...>, Call&& call) {
    (call(std::type_identity<Solvers>{}), ...);
}

/** @brief Returns the error of T::load() on a file, or an empty text when it takes the file. */
template <typename T>
std::string refusal_of(const std::string& path, MatMap& X, MatMap& D) {
    try {
        (void)T::load(path, X, D);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

/** @brief The start of every refusal that T::load() gives for the content of a file. */
template <typename T>
std::string start_of_a_refusal(const T& solver, const std::string& path) {
    return solver.solver_type_to_string() + ": load() of '" + path +
           "': the file is cut, damaged or of another solver: ";
}

/** @brief Names a typed test by its solver. */
struct NameOfASolver {
    template <typename T>
    static std::string GetName(int) {
        if constexpr (std::is_same_v<T, lars::CTSolverLARS>) { return "CTLARS"; }
        if constexpr (std::is_same_v<T, lars::CTSolverENET>) { return "CTENET"; }
        if constexpr (std::is_same_v<T, lars::CTSolverENETAug>) { return "CTENETAug"; }
        if constexpr (std::is_same_v<T, lars::CTSolverIENET>) { return "CTIENET"; }
        if constexpr (std::is_same_v<T, lars::CTSolverIENETAug>) { return "CTIENETAug"; }
        if constexpr (std::is_same_v<T, omp::CTSolverOMP>) { return "CTOMP"; }
    }
};

}  // namespace


// ========================================================================================
// The joining time at the end of a step
// ========================================================================================

/** @brief A column whose correlation falls with the level, kappa = alpha, never joins: its joining time is the
 *  full step, exactly. On 4,000 drawn columns inside the unit circle. */
TEST(CTSolverFullStep, AColumnThatFallsWithTheLevelGivesTheFullStep) {
    const ct::MatrixXcd draws = drawn(4000, 1, 78);
    for (Eigen::Index i = 0; i < draws.rows(); ++i) {
        const ct::Scalar alpha = std::polar(0.95 * std::abs(std::tanh(draws(i, 0).real())), std::arg(draws(i, 0)));
        ASSERT_EQ(StepProbe::joining_fraction(alpha, alpha), 1.0) << "alpha = " << alpha;
    }
}

/** @brief A column that joins the rest s before the full step, kappa = (1 - s) alpha + s e^(i phi), gives that
 *  rest also where it is small: 1e-4, 1e-8 and 1e-12, each within 1e-14. */
TEST(CTSolverFullStep, TheRestOfAStepIsExactNearItsEnd) {
    const ct::MatrixXcd draws = drawn(4000, 2, 79);
    for (const double rest : {1e-4, 1e-8, 1e-12}) {
        for (Eigen::Index i = 0; i < draws.rows(); ++i) {
            const ct::Scalar alpha = std::polar(0.95 * std::abs(std::tanh(draws(i, 0).real())), std::arg(draws(i, 0)));
            const ct::Scalar kappa = (1.0 - rest) * alpha + rest * std::polar(1.0, std::arg(draws(i, 1)));
            ASSERT_NEAR(1.0 - StepProbe::joining_fraction(alpha, kappa), rest, 1e-14)
                << "alpha = " << alpha << ", rest = " << rest;
        }
    }
}

/** @brief A column that moves 1e3 or 1e6 times faster than the level joins after a short step, and there it is
 *  tied with the level within 1e-12. */
TEST(CTSolverFullStep, AShortStepOfAFastColumnTiesWithTheLevel) {
    const ct::MatrixXcd draws = drawn(4000, 2, 80);
    for (const double rate : {1e3, 1e6}) {
        for (Eigen::Index i = 0; i < draws.rows(); ++i) {
            const ct::Scalar alpha = std::polar(rate, std::arg(draws(i, 0)));
            const ct::Scalar kappa = std::polar(0.5, std::arg(draws(i, 1)));
            const double t = StepProbe::joining_fraction(alpha, kappa);
            ASSERT_GT(t, 0.0);
            ASSERT_LT(t, 2.0 / rate);
            ASSERT_NEAR(std::abs(kappa - t * alpha), 1.0 - t, 1e-12) << "alpha = " << alpha << ", kappa = " << kappa;
        }
    }
}


// ========================================================================================
// The end of the path of every solver
// ========================================================================================

/** @brief The tests of every solver on the end of its path, at lambda2 = 0 where nothing else is said. */
template <typename T>
class CTSolverPathEnd : public ::testing::Test {};

using AllSolvers = ::testing::Types<lars::CTSolverLARS, lars::CTSolverENET, lars::CTSolverENETAug, lars::CTSolverIENET,
                                    lars::CTSolverIENETAug, omp::CTSolverOMP>;
TYPED_TEST_SUITE(CTSolverPathEnd, AllSolvers, NameOfASolver);

/** @brief A response of three variables without noise is fitted in three steps, and the path ends there: once
 *  the active columns span the response, every correlation falls with the level and no further column joins,
 *  variable or dummy. On 12 data sets. */
TYPED_TEST(CTSolverPathEnd, APathEndsWhereTheActiveColumnsFitTheResponse) {
    for (std::uint64_t seed = 1; seed <= 12; ++seed) {
        SCOPED_TRACE("seed " + std::to_string(seed));
        const Design d = design_without_noise(seed);
        const Path<TypeParam> path(d, reader_options());
        EXPECT_EQ(path.solver->get_actions().size(), 3u);
        EXPECT_EQ(path.solver->get_num_actives(), 3u);
        EXPECT_EQ(path.solver->get_num_active_dummies(), 0u);
        EXPECT_TRUE(path.solver->get_dropped_indices().empty());
        const std::vector<double>& rss = path.solver->get_rss();
        EXPECT_LE(rss.back(), 1e-24 * rss.front());
    }
}

/** @brief A response times a power of two gives the same path bit by bit: the same actions, the coefficients
 *  and the RSS times the factor and its square. No comparison on the path of a solver holds an absolute number
 *  of the response. At 2^-60, 2^-30 and 2^40, with the default options, on 6 data sets. */
TYPED_TEST(CTSolverPathEnd, TheUnitsOfTheResponseChangeNoStep) {
    std::vector<double> ridges{0.0};
    if (has_a_ridge<TypeParam>) { ridges.push_back(0.5); }
    for (const double lambda2 : ridges) {
        for (std::uint64_t seed = 1; seed <= 6; ++seed) {
            const Design d = design_with_noise(seed);
            const CTSolverOptions options{.lambda2 = lambda2};
            const Path<TypeParam> one(d, options);
            ASSERT_GT(one.solver->get_actions().size(), 20u);
            for (const int exponent : {-60, -30, 40}) {
                SCOPED_TRACE(::testing::Message() << "lambda2 " << lambda2 << ", seed " << seed << ", y times 2^"
                                                  << exponent);
                const double factor = std::ldexp(1.0, exponent);
                Design scaled = d;
                scaled.y *= factor;
                const Path<TypeParam> other(scaled, options);
                ASSERT_EQ(other.solver->get_actions(), one.solver->get_actions());
                EXPECT_EQ((factor * one.solver->get_beta() - other.solver->get_beta()).cwiseAbs().maxCoeff(), 0.0);
                const std::vector<double>& rss = one.solver->get_rss();
                for (std::size_t k = 0; k < rss.size(); ++k) {
                    ASSERT_EQ(other.solver->get_rss()[k], std::ldexp(rss[k], 2 * exponent)) << "step " << k;
                }
            }
        }
    }
}

/** @brief Data that were centered in front, which the options do not say, have the rank n - 1 = 29 where the
 *  solver counts 30. The path reaches least squares with 29 columns and ends there, a few refused columns
 *  later at most, and not after all 200. On 6 data sets. */
TYPED_TEST(CTSolverPathEnd, OnDataOfALowerRankThePathEndsAtLeastSquares) {
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
        SCOPED_TRACE("seed " + std::to_string(seed));
        const Design d = centered_design(seed);
        const Path<TypeParam> path(d, reader_options());
        EXPECT_EQ(path.solver->get_num_actives(), 29u);
        EXPECT_LE(path.solver->get_actions().size(), 58u) << "200 columns";
        const std::vector<double>& rss = path.solver->get_rss();
        EXPECT_LE(rss.back(), 1e-20 * rss.front());
    }
}

/** @brief A response of zeros has no path: no step, no active column, no error. */
TYPED_TEST(CTSolverPathEnd, AResponseOfZerosHasNoPath) {
    Design d = design_with_noise(1);
    d.y.setZero();
    const Path<TypeParam> path(d, reader_options());
    EXPECT_TRUE(path.solver->get_actions().empty());
    EXPECT_EQ(path.solver->get_num_actives(), 0u);
}

/** @brief A constant response has no variation under an intercept: what centering leaves of it is rounding. It
 *  counts as zero, the solver says so, and the path has no step. A response with an offset of 1e9 and a
 *  variation of 1 keeps its path. A reader does not center, so a constant response is a response to it. */
TYPED_TEST(CTSolverPathEnd, AConstantResponseUnderAnInterceptHasNoPath) {
    const CTSolverOptions with_intercept{.lambda2 = 0.0};
    Design d = design_with_noise(1);
    const ct::VectorXcd varying = d.y;

    d.y.setConstant(ct::Scalar(1.3, -0.7));
    const Path<TypeParam> constant(d, with_intercept);
    EXPECT_TRUE(constant.solver->get_actions().empty());
    const std::vector<std::string> said{
        "the response has no variation, so it counts as zero and the path has no step."};
    EXPECT_EQ(constant.solver->get_warnings(), said);
    const Path<TypeParam> reader(d, reader_options());
    EXPECT_FALSE(reader.solver->get_actions().empty());
    EXPECT_TRUE(reader.solver->get_warnings().empty());

    d.y = varying.array() + ct::Scalar(1e9, -2e9);
    const Path<TypeParam> offset(d, with_intercept);
    EXPECT_GT(offset.solver->get_actions().size(), 20u);
    EXPECT_TRUE(offset.solver->get_warnings().empty());
}

/** @brief The bound of a response without variation holds the rounding of its mean, which grows as n^1.5: at
 *  1,000 rows 400 constant responses are all set to zero. The part of the bound that follows the tolerance,
 *  eps * n * |mean|, lies below what centering leaves of a part of them. */
TEST(CTSolverResponseWithoutVariation, TheBoundHoldsTheRoundingOfTheMean) {
    namespace su_preproc = ctrex::ctsolvers::ad::solver_utils::preprocessing;
    for (int k = 0; k < 400; ++k) {
        const ct::Scalar constant(0.1 + 0.37 * k, -0.7 + 0.013 * k * k);
        ct::VectorXcd y = ct::VectorXcd::Constant(1000, constant);
        ct::Scalar mean;
        ASSERT_FALSE(su_preproc::center_response(y, mean, std::numeric_limits<double>::epsilon()))
            << "constant " << constant;
        ASSERT_EQ(y.cwiseAbs().maxCoeff(), 0.0);
        ASSERT_NEAR(std::abs(mean - constant), 0.0, 1e-12 * std::abs(constant));
    }
}

/** @brief The level at which a path starts is part of the archive: a solver that is saved at 3 dummies and
 *  loaded ends its path on data of a lower rank at the step of a solver that was never saved. */
TYPED_TEST(CTSolverPathEnd, ALoadedSolverEndsItsPathWhereOneRunDoes) {
    const Design d = centered_design(3);
    Path<TypeParam> one(d, reader_options(), /*T_stop=*/3);
    Path<TypeParam> saved(d, reader_options(), /*T_stop=*/3);
    const TemporaryFile file;
    saved.solver->save(file.path());
    TypeParam loaded = TypeParam::load(file.path(), saved.X_map, saved.D_map);

    const lg::ScopedWarningsOff quiet(true);
    one.solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
    loaded.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    EXPECT_EQ(loaded.get_actions(), one.solver->get_actions());
    EXPECT_EQ(loaded.get_rss(), one.solver->get_rss());
    EXPECT_LE(loaded.get_actions().size(), 58u);
}

/** @brief A solver that is saved at one dummy and loaded goes on to the end of its path as a solver that was never
 *  saved: every getter returns equal numbers, for a reader and a writer, at lambda2 = 0 and with a ridge. Columns
 *  are refused in front of the save and behind the load. A save right after the load writes the same file. */
TYPED_TEST(CTSolverPathEnd, ALoadedSolverGoesOnAsOneThatWasNeverSaved) {
    const lg::ScopedWarningsOff quiet(true);
    std::ptrdiff_t refused_in_front = 0, refused_behind = 0;
    std::vector<double> ridges{0.0};
    if (has_a_ridge<TypeParam>) { ridges.push_back(0.5); }
    for (const double lambda2 : ridges) {
        for (const bool writer : {false, true}) {
            for (std::uint64_t seed = 1; seed <= 4; ++seed) {
                SCOPED_TRACE(::testing::Message() << "lambda2 " << lambda2 << (writer ? ", writer" : ", reader")
                                                  << ", seed " << seed);
                const Design d = design_with_refused_columns(seed);
                const CTSolverOptions options{.normalize = writer, .intercept = writer, .lambda2 = lambda2};
                Path<TypeParam> one(d, options, /*T_stop=*/1);
                Path<TypeParam> saved(d, options, /*T_stop=*/1);
                const TemporaryFile file, second_file;
                saved.solver->save(file.path());
                TypeParam loaded = TypeParam::load(file.path(), saved.X_map, saved.D_map);
                loaded.save(second_file.path());
                EXPECT_TRUE(bytes_of(second_file.path()) == bytes_of(file.path())) << "a second save";

                const std::size_t steps_at_save = loaded.get_num_steps();
                one.solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
                loaded.execute_step(/*T_stop=*/0, /*early_stop=*/false);
                EXPECT_EQ(loaded.get_actions(), one.solver->get_actions());
                EXPECT_EQ(loaded.get_actives(), one.solver->get_actives());
                EXPECT_EQ(loaded.get_inactives(), one.solver->get_inactives());
                EXPECT_EQ(loaded.get_dropped_indices(), one.solver->get_dropped_indices());
                EXPECT_EQ(loaded.get_actives().size() + loaded.get_inactives().size() +
                              loaded.get_dropped_indices().size(), 24u) << "a refused column is no candidate";
                EXPECT_EQ(loaded.get_num_active_dummies(), one.solver->get_num_active_dummies());
                EXPECT_EQ(loaded.get_dof(), one.solver->get_dof());
                EXPECT_EQ(loaded.get_rss(), one.solver->get_rss());
                EXPECT_EQ(loaded.get_r2(), one.solver->get_r2());
                EXPECT_EQ(loaded.get_warnings(), one.solver->get_warnings());
                EXPECT_TRUE(loaded.get_residuals() == one.solver->get_residuals());
                EXPECT_TRUE(loaded.get_beta_path().dense() == one.solver->get_beta_path().dense());
                if constexpr (requires { loaded.get_lambda(); }) {
                    EXPECT_EQ(loaded.get_lambda(), one.solver->get_lambda());
                }
                for (std::size_t k = 0; k < loaded.get_actions().size(); ++k) {
                    (k < steps_at_save ? refused_in_front : refused_behind) +=
                        std::ranges::count_if(loaded.get_actions()[k], [](int action) { return action < 0; });
                }
            }
        }
    }
    EXPECT_GT(refused_in_front, 0);
    EXPECT_GT(refused_behind, 0);
}

/** @brief A file that was cut is refused by load() of every solver, wherever the cut lies: the text names the block
 *  that the rest of the file does not hold. The whole file loads. */
TYPED_TEST(CTSolverPathEnd, ACutFileIsRefused) {
    const Design d = design_with_refused_columns(1);
    Path<TypeParam> path(d, CTSolverOptions{.lambda2 = has_a_ridge<TypeParam> ? 0.5 : 0.0}, /*T_stop=*/2);
    const TemporaryFile file;
    path.solver->save(file.path());
    EXPECT_EQ(refusal_of<TypeParam>(file.path(), path.X_map, path.D_map), "");

    const std::string whole = bytes_of(file.path());
    std::vector<std::size_t> sizes{0, 1, whole.size() - 8, whole.size() - 1};
    for (std::size_t part = 1; part < 97; ++part) { sizes.push_back(whole.size() * part / 97); }
    for (const std::size_t size : sizes) {
        SCOPED_TRACE(::testing::Message() << size << " of " << whole.size() << " bytes");
        write_file(file.path(), whole.substr(0, size));
        const std::string said = refusal_of<TypeParam>(file.path(), path.X_map, path.D_map);
        EXPECT_NE(said.find("the file is cut, damaged or of another solver: the file states a block of at least "),
                  std::string::npos) << said;
    }
}

/** @brief A file with a damaged length is refused by load() of every solver before the memory is allocated. One bit is
 *  flipped in the length of a list, the actions, and in the rows of a matrix, the response. No machine has the memory
 *  that they state then, so a load that asked for it would fail with the text of the allocation. */
TYPED_TEST(CTSolverPathEnd, ADamagedLengthIsRefusedBeforeTheMemoryIsAllocated) {
    Path<TypeParam> path(design_with_refused_columns(1), reader_options(), /*T_stop=*/2);
    const TemporaryFile file;
    path.solver->save(file.path());
    const std::string whole = bytes_of(file.path());
    const std::string expected =
        start_of_a_refusal(*path.solver, file.path()) + "the file states a block of at least ";
    const auto expect_refusal = [&](std::uint64_t length, const std::string& behind_it, std::size_t bytes_of_the_sizes,
                                    std::uint64_t bytes_per_entry) {
        const std::size_t at = whole.find(bytes_of_the_number(length) + behind_it);
        ASSERT_NE(at, std::string::npos);
        const std::uint64_t stated = length ^ (std::uint64_t{1} << 58);
        std::string damaged = whole;
        damaged.replace(at, sizeof(stated), bytes_of_the_number(stated));
        write_file(file.path(), damaged);
        EXPECT_EQ(refusal_of<TypeParam>(file.path(), path.X_map, path.D_map),
                  expected + std::to_string(stated * bytes_per_entry) + " bytes where " +
                      std::to_string(whole.size() - at - bytes_of_the_sizes) + " are left.");
    };

    const auto actions = path.solver->get_actions();
    const std::uint64_t first_step = actions.at(0).size();
    expect_refusal(actions.size(), bytes_of_the_number(first_step) + bytes_of_the_number(actions[0].at(0)), 8, 1);
    expect_refusal(static_cast<std::uint64_t>(path.y.size()),
                   bytes_of_the_number(std::uint64_t{1}) + bytes_of_the_number(path.y(0)), 16, sizeof(ct::Scalar));
}

/** @brief A file whose text of the tie-break engine is none of this C++ standard library is refused by load() of every
 *  solver: one number more and one number less, the forms of the other libraries, and a letter among the digits. */
TYPED_TEST(CTSolverPathEnd, AFileWithAnotherEngineTextIsRefused) {
    Path<TypeParam> path(design_with_refused_columns(1), reader_options(), /*T_stop=*/2);
    const TemporaryFile file;
    path.solver->save(file.path());
    const std::string whole = bytes_of(file.path());
    const auto field = [](const std::string& text) { return bytes_of_the_number(std::uint64_t{text.size()}) + text; };
    const std::string engine = text_of_the_engine(path.solver->get_rng());
    const std::size_t at = whole.find(field(engine));
    ASSERT_NE(at, std::string::npos);

    std::string with_a_letter = engine;
    with_a_letter[engine.size() / 2] = 'x';
    for (const std::string& text : {engine + " 624", engine.substr(0, engine.rfind(' ')), with_a_letter}) {
        std::string damaged = whole;
        damaged.replace(at, field(engine).size(), field(text));
        write_file(file.path(), damaged);
        EXPECT_EQ(refusal_of<TypeParam>(file.path(), path.X_map, path.D_map),
                  start_of_a_refusal(*path.solver, file.path()) +
                      "the field rng_ holds a text that no engine of this C++ standard library writes. "
                      "The text of libstdc++ differs from the one of libc++ and MSVC.");
    }
}

/** @brief A file that is saved while the global locale groups the digits holds the same engine: loaded under the
 *  classic locale, the solver breaks its ties as the saved one does. */
TEST(CTSolverSavedEngine, AGroupingLocaleDoesNotChangeTheEngine) {
    Path<lars::CTSolverLARS> path(design_with_noise(1), reader_options(), /*T_stop=*/2);
    const TemporaryFile file;
    const std::locale before = std::locale::global(std::locale(std::locale::classic(), new GroupedDigits));
    std::ostringstream of_the_program;
    of_the_program << 1234567;
    path.solver->save(file.path());
    std::locale::global(before);
    ASSERT_EQ(of_the_program.str(), "1,234,567") << "the global locale of the test is not in effect";

    const auto loaded = lars::CTSolverLARS::load(file.path(), path.X_map, path.D_map);
    EXPECT_TRUE(loaded.get_rng() == path.solver->get_rng());
}

/** @brief The ways in which a solver standardizes X and D: centered, scaled or both, in both scaling modes. */
std::vector<CTSolverOptions> all_standardizations() {
    std::vector<CTSolverOptions> all{{.normalize = false, .intercept = true, .lambda2 = 0.5}};
    for (const auto mode : {CTSolverScalingMode::L2, CTSolverScalingMode::ZSCORE}) {
        for (const bool intercept : {false, true}) {
            all.push_back({.normalize = true, .intercept = intercept, .scaling_mode = mode, .lambda2 = 0.5});
        }
    }
    return all;
}

/** @brief The options of a trace. */
std::string text_of(const CTSolverOptions& o) {
    return std::string(o.normalize ? "normalize" : "") + (o.intercept ? " intercept" : "") +
           (o.scaling_mode == CTSolverScalingMode::ZSCORE ? " z-score" : " L2");
}

/** @brief The solvers by row augmentation, which standardize copies of X and D. */
template <typename T>
constexpr bool is_a_wrapper = std::is_same_v<T, lars::CTSolverENETAug> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief X and D as they were before the solver standardized them are refused by load() of the four solvers that do so
 *  in place, each matrix alone and with the number that shows it. The two wrappers standardize copies, so they take
 *  the raw columns. */
TEST(CTSolverStandardizedFile, RawColumnsAreRefusedWhereTheSolverStandardizedInPlace) {
    const Design d = design_with_noise(1);
    const TemporaryFile file;
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        for (const CTSolverOptions& options : all_standardizations()) {
            SCOPED_TRACE(NameOfASolver::GetName<T>(0) + ", " + text_of(options));
            Path<T> path(d, options, /*T_stop=*/2);
            path.solver->save(file.path());
            ct::MatrixXcd X = d.X, D = d.D;
            MatMap raw_X(X.data(), X.rows(), X.cols()), raw_D(D.data(), D.rows(), D.cols());
            if constexpr (is_a_wrapper<T>) {
                EXPECT_EQ(refusal_of<T>(file.path(), raw_X, raw_D), "");
            } else {
                const std::string tag = NameOfASolver::GetName<T>(0) + ": load(): ";
                const std::string why = " must hold the columns as the solver standardized them before save(). Got: "
                                        "column 0 (0-based) with ";
                const std::string number = options.normalize ? "the scale " : "a mean of ";
                const std::string of_X = refusal_of<T>(file.path(), raw_X, path.D_map);
                const std::string of_D = refusal_of<T>(file.path(), path.X_map, raw_D);
                EXPECT_TRUE(of_X.starts_with(tag + "X" + why + number)) << of_X;
                EXPECT_TRUE(of_D.starts_with(tag + "D" + why + number)) << of_D;
                EXPECT_THROW((void)T::load(file.path(), raw_X, raw_D), std::invalid_argument);
            }
        }
    });

    // One wrong column among right ones: its index and its scale
    Path<lars::CTSolverLARS> path(d, {.normalize = true, .intercept = false}, /*T_stop=*/2);
    path.solver->save(file.path());
    path.X.col(4).setZero();
    path.X(2, 4) = 5.0;
    EXPECT_EQ(refusal_of<lars::CTSolverLARS>(file.path(), path.X_map, path.D_map),
              "CTLARS: load(): X must hold the columns as the solver standardized them before save(). Got: column 4 "
              "(0-based) with the scale 5 instead of 1.");
}

/** @brief Returns the refusal of @p solver to bind X and D again, or an empty text when it takes them. */
template <typename T>
std::string refusal_to_reconnect(T& solver, MatMap& X, MatMap& D) {
    try {
        solver.reconnect(X, D);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

/** @brief reconnect() refuses raw columns as load() does, for a solver that gave X and D back and for a loaded one,
 *  each matrix alone and with the number that shows it. The solver stays as it was. Then it takes the standardized
 *  columns, and its path is the one of a solver that never gave them back, bit for bit. The wrappers take any
 *  columns. */
TEST(CTSolverStandardizedFile, ReconnectRefusesRawColumnsAndGoesOnWithTheStandardizedOnes) {
    const lg::ScopedWarningsOff quiet(true);
    const Design d = design_with_noise(4);
    const TemporaryFile file;
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        for (const CTSolverOptions& options : all_standardizations()) {
            SCOPED_TRACE(NameOfASolver::GetName<T>(0) + ", " + text_of(options));
            Path<T> one(d, options, /*T_stop=*/1);
            Path<T> path(d, options, /*T_stop=*/1);
            ct::MatrixXcd X = path.X, D = path.D, raw_X = d.X, raw_D = d.D;
            MatMap X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols());
            MatMap raw_X_map(raw_X.data(), X.rows(), X.cols()), raw_D_map(raw_D.data(), D.rows(), D.cols());
            path.solver->save(file.path());
            T loaded = T::load(file.path(), X_map, D_map);
            path.solver->restore();

            one.solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
            const std::string tag = NameOfASolver::GetName<T>(0) + ": reconnect(): ";
            const std::string why = std::string(" must hold the columns as the solver standardized them. Got: column 0 "
                                                "(0-based) with ") + (options.normalize ? "the scale " : "a mean of ");
            for (T* solver : {path.solver.get(), &loaded}) {
                if constexpr (is_a_wrapper<T>) {
                    EXPECT_EQ(refusal_to_reconnect(*solver, raw_X_map, raw_D_map), "");
                } else {
                    const std::string of_X = refusal_to_reconnect(*solver, raw_X_map, D_map);
                    const std::string of_D = refusal_to_reconnect(*solver, X_map, raw_D_map);
                    EXPECT_TRUE(of_X.starts_with(tag + "X" + why)) << of_X;
                    EXPECT_TRUE(of_D.starts_with(tag + "D" + why)) << of_D;
                    if (solver != &loaded) {
                        EXPECT_THROW(solver->execute_step(/*T_stop=*/2, /*early_stop=*/true), std::logic_error);
                    }
                    EXPECT_EQ(refusal_to_reconnect(*solver, X_map, D_map), "");
                }
                solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
                EXPECT_EQ(solver->get_actions(), one.solver->get_actions());
                EXPECT_TRUE(solver->get_beta_path().dense() == one.solver->get_beta_path().dense());
            }
        }
    });
}

/** @brief A saved residual has one entry per row of the system: the data rows, and in CT-ENET one row more per column.
 *  A state with another residual is refused before the solver binds anything. */
TEST(CTSolverStandardizedFile, ReconnectRefusesAResidualThatDoesNotFitTheSystem) {
    const Design d = design_with_noise(7);
    const auto refusal_without_the_last_entry = [&]<typename T>(std::type_identity<T>) {
        struct Opened : T {
            using T::T;
            using T::r_;
        };
        Path<Opened> path(d, reader_options(), /*T_stop=*/1);
        path.solver->r_.conservativeResize(path.solver->r_.size() - 1);
        return refusal_to_reconnect(*path.solver, path.X_map, path.D_map);
    };
    EXPECT_EQ(refusal_without_the_last_entry(std::type_identity<lars::CTSolverLARS>{}),
              "CTLARS: reconnect(): the saved residual has 29 entries, and the system of X and D has 30.");
    EXPECT_EQ(refusal_without_the_last_entry(std::type_identity<lars::CTSolverENET>{}),
              "CTENET: reconnect(): the saved residual has 53 entries, and the system of X and D has 54.");
}

/** @brief What reconnect() cannot see: a reader knows no scale, so it takes raw columns, and a standardized matrix of
 *  other data has the scale and the mean that a writer asks for. */
TEST(CTSolverStandardizedFile, ReconnectDoesNotSeeAnotherStandardizedMatrixNorAnyColumnOfAReader) {
    Design d = design_with_noise(5), other = design_with_noise(6);
    Path<lars::CTSolverLARS> reader(d, reader_options(), /*T_stop=*/1);
    MatMap X_map(other.X.data(), other.X.rows(), other.X.cols()), D_map(other.D.data(), other.D.rows(), other.D.cols());
    EXPECT_EQ(refusal_to_reconnect(*reader.solver, X_map, D_map), "");

    Path<lars::CTSolverLARS> writer(d, CTSolverOptions{}, /*T_stop=*/1);
    Path<lars::CTSolverLARS> writer_of_the_other(other, CTSolverOptions{}, /*T_stop=*/1);
    writer.solver->restore();
    EXPECT_NE(refusal_to_reconnect(*writer.solver, X_map, D_map), "");
    EXPECT_EQ(refusal_to_reconnect(*writer.solver, writer_of_the_other.X_map, writer_of_the_other.D_map), "");
}

/** @brief The columns that a solver standardized load again and the path goes on as one that was never saved, bit for
 *  bit. Also where the mean is 1e10 times the spread: its rounding leaves a mean of about 1e-6 in a right column. */
TEST(CTSolverStandardizedFile, StandardizedColumnsLoadAndThePathGoesOn) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    for (const double offset : {0.0, 1e10}) {
        Design d = design_with_noise(2);
        d.X.array() += offset;
        d.D.array() += offset;
        for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
            for (const CTSolverOptions& options : all_standardizations()) {
                SCOPED_TRACE(::testing::Message() << NameOfASolver::GetName<T>(0) << ", " << text_of(options)
                                                  << ", offset " << offset);
                Path<T> one(d, options, /*T_stop=*/1);
                Path<T> saved(d, options, /*T_stop=*/1);
                saved.solver->save(file.path());
                ASSERT_EQ(refusal_of<T>(file.path(), saved.X_map, saved.D_map), "");
                T loaded = T::load(file.path(), saved.X_map, saved.D_map);
                one.solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
                loaded.execute_step(/*T_stop=*/0, /*early_stop=*/false);
                EXPECT_EQ(loaded.get_actions(), one.solver->get_actions());
                EXPECT_TRUE(loaded.get_beta_path().dense() == one.solver->get_beta_path().dense());
            }
        });
    }
}

/** @brief A column without variation, which the solver dropped, has neither the scale 1 nor the mean 0 of the others.
 *  It is left out, in X and in D, so the file loads. */
TEST(CTSolverStandardizedFile, ADroppedColumnIsNoRawColumn) {
    const TemporaryFile file;
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        for (const CTSolverOptions& options : all_standardizations()) {
            SCOPED_TRACE(NameOfASolver::GetName<T>(0) + ", " + text_of(options));
            Design d = design_with_noise(3);
            const ct::Scalar constant = options.intercept ? ct::Scalar(0.1, 0.2) : ct::Scalar(0.0, 0.0);
            d.X.col(5).setConstant(constant);
            d.D.col(1).setConstant(constant);
            Path<T> path(d, options, /*T_stop=*/2);
            ASSERT_EQ(path.solver->get_dropped_indices(), (std::vector<std::size_t>{5, 13}));
            path.solver->save(file.path());
            EXPECT_EQ(refusal_of<T>(file.path(), path.X_map, path.D_map), "");
        }
    });
}

/** @brief A file whose flags ask for scales that it does not hold is refused by load() of every solver, before the
 *  columns are compared with them. */
TEST(CTSolverStandardizedFile, FlagsThatDoNotFitTheScalesAreRefused) {
    const CTSolverOptions options{.normalize = false, .intercept = true, .lambda2 = 0.5};
    const TemporaryFile file;
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        SCOPED_TRACE(NameOfASolver::GetName<T>(0));
        Path<T> path(design_with_noise(1), options, /*T_stop=*/2);
        path.solver->save(file.path());
        std::string bytes = bytes_of(file.path());
        // normalize, intercept, precentered and verbose, the scaling mode, and the size of the means of X
        const std::string flags = bytes_of_the_number(std::array<bool, 4>{false, true, false, options.verbose}) +
                                  bytes_of_the_number(std::int32_t{0}) + bytes_of_the_number(std::uint64_t{12}) +
                                  bytes_of_the_number(std::uint64_t{1});
        const std::size_t at = bytes.find(flags);
        ASSERT_NE(at, std::string::npos);
        bytes[at] = '\1';
        write_file(file.path(), bytes);
        EXPECT_EQ(refusal_of<T>(file.path(), path.X_map, path.D_map),
                  start_of_a_refusal(*path.solver, file.path()) +
                      "the field X_scales_ holds a value that no solver with p = 12 and L = 12 writes.");
    });
}

/** @brief A file whose tie band no solver writes is refused by load() of every solver, by the rule of the constructor
 *  and with the name of the field: a width that is NaN and a floor of 1. A wrapper holds the band twice, its own and
 *  the one of its inner solver, and either one is refused. X, D and y keep their bits. */
TYPED_TEST(CTSolverPathEnd, AFileWithATieBandThatNoSolverWritesIsRefused) {
    const Design d = design_with_refused_columns(1);
    CTSolverOptions options = reader_options();
    options.exch_tie_alpha = 0.25;
    options.exch_tie_floor = 0.75;
    Path<TypeParam> path(d, options, /*T_stop=*/2);
    const TemporaryFile file;
    path.solver->save(file.path());
    const std::string whole = bytes_of(file.path());
    const std::string band = bytes_of_the_pair(0.25, 0.75);

    struct Damage { double alpha, floor; std::string field; };
    const std::array<Damage, 2> damages{Damage{std::numeric_limits<double>::quiet_NaN(), 0.75, "exch_tie_alpha_"},
                                        Damage{0.25, 1.0, "exch_tie_floor_"}};
    const std::string expected = path.solver->solver_type_to_string() + ": load() of '" + file.path() +
                                 "': the file is cut, damaged or of another solver: the field ";
    int bands = 0;
    for (std::size_t at = whole.find(band); at != std::string::npos; at = whole.find(band, at + 1)) {
        ++bands;
        for (const Damage& damage : damages) {
            std::string damaged = whole;
            damaged.replace(at, band.size(), bytes_of_the_pair(damage.alpha, damage.floor));
            write_file(file.path(), damaged);
            EXPECT_EQ(refusal_of<TypeParam>(file.path(), path.X_map, path.D_map),
                      expected + damage.field + " holds a value that no solver with p = 12 and L = 12 writes.");
        }
    }
    EXPECT_EQ(bands, is_a_wrapper<TypeParam> ? 2 : 1);
    EXPECT_TRUE(path.X == d.X && path.D == d.D && path.y == d.y);
    write_file(file.path(), whole);
    EXPECT_EQ(refusal_of<TypeParam>(file.path(), path.X_map, path.D_map), "");
}

/** @brief Every file names the solver that wrote it, and a solver takes the files of its own kind alone. On all 36
 *  pairs of a file and a solver a foreign file is refused with both names, by load() and by a load into a solver
 *  that exists, which keeps its state. A file that is none of a solver is refused too. */
TEST(CTSolverForeignFile, ASolverTakesTheFilesOfItsOwnKindAlone) {
    const lg::ScopedWarningsOff quiet(true);
    const Design d = design_with_refused_columns(1);
    const CTSolverOptions options{.normalize = false, .intercept = false, .lambda2 = 0.5};
    const TemporaryFile file;
    struct Saved { std::string name, bytes; };
    std::vector<Saved> files;
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        files.push_back({NameOfASolver::GetName<T>(0), archive_of(*Path<T>(d, options, /*T_stop=*/2).solver)});
    });
    ASSERT_EQ(files.size(), 6u);

    // Which files load() takes
    std::vector<std::string> foreign_files_taken;
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        const std::string own = NameOfASolver::GetName<T>(0);
        Path<T> path(d, options, /*T_stop=*/1);
        for (const Saved& saved : files) {
            write_file(file.path(), saved.bytes);
            const bool taken = refusal_of<T>(file.path(), path.X_map, path.D_map).empty();
            if (saved.name == own) {
                EXPECT_TRUE(taken) << own;
            } else if (taken) {
                foreign_files_taken.push_back(saved.name + " into " + own);
            }
        }
    });
    ASSERT_EQ(foreign_files_taken, std::vector<std::string>{});

    // What the refusals say, and what they leave
    for_each_solver(AllSolvers{}, [&]<typename T>(std::type_identity<T>) {
        const std::string own = NameOfASolver::GetName<T>(0);
        const std::string why = own + ": load() of '" + file.path() +
                                "': the file is cut, damaged or of another solver: the file ";
        Path<T> path(d, options, /*T_stop=*/1);
        const std::string before = archive_of(*path.solver);
        for (const Saved& saved : files) {
            SCOPED_TRACE("the file of " + saved.name + " into " + own);
            if (saved.name == own) {
                Path<T> target(d, options, /*T_stop=*/1);
                load_into(*target.solver, saved.bytes);
                EXPECT_TRUE(archive_of(*target.solver) == saved.bytes);
                continue;
            }
            write_file(file.path(), saved.bytes);
            EXPECT_EQ(refusal_of<T>(file.path(), path.X_map, path.D_map),
                      why + "was written by " + saved.name + ", not by " + own + ".");
            EXPECT_THROW(load_into(*path.solver, saved.bytes), std::runtime_error);
            EXPECT_TRUE(archive_of(*path.solver) == before) << "the solver that was to take the file";
        }
        write_file(file.path(), "These lines are no file of a solver.\n");
        EXPECT_EQ(refusal_of<T>(file.path(), path.X_map, path.D_map), why + "names no solver.");
    });
}



// ========================================================================================
// The informed elastic nets above their bound of active columns
// ========================================================================================

/** @brief The tests of the two informed elastic nets on full paths with more columns than their bound. */
template <typename T>
class CTSolverInformedPathEnd : public ::testing::Test {};

using InformedSolvers = ::testing::Types<lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverInformedPathEnd, InformedSolvers, NameOfASolver);

/** @brief With a ridge the columns of an informed elastic net have the rank n - ic + (groups that hold an active
 *  column), with ic = 1 on centered data, a dummy being in the group of its variable. A full path never holds
 *  more active columns than that, it ends at least squares, and no coefficient runs away: the true ones are at
 *  most 2 and the largest of 36,000 such paths is 94. With one column above the rank a path ended above 1e6. */
TYPED_TEST(CTSolverInformedPathEnd, AFullPathEndsAtTheRankOfItsColumns) {
    struct Size { Eigen::Index n, p, L, group; };
    for (const Size& z : {Size{20, 40, 40, 4}, Size{16, 10, 20, 1}}) {
        for (const double rho : {0.0, 0.7}) {
            for (const bool centered : {false, true}) {
                for (std::uint64_t seed = 1; seed <= 4; ++seed) {
                    const Design d = design_above_the_bound(z.n, z.p, z.L, rho, centered, seed);
                    for (const double lambda2 : {0.01, 0.5, 10.0}) {
                        SCOPED_TRACE(::testing::Message() << "n " << z.n << ", rho " << rho << ", centered " << centered
                                                          << ", seed " << seed << ", lambda2 " << lambda2);
                        CTSolverOptions options = reader_options();
                        options.lambda2 = lambda2;
                        options.precentered = centered;
                        const Path<TypeParam> path(d, options, /*T_stop=*/0, z.group);

                        std::vector<char> held(static_cast<std::size_t>((z.p + z.group - 1) / z.group), 0);
                        for (const std::size_t j : path.solver->get_actives()) {
                            held[(j % static_cast<std::size_t>(z.p)) / static_cast<std::size_t>(z.group)] = 1;
                        }
                        const std::size_t rows = static_cast<std::size_t>(z.n) - (centered ? 1u : 0u);
                        const auto groups_held = static_cast<std::size_t>(std::ranges::count(held, 1));
                        EXPECT_LE(path.solver->get_num_actives(), rows + groups_held);
                        const std::vector<double>& rss = path.solver->get_rss();
                        EXPECT_LE(rss.back(), 1e-16 * rss.front());

                        double largest = 0.0;
                        for (std::size_t k = 0; k < path.solver->get_rss().size(); ++k) {
                            const ct::VectorXcd beta = path.solver->get_beta(static_cast<int>(k));
                            largest = std::max(largest, beta.cwiseAbs().maxCoeff());
                        }
                        EXPECT_LT(largest, 1e3);
                    }
                }
            }
        }
    }
}

}  // namespace ctrex::test::ctsolvers::ad::path_end
