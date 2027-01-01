// The two pairs of elastic-net solvers: a solver by row augmentation, the wrapper, behaves as its native twin in
// everything that a caller sees. One harness runs both solvers of a pair on the same inputs and compares every
// getter. The tests beside it hold what a comparison of paths does not show: columns without variation, refusals,
// warnings and tags, a wrapper without data, and the archive.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cereal/archives/portable_binary.hpp>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace bufreg = ctrex::utils::buffer_registry;
namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fpc = ctrex::utils::fp_classify;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
namespace omp_utils = ctrex::utils::openmp;
using ctrex::ctsolvers::ad::CTSolverBase;
using ctrex::ctsolvers::ad::CTSolverOptions;
using ctrex::ctsolvers::ad::CTSolverScalingMode;

namespace ctrex::test::ctsolvers::ad::pairs {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

constexpr double inf_value = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

/** @brief The largest deviation of a value in a pair, relative to the scale that its check names. */
constexpr double value_tolerance = 1e-9;

/** @brief The largest deviation of a knot in a pair, relative to the first knot. */
constexpr double knot_tolerance = 1e-11;

// ------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------

/** @brief A design matrix, a dummy matrix and a response. */
struct Design {
    ct::MatrixXcd X;
    ct::MatrixXcd D;
    ct::VectorXcd y;
};

/** @brief Complex Gaussian columns with means far from 0 and unequal spreads. */
ct::MatrixXcd shifted_columns(Eigen::Index n, Eigen::Index p, std::uint64_t seed, ct::Scalar shift) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        const double t = static_cast<double>(j % 20);
        M.col(j) *= 0.6 + 0.15 * t;
        M.col(j).array() += shift + ct::Scalar(0.2 * t, -0.1 * t);
    }
    return M;
}

/** @brief A raw design with four active variables, one in each of the first four groups, noise and an intercept.
 *  @p p is at least 16. */
Design raw_design(Eigen::Index n, Eigen::Index p, Eigen::Index num_dummies) {
    Design d{shifted_columns(n, p, 15, ct::Scalar(3.0, 1.0)),
             shifted_columns(n, num_dummies, 1015, ct::Scalar(-2.0, 1.5)), {}};
    ct::MatrixXcd noise(n, 1);
    dummygen::generate_dummies(noise, static_cast<std::size_t>(n), 1, 2015);
    d.y = ct::Scalar(2.0, 1.0) * d.X.col(0) - 1.5 * d.X.col(5) + ct::Scalar(0.0, 1.0) * d.X.col(10) +
          0.8 * d.X.col(15) + 1.5 * noise.col(0);
    d.y.array() += ct::Scalar(10.0, -4.0);
    return d;
}

/** @brief The design with more rows than columns: n = 60, p = 20 and one layer of dummies. */
const Design& low_design() {
    static const Design design = raw_design(60, 20, 20);
    return design;
}

/** @brief The design with more columns than rows: n = 30, p = 20 and two layers of dummies. */
const Design& high_design() {
    static const Design design = raw_design(30, 20, 40);
    return design;
}

/** @brief Centers every column and divides it by the scale of the mode. */
ct::MatrixXcd standardized(ct::MatrixXcd M, CTSolverScalingMode mode, bool center = true, bool scale = true) {
    const double factor =
        mode == CTSolverScalingMode::ZSCORE ? std::sqrt(static_cast<double>(M.rows() - 1)) : 1.0;
    for (Eigen::Index j = 0; j < M.cols(); ++j) {
        if (center) { M.col(j).array() -= M.col(j).mean(); }
        if (scale) { M.col(j) /= M.col(j).norm() / factor; }
    }
    return M;
}

/** @brief The design as a caller prepares it for a reader: centered, scaled, and with a centered response. */
Design prepared(const Design& raw, CTSolverScalingMode mode) {
    Design d{standardized(raw.X, mode), standardized(raw.D, mode), raw.y};
    d.y.array() -= d.y.mean();
    return d;
}

/** @brief The columns that with_columns_without_variation() spoils, in unified indices for p = 20. */
const std::vector<std::size_t> columns_without_variation{6, 17, 22, 29};

/** @brief The design with a zero and a constant column in X (6 and 17) and in D (2 and 9). The mean of the
 *  constant in X is rounded, so centering leaves a residue in that column. A solver that does not center keeps the
 *  constant columns, and two of them are proportional: with @p centering false D has none. */
Design with_columns_without_variation(Design d, bool centering = true) {
    d.X.col(6).setZero();
    d.X.col(17).setConstant(ct::Scalar(700.7, -1100.3));
    d.D.col(2).setZero();
    if (centering) { d.D.col(9).setConstant(ct::Scalar(-3.0, 2.0)); }
    return d;
}

/** @brief The options with these flags and this lambda2. */
CTSolverOptions options_of(bool normalize, bool intercept, double lambda2) {
    return CTSolverOptions{.normalize = normalize, .intercept = intercept, .lambda2 = lambda2};
}

/** @brief The options of a reader on data that the caller prepared. */
CTSolverOptions precentered_reader(double lambda2) {
    CTSolverOptions options = options_of(/*normalize=*/false, /*intercept=*/false, lambda2);
    options.precentered = true;
    return options;
}

/** @brief The two flags that make a writer of a native solver. */
struct Flags {
    bool normalize;
    bool intercept;
};
constexpr std::array<Flags, 3> writer_flags{Flags{false, true}, Flags{true, false}, Flags{true, true}};
constexpr std::array<Flags, 4> every_flags{Flags{false, false}, Flags{false, true}, Flags{true, false},
                                           Flags{true, true}};
constexpr std::array<CTSolverScalingMode, 2> both_modes{CTSolverScalingMode::L2, CTSolverScalingMode::ZSCORE};

/** @brief The options as the text of a trace. */
std::string describe(const CTSolverOptions& options) {
    std::ostringstream text;
    text << std::boolalpha << "normalize = " << options.normalize << ", intercept = " << options.intercept
         << ", precentered = " << options.precentered << ", scaling = "
         << (options.scaling_mode == CTSolverScalingMode::L2 ? "L2" : "ZSCORE") << ", lambda2 = " << options.lambda2;
    return text.str();
}

/** @brief True when two arrays hold the same bits. */
template <typename Matrix>
bool same_bits(const Matrix& A, const Matrix& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           (A.size() == 0 ||
            std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(typename Matrix::Scalar)) == 0);
}

/** @brief True when two sequences of numbers hold the same bits. */
template <typename Number>
bool same_bits(const std::vector<Number>& a, const std::vector<Number>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Number)) == 0);
}

/** @brief The data of one solver with their maps, and the data as they were. */
struct Problem {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    const ct::MatrixXcd X0, D0;
    const ct::VectorXcd y0;
    MatMap X_map, D_map;
    VecMap y_map;

    explicit Problem(const Design& d)
        : X(d.X), D(d.D), y(d.y), X0(d.X), D0(d.D), y0(d.y), X_map(X.data(), X.rows(), X.cols()),
          D_map(D.data(), D.rows(), D.cols()), y_map(y.data(), y.size()) {}

    // The maps point into the members
    Problem(const Problem&) = delete;
    Problem& operator=(const Problem&) = delete;

    /** @brief Returns whether X, D and y hold the bits they had. */
    bool keeps_its_bits() const { return same_bits(X, X0) && same_bits(D, D0) && same_bits(y, y0); }

    /** @brief Returns whether a live solver holds X, D or y. */
    bool is_claimed() const {
        return bufreg::is_claimed(X.data()) || bufreg::is_claimed(D.data()) || bufreg::is_claimed(y.data());
    }
};

// ------------------------------------------------------------------------------------------------
// Solvers
// ------------------------------------------------------------------------------------------------

/** @brief The solvers that take groups. */
template <typename T>
constexpr bool is_informed = std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The tag in front of every text of a solver of type T. */
template <typename T>
std::string tag_of() {
    if constexpr (std::is_same_v<T, lars::CTSolverENET>) { return "CTENET"; }
    if constexpr (std::is_same_v<T, lars::CTSolverENETAug>) { return "CTENETAug"; }
    if constexpr (std::is_same_v<T, lars::CTSolverIENET>) { return "CTIENET"; }
    if constexpr (std::is_same_v<T, lars::CTSolverIENETAug>) { return "CTIENETAug"; }
}

/** @brief Builds a solver of type T, with groups of four neighbours for an informed elastic net. */
template <typename T>
std::unique_ptr<T> make_solver(Problem& c, const CTSolverOptions& options) {
    if constexpr (is_informed<T>) {
        Eigen::VectorXi groups(c.X.cols());
        for (Eigen::Index j = 0; j < c.X.cols(); ++j) { groups(j) = static_cast<int>(j / 4); }
        return std::make_unique<T>(c.X_map, c.D_map, c.y_map, groups, options);
    } else {
        return std::make_unique<T>(c.X_map, c.D_map, c.y_map, options);
    }
}

/** @brief A solver with a getter of its knots. */
template <typename T>
concept ReportsItsKnots = requires(const T& solver) {
    { solver.get_lambda() } -> std::convertible_to<std::vector<double>>;
};

/** @brief A solver with a getter of the mixing parameter. */
template <typename T>
concept ReportsAlpha = requires(const T& solver) {
    { solver.get_alpha() } -> std::convertible_to<double>;
};

/** @brief CT-ENET and CT-ENET-Aug. */
struct PairEN {
    using Native = lars::CTSolverENET;
    using Wrapper = lars::CTSolverENETAug;
    static constexpr const char* name = "EN";
};

/** @brief CT-IENET and CT-IENET-Aug. */
struct PairIEN {
    using Native = lars::CTSolverIENET;
    using Wrapper = lars::CTSolverIENETAug;
    static constexpr const char* name = "IEN";
};

/** @brief Names a typed test by its pair. */
struct NameOfAPair {
    template <typename Pair>
    static std::string GetName(int) { return Pair::name; }
};

/** @brief Names a typed test by its solver. */
struct NameOfASolver {
    template <typename T>
    static std::string GetName(int) { return tag_of<T>(); }
};

/** @brief A file of the running test, removed at the end. The name holds the test and two random numbers, so
 *  neither two tests nor two builds that run at the same time share a file. */
class TemporaryFile {
public:
    TemporaryFile() {
        const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
        std::random_device device;
        const std::string first = std::to_string(device());
        const std::string second = std::to_string(device());
        std::string name = std::string("ctrex_pairs_") + test->test_suite_name() + "_" + test->name() + "_" + first +
                           "_" + second + ".bin";
        std::replace(name.begin(), name.end(), '/', '_');
        path_ = ::testing::TempDir() + name;
    }
    ~TemporaryFile() { std::remove(path_.c_str()); }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    /** @brief Returns the path of the file. */
    const std::string& path() const { return path_; }

private:
    std::string path_;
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

/** @brief Reads the tie band of a solver, its width and its floor, which has no getter. */
struct TieBand : CTSolverBase {
    static std::pair<double, double> of(const CTSolverBase& solver) {
        return {solver.*(&TieBand::exch_tie_alpha_), solver.*(&TieBand::exch_tie_floor_)};
    }
};

/** @brief Writes @p bytes into a file. */
void write_file(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// ------------------------------------------------------------------------------------------------
// The state of a solver
// ------------------------------------------------------------------------------------------------

/** @brief What the getters of a solver return. A getter that the solver does not have leaves no value. */
struct State {
    std::size_t num_steps{0};
    std::vector<std::vector<int>> actions;
    std::vector<std::size_t> actives, inactives, dropped, active_dummies, dof;
    ct::MatrixXcd path;                 // get_beta_path()
    ct::MatrixXcd betas;                // get_beta(k) of every step
    ct::VectorXcd last_beta;            // get_beta(-1)
    std::vector<ct::Scalar> intercepts; // get_intercept(k) of every step, then get_intercept(-1)
    std::vector<double> rss, r2, cp, cp_of_a_variance;
    ct::VectorXcd residuals;
    std::optional<std::vector<double>> knots;
    std::optional<double> alpha;
    std::vector<std::string> warnings;
    std::mt19937 engine;
    double lambda2{0.0};
};

/** @brief Reads every getter of a solver. */
template <typename T>
State state_of(const T& solver) {
    State s;
    s.num_steps = solver.get_num_steps();
    s.actions = solver.get_actions();
    s.actives = solver.get_actives();
    s.inactives = solver.get_inactives();
    s.dropped = solver.get_dropped_indices();
    s.active_dummies = solver.get_active_dummy_indices();
    s.dof = solver.get_dof();
    s.path = solver.get_beta_path().dense();
    s.betas.resize(s.path.rows(), s.path.cols());
    for (Eigen::Index k = 0; k < s.path.cols(); ++k) {
        s.betas.col(k) = solver.get_beta(static_cast<int>(k));
        s.intercepts.push_back(solver.get_intercept(static_cast<int>(k)));
    }
    s.last_beta = solver.get_beta(-1);
    s.intercepts.push_back(solver.get_intercept(-1));
    s.rss = solver.get_rss();
    s.r2 = solver.get_r2();
    s.cp = solver.get_cp();
    s.cp_of_a_variance = solver.get_cp(2.5);
    s.residuals = solver.get_residuals();
    if constexpr (ReportsItsKnots<T>) { s.knots = solver.get_lambda(); }
    if constexpr (ReportsAlpha<T>) { s.alpha = solver.get_alpha(); }
    s.warnings = solver.get_warnings();
    s.engine = solver.get_rng();
    s.lambda2 = solver.get_lambda2();
    return s;
}

/** @brief Returns the names of the getters whose values differ in a bit. */
std::vector<std::string> differing_getters(const State& a, const State& b) {
    std::vector<std::string> names;
    const auto note = [&names](bool equal, const char* name) { if (!equal) { names.emplace_back(name); } };
    note(a.num_steps == b.num_steps, "get_num_steps()");
    note(a.actions == b.actions, "get_actions()");
    note(a.actives == b.actives, "get_actives()");
    note(a.inactives == b.inactives, "get_inactives()");
    note(a.dropped == b.dropped, "get_dropped_indices()");
    note(a.active_dummies == b.active_dummies, "get_active_dummy_indices()");
    note(a.dof == b.dof, "get_dof()");
    note(same_bits(a.path, b.path), "get_beta_path()");
    note(same_bits(a.betas, b.betas) && same_bits(a.last_beta, b.last_beta), "get_beta()");
    note(same_bits(a.intercepts, b.intercepts), "get_intercept()");
    note(same_bits(a.rss, b.rss), "get_rss()");
    note(same_bits(a.r2, b.r2), "get_r2()");
    note(same_bits(a.cp, b.cp) && same_bits(a.cp_of_a_variance, b.cp_of_a_variance), "get_cp()");
    note(same_bits(a.residuals, b.residuals), "get_residuals()");
    note(a.knots.has_value() == b.knots.has_value() &&
             (!a.knots.has_value() || same_bits(*a.knots, *b.knots)), "get_lambda()");
    note(a.alpha == b.alpha, "get_alpha()");
    note(a.warnings == b.warnings, "get_warnings()");
    note(a.engine == b.engine, "get_rng()");
    note(a.lambda2 == b.lambda2, "get_lambda2()");
    return names;
}

const std::vector<std::string> no_getter{};

// ------------------------------------------------------------------------------------------------
// The harness: both solvers of a pair on the same inputs
// ------------------------------------------------------------------------------------------------

/** @brief The checks of many runs. A failure states how many checks of each name differ, and shows the first runs
 *  of each with the size of the deviation. */
class PairReport {
public:
    /** @brief Counts a check of a run, with a text for the case that the pair differs. */
    void record(const std::string& run, const std::string& check, bool equal, const std::string& detail) {
        const auto at = std::find_if(tallies_.begin(), tallies_.end(),
                                     [&check](const Tally& tally) { return tally.check == check; });
        Tally& tally = at != tallies_.end() ? *at : tallies_.emplace_back(Tally{check, 0, 0, {}});
        ++tally.runs;
        if (equal) { return; }
        ++tally.differing;
        if (tally.examples.size() < examples_per_check) { tally.examples.push_back(run + " | " + detail); }
    }

    /** @brief Fails the running test when a check differs. */
    void expect_that_the_pair_agrees() const {
        EXPECT_FALSE(tallies_.empty()) << "no pair was run";
        std::ostringstream text;
        bool differs = false;
        for (const Tally& tally : tallies_) {
            if (tally.differing == 0) { continue; }
            differs = true;
            text << "\n" << tally.check << " differs in " << tally.differing << " of " << tally.runs << " runs:";
            for (const std::string& example : tally.examples) { text << "\n    " << example; }
        }
        if (differs) { ADD_FAILURE() << "the wrapper differs from its native twin" << text.str(); }
    }

private:
    static constexpr std::size_t examples_per_check = 3;

    struct Tally {
        std::string check;
        std::size_t runs;
        std::size_t differing;
        std::vector<std::string> examples;
    };
    std::vector<Tally> tallies_;
};

/** @brief The checks of one run of a pair. */
class RunChecks {
public:
    RunChecks(PairReport& report, std::string run) : report_(report), run_(std::move(run)) {}

    /** @brief Compares two values that must be equal. */
    template <typename Value>
    void same(const std::string& check, const Value& native, const Value& wrapper) {
        std::string detail;
        if (native != wrapper) { detail = "native " + text(native) + ", wrapper " + text(wrapper); }
        report_.record(run_, check, native == wrapper, detail);
    }

    /** @brief Compares the first @p count values of two sequences, relative to @p scale. A NaN equals a NaN. */
    template <typename Number>
    void close(const std::string& check, const std::vector<Number>& native, const std::vector<Number>& wrapper,
               std::size_t count, double scale, double tolerance) {
        if (native.size() < count || wrapper.size() < count) {
            report_.record(run_, check, false,
                           "native " + std::to_string(native.size()) + " values, wrapper " +
                               std::to_string(wrapper.size()) + ", compared " + std::to_string(count));
            return;
        }
        double largest = 0.0;
        std::size_t at = 0;
        for (std::size_t k = 0; k < count; ++k) {
            const bool native_is_nan = fpc::isnan(std::abs(native[k]));
            const bool wrapper_is_nan = fpc::isnan(std::abs(wrapper[k]));
            double deviation = 0.0;
            if (native_is_nan != wrapper_is_nan) {
                deviation = std::numeric_limits<double>::max();
            } else if (!native_is_nan) {
                deviation = std::abs(native[k] - wrapper[k]) / scale;
            }
            if (deviation > largest) { largest = deviation; at = k; }
        }
        std::ostringstream detail;
        if (largest > tolerance) {
            detail << "deviation " << largest << " at entry " << at << ", allowed " << tolerance << ": native "
                   << native[at] << ", wrapper " << wrapper[at];
        }
        report_.record(run_, check, largest <= tolerance, detail.str());
    }

    /** @brief Compares one value, relative to @p scale. */
    template <typename Number>
    void close(const std::string& check, Number native, Number wrapper, double scale, double tolerance) {
        close(check, std::vector<Number>{native}, std::vector<Number>{wrapper}, 1, scale, tolerance);
    }

    /** @brief Records a getter that the wrapper does not have. */
    void missing(const std::string& check, const std::string& getter) {
        report_.record(run_, check, false, "the wrapper has no " + getter);
    }

private:
    static std::string text(std::size_t value) { return std::to_string(value); }
    template <typename Value>
    static std::string text(const std::vector<Value>& values) {
        std::ostringstream out;
        out << "{";
        for (std::size_t k = 0; k < values.size(); ++k) {
            out << (k > 0 ? ", " : "");
            if constexpr (std::is_same_v<Value, std::vector<int>>) {
                out << text(values[k]);
            } else {
                out << values[k];
            }
        }
        out << "}";
        return out.str();
    }

    PairReport& report_;
    std::string run_;
};

/** @brief The first @p count entries of a sequence, or all of a shorter one. */
template <typename Value>
std::vector<Value> head(const std::vector<Value>& values, std::size_t count) {
    return {values.begin(), values.begin() + static_cast<std::ptrdiff_t>(std::min(count, values.size()))};
}

/** @brief The entries of a matrix as a sequence, column by column. */
std::vector<ct::Scalar> entries(const ct::MatrixXcd& M) { return {M.data(), M.data() + M.size()}; }

/** @brief The values in rising order. */
std::vector<std::size_t> sorted(std::vector<std::size_t> values) {
    std::sort(values.begin(), values.end());
    return values;
}

/** @brief The largest modulus of the first @p count values, a NaN left out, and at least @p least. */
template <typename Number>
double largest_modulus(const std::vector<Number>& values, std::size_t count, double least) {
    double largest = least;
    for (std::size_t k = 0; k < std::min(count, values.size()); ++k) {
        const double modulus = std::abs(values[k]);
        if (!fpc::isnan(modulus)) { largest = std::max(largest, modulus); }
    }
    return largest;
}

/** @brief Returns the bound step of a native path: the first step whose nonzero coefficients reach n - iota, plus
 *  the number of groups with a nonzero member for the informed pair at lambda2 > 0. Returns 0 when there is none,
 *  as for the EN pair at lambda2 > 0. From this step on rounding decides, so nothing is compared there. */
template <typename Pair>
std::size_t bound_step(const ct::MatrixXcd& path, Eigen::Index n, Eigen::Index p, const CTSolverOptions& options) {
    constexpr bool informed = is_informed<typename Pair::Native>;
    if (options.lambda2 > 0.0 && !informed) { return 0; }
    const std::size_t rank = static_cast<std::size_t>(n) - (options.intercept || options.precentered ? 1u : 0u);
    for (Eigen::Index k = 1; k < path.cols(); ++k) {
        std::size_t nonzeros = 0;
        std::set<Eigen::Index> groups;
        for (Eigen::Index j = 0; j < path.rows(); ++j) {
            if (path(j, k) == ct::Scalar(0.0, 0.0)) { continue; }
            ++nonzeros;
            groups.insert((j % p) / 4);
        }
        if (nonzeros >= rank + (options.lambda2 > 0.0 ? groups.size() : 0u)) { return static_cast<std::size_t>(k); }
    }
    return 0;
}

/** @brief Compares the states of a pair after the same run. With a bound step the comparison ends at the step
 *  before it, and the getters of the last step are left out. */
template <typename Pair>
void compare_pair(RunChecks& checks, const State& native, const State& wrapper, const Design& design,
                  const CTSolverOptions& options) {
    const std::size_t n = static_cast<std::size_t>(design.X.rows());
    const std::size_t at_bound = bound_step<Pair>(native.path, design.X.rows(), design.X.cols(), options);
    const std::size_t steps = at_bound > 0 ? at_bound - 1 : native.num_steps;
    const std::size_t entries_per_step = static_cast<std::size_t>(native.path.rows());

    // The steps and the sets
    checks.same("actions", head(native.actions, steps), head(wrapper.actions, steps));
    checks.same("dof", head(native.dof, steps + 1), head(wrapper.dof, steps + 1));
    if (at_bound == 0) {
        checks.same("num_steps", native.num_steps, wrapper.num_steps);
        checks.same("actives", sorted(native.actives), sorted(wrapper.actives));
        checks.same("inactives", sorted(native.inactives), sorted(wrapper.inactives));
        checks.same("active_dummies", sorted(native.active_dummies), sorted(wrapper.active_dummies));
        checks.same("dropped", native.dropped, wrapper.dropped);
        checks.same("warnings", native.warnings, wrapper.warnings);
    }

    // The coefficients and the intercept of every step
    const std::vector<ct::Scalar> native_path = entries(native.path), wrapper_path = entries(wrapper.path);
    const std::size_t compared = (steps + 1) * entries_per_step;
    const double largest_coefficient = largest_modulus(native_path, compared, 1e-300);
    checks.close("path", native_path, wrapper_path, compared, largest_coefficient, value_tolerance);
    checks.close("beta", entries(native.betas), entries(wrapper.betas), compared, largest_coefficient,
                 value_tolerance);
    checks.close("beta_is_the_path_column", wrapper_path, entries(wrapper.betas),
                 std::min(compared, wrapper_path.size()), largest_coefficient, 1e-12);
    checks.close("intercept", native.intercepts, wrapper.intercepts, steps + 1,
                 largest_modulus(native.intercepts, steps + 1, 1.0), value_tolerance);

    // The statistics of the n data rows
    checks.same("statistics_per_step", std::vector<std::size_t>(4, wrapper.num_steps + 1),
                std::vector<std::size_t>{wrapper.rss.size(), wrapper.r2.size(), wrapper.dof.size(), wrapper.cp.size()});
    const double first_rss = native.rss.front();
    checks.close("rss", native.rss, wrapper.rss, steps + 1, first_rss, value_tolerance);
    checks.close("r2", native.r2, wrapper.r2, steps + 1, 1.0, value_tolerance);
    checks.close("cp", native.cp, wrapper.cp, steps + 1, largest_modulus(native.cp, steps + 1, 1e-300),
                 value_tolerance);
    checks.close("cp_of_a_variance", native.cp_of_a_variance, wrapper.cp_of_a_variance, steps + 1,
                 largest_modulus(native.cp_of_a_variance, steps + 1, 1e-300), value_tolerance);
    checks.same("rows_of_the_residuals", n, static_cast<std::size_t>(wrapper.residuals.size()));

    // The knots
    if (wrapper.knots.has_value()) {
        checks.same("number_of_knots", wrapper.num_steps, wrapper.knots->size());
        checks.close("knots", *native.knots, *wrapper.knots, steps, native.knots->front(), knot_tolerance);
    } else {
        checks.missing("knots", "get_lambda()");
    }

    // The getters of the last step
    if (at_bound > 0) { return; }
    checks.close("last_beta", entries(native.last_beta), entries(wrapper.last_beta), entries_per_step,
                 largest_coefficient, value_tolerance);
    checks.close("last_intercept", native.intercepts.back(), wrapper.intercepts.back(),
                 largest_modulus(native.intercepts, steps + 1, 1.0), value_tolerance);
    checks.close("residuals", entries(native.residuals), entries(wrapper.residuals), n, std::sqrt(first_rss),
                 value_tolerance);
    checks.close("squared_residuals_are_the_rss", wrapper.rss.back(), wrapper.residuals.squaredNorm(), first_rss,
                 value_tolerance);
    if (native.alpha.has_value()) {
        if (!wrapper.alpha.has_value()) {
            checks.missing("alpha", "get_alpha()");
            return;
        }
        // The native solver follows lambda1 by a recursion and the wrapper reads the level. A tolerance above the
        // machine epsilon moves the two apart by 10 tol of the first knot, times the slope of alpha in lambda1.
        double allowed = value_tolerance;
        if (options.tol > ct::epsilon && options.lambda2 > 0.0) {
            const double slope = (1.0 - *native.alpha) * (1.0 - *native.alpha) / options.lambda2;
            allowed = std::max(allowed, 10.0 * options.tol * (1.0 + slope * native.knots->front()));
        }
        checks.close("alpha", *native.alpha, *wrapper.alpha, 1.0, allowed);
    }
}

/** @brief The runs of the harness. */
enum class Run { to_3, to_8, full, from_2_to_4, loaded, loaded_into_a_built_solver };

/** @brief Returns the name of a run. */
std::string name_of(Run run) {
    switch (run) {
        case Run::to_3: return "T = 3";
        case Run::to_8: return "T = 8";
        case Run::full: return "full path";
        case Run::from_2_to_4: return "T = 2, then 4";
        case Run::loaded: return "saved at T = 2, loaded by load(), T = 4";
        case Run::loaded_into_a_built_solver: return "saved at T = 2, loaded into a built solver, T = 4";
    }
    return "?";
}

/** @brief Runs a solver of type T on its own copy of the data and returns its state. */
template <typename T>
State run_solver(const Design& design, const CTSolverOptions& options, Run run, const TemporaryFile& file) {
    Problem c(design);
    const std::unique_ptr<T> solver = make_solver<T>(c, options);
    switch (run) {
        case Run::to_3: solver->execute_step(3, true); return state_of(*solver);
        case Run::to_8: solver->execute_step(8, true); return state_of(*solver);
        case Run::full: solver->execute_step(0, false); return state_of(*solver);
        case Run::from_2_to_4:
            solver->execute_step(2, true);
            solver->execute_step(4, true);
            return state_of(*solver);
        case Run::loaded: {
            // The saver stays alive: a loaded native solver reads X and D as the saver standardized them
            solver->execute_step(2, true);
            solver->save(file.path());
            T loaded = T::load(file.path(), c.X_map, c.D_map);
            loaded.execute_step(4, true);
            return state_of(loaded);
        }
        case Run::loaded_into_a_built_solver: {
            solver->execute_step(2, true);
            Problem other(design);
            const std::unique_ptr<T> built = make_solver<T>(other, options);
            built->execute_step(1, true);
            load_into(*built, archive_of(*solver));
            built->execute_step(4, true);
            return state_of(*built);
        }
    }
    return {};
}

/** @brief The inputs of a group of runs: a name, the data, and the options without lambda2. */
struct Inputs {
    std::string name;
    Design design;
    CTSolverOptions options;
};

/** @brief Runs both solvers of a pair on every input, at lambda2 0, 0.1 and 1 and in every run of the harness, and
 *  expects that they agree in every getter. */
template <typename Pair>
void expect_that_the_pair_agrees(const std::vector<Inputs>& all_inputs) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    PairReport report;
    for (const Inputs& inputs : all_inputs) {
        for (const double lambda2 : {0.0, 0.1, 1.0}) {
            CTSolverOptions options = inputs.options;
            options.lambda2 = lambda2;
            for (const Run run : {Run::to_3, Run::to_8, Run::full, Run::from_2_to_4, Run::loaded,
                                  Run::loaded_into_a_built_solver}) {
                const State native = run_solver<typename Pair::Native>(inputs.design, options, run, file);
                const State wrapper = run_solver<typename Pair::Wrapper>(inputs.design, options, run, file);
                std::ostringstream name;
                name << Pair::name << " | " << inputs.name << ", n = " << inputs.design.X.rows() << " | "
                     << describe(options) << " | " << name_of(run);
                RunChecks checks(report, name.str());
                compare_pair<Pair>(checks, native, wrapper, inputs.design, options);
            }
        }
    }
    report.expect_that_the_pair_agrees();
}

// ------------------------------------------------------------------------------------------------
// Refusals, warnings and progress lines
// ------------------------------------------------------------------------------------------------

/** @brief Expects that @p call throws an Exception, and nothing derived from it, with the text @p expected. */
template <typename Exception, typename Call>
void expect_refusal(Call&& call, const std::string& expected) {
    try {
        call();
        ADD_FAILURE() << "nothing was refused, expected: " << expected;
    } catch (const std::exception& e) {
        EXPECT_EQ(std::string(e.what()), expected);
        EXPECT_EQ(typeid(e), typeid(Exception)) << e.what();
    }
}

/** @brief Expects that the constructor of T refuses the design with the std::invalid_argument @p expected: X, D and
 *  y keep their bits, and no solver holds them. */
template <typename T>
void expect_refused_construction(const Design& design, const CTSolverOptions& options, const std::string& expected) {
    SCOPED_TRACE(describe(options));
    Problem c(design);
    expect_refusal<std::invalid_argument>([&] { (void)make_solver<T>(c, options); }, expected);
    EXPECT_TRUE(c.keeps_its_bits());
    EXPECT_FALSE(c.is_claimed());
}

/** @brief The recorded warning about a column without variation. */
std::string drop_warning(std::size_t j) {
    return "column " + std::to_string(j) + " (0-based) has a variance below the tolerance and was dropped.";
}

/** @brief The recorded warnings about these columns without variation. */
std::vector<std::string> drop_warnings(const std::vector<std::size_t>& columns) {
    std::vector<std::string> texts;
    for (const std::size_t j : columns) { texts.push_back(drop_warning(j)); }
    return texts;
}

/** @brief The texts behind the tag of a solver, as they are printed. */
std::vector<std::string> behind_the_tag(const std::string& tag, std::vector<std::string> texts) {
    for (std::string& text : texts) { text.insert(0, tag + ": "); }
    return texts;
}

/** @brief The progress lines of the library while an instance lives. */
class ProgressLines {
public:
    ProgressLines() {
        lines().clear();
        lg::InfoChannel::instance().set_receiver([](const std::string& line) { lines().push_back(line); });
    }
    ~ProgressLines() { lg::InfoChannel::instance().set_receiver(nullptr); }
    ProgressLines(const ProgressLines&) = delete;
    ProgressLines& operator=(const ProgressLines&) = delete;

    /** @brief Returns the store of the lines: a receiver is a plain function, so it has no state of its own. */
    static std::vector<std::string>& lines() {
        static std::vector<std::string> store;
        return store;
    }
};

const std::vector<std::string> no_text{};

}  // namespace


/** @brief The tests of a pair. */
template <typename Pair>
class CTSolverPairs : public ::testing::Test {};

using BothPairs = ::testing::Types<PairEN, PairIEN>;
TYPED_TEST_SUITE(CTSolverPairs, BothPairs, NameOfAPair);

/** @brief The tests of the solvers by row augmentation. */
template <typename T>
class CTSolverWrappers : public ::testing::Test {};

using BothWrappers = ::testing::Types<lars::CTSolverENETAug, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverWrappers, BothWrappers, NameOfASolver);


// ------------------------------------------------------------------------------------------------
// One route: every getter as the twin
// ------------------------------------------------------------------------------------------------

/** @brief On data that the caller centered and scaled, both solvers read them as given and count the intercept. */
TYPED_TEST(CTSolverPairs, AgreeOnPreparedData) {
    std::vector<Inputs> inputs;
    for (const Design* raw : {&low_design(), &high_design()}) {
        for (const CTSolverScalingMode mode : both_modes) {
            CTSolverOptions options = precentered_reader(0.0);
            options.scaling_mode = mode;
            inputs.push_back({"prepared data", prepared(*raw, mode), options});
        }
    }
    expect_that_the_pair_agrees<TypeParam>(inputs);
}

/** @brief On raw data the wrapper applies normalize, intercept, precentered and the scaling mode to its copies as
 *  the native solver does in place: all eight combinations of the flags. */
TYPED_TEST(CTSolverPairs, AgreeOnRawDataUnderEveryFlag) {
    std::vector<Inputs> inputs;
    for (const Design* raw : {&low_design(), &high_design()}) {
        for (const CTSolverScalingMode mode : both_modes) {
            for (const Flags& flags : every_flags) {
                for (const bool precentered : {false, true}) {
                    CTSolverOptions options = options_of(flags.normalize, flags.intercept, 0.0);
                    options.precentered = precentered;
                    options.scaling_mode = mode;
                    inputs.push_back({"raw data", *raw, options});
                }
            }
        }
    }
    expect_that_the_pair_agrees<TypeParam>(inputs);
}

/** @brief A tolerance of 1e-6 or 1e-4 in the options is the one of both solvers. With 1e-4 the paths end by the level
 *  that a full step would leave, which each form reads in a system of its own. */
TYPED_TEST(CTSolverPairs, AgreeAtALargerTolerance) {
    std::vector<Inputs> inputs;
    for (const Design* raw : {&low_design(), &high_design()}) {
        for (const CTSolverScalingMode mode : both_modes) {
            for (const auto& [name, tol] : {std::pair{"prepared data, tol = 1e-6", 1e-6},
                                            std::pair{"prepared data, tol = 1e-4", 1e-4}}) {
                CTSolverOptions options = precentered_reader(0.0);
                options.scaling_mode = mode;
                options.tol = tol;
                inputs.push_back({name, prepared(*raw, mode), options});
            }
        }
    }
    expect_that_the_pair_agrees<TypeParam>(inputs);
}

/** @brief With columns without variation in X and in D both solvers drop the same columns and run the same path
 *  over the others. Without centering a constant column is no column without variation and stays. */
TYPED_TEST(CTSolverPairs, AgreeOnDataWithColumnsWithoutVariation) {
    std::vector<Inputs> inputs;
    for (const Design* raw : {&low_design(), &high_design()}) {
        for (const CTSolverScalingMode mode : both_modes) {
            for (const Flags& flags : writer_flags) {
                CTSolverOptions options = options_of(flags.normalize, flags.intercept, 0.0);
                options.scaling_mode = mode;
                inputs.push_back({"columns without variation", with_columns_without_variation(*raw, flags.intercept),
                                  options});
            }
        }
    }
    expect_that_the_pair_agrees<TypeParam>(inputs);
}

/** @brief A wrapper works on copies: under every flag X, D and y of the caller keep their bits and are held by
 *  nobody, restore() does nothing, and the path goes on after it. */
TYPED_TEST(CTSolverWrappers, TheDataOfTheCallerAreNeitherWrittenNorHeld) {
    for (const Flags& flags : every_flags) {
        for (const double lambda2 : {0.0, 0.5}) {
            const CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(low_design());
            const auto expect_untouched = [&c](const TypeParam& solver, const char* when) {
                EXPECT_TRUE(c.keeps_its_bits()) << when;
                EXPECT_FALSE(c.is_claimed()) << when;
                EXPECT_FALSE(solver.holds_preprocessed()) << when;
            };
            {
                const auto solver = make_solver<TypeParam>(c, options);
                expect_untouched(*solver, "after the construction");
                solver->execute_step(/*T_stop=*/1, /*early_stop=*/true);
                expect_untouched(*solver, "after a step");
                const State before = state_of(*solver);
                solver->restore();
                expect_untouched(*solver, "after restore()");
                EXPECT_EQ(differing_getters(before, state_of(*solver)), no_getter);
                solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
                EXPECT_GT(solver->get_num_steps(), before.num_steps) << "the path goes on after restore()";
            }
            EXPECT_TRUE(c.keeps_its_bits()) << "after the destruction";
        }
    }
}


// ------------------------------------------------------------------------------------------------
// Columns without variation and the tolerance
// ------------------------------------------------------------------------------------------------

/** @brief The inner solver starts with the columns that the wrapper dropped: they are no candidates, keep the
 *  coefficient 0 on the full path, and give one warning each. All other columns enter. */
TYPED_TEST(CTSolverWrappers, AColumnWithoutVariationStaysOutOfTheInnerProblem) {
    const lg::ScopedWarningsOff quiet(true);
    const std::vector<std::size_t> zero_columns{6, 22};
    for (const Flags& flags : writer_flags) {
        const Design design = with_columns_without_variation(low_design(), flags.intercept);
        const std::vector<std::size_t>& dropped = flags.intercept ? columns_without_variation : zero_columns;
        std::vector<std::size_t> varying;
        for (std::size_t j = 0; j < 40; ++j) {
            if (std::find(dropped.begin(), dropped.end(), j) == dropped.end()) { varying.push_back(j); }
        }
        for (const double lambda2 : {0.0, 0.5}) {
            const CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(design);
            const auto solver = make_solver<TypeParam>(c, options);
            EXPECT_EQ(solver->get_dropped_indices(), dropped) << "before the first step";
            EXPECT_EQ(solver->get_inactives(), varying) << "before the first step";
            EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped));

            solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
            const ct::MatrixXcd path = solver->get_beta_path().dense();
            for (const std::size_t j : dropped) {
                EXPECT_EQ(path.row(static_cast<Eigen::Index>(j)).cwiseAbs().maxCoeff(), 0.0) << "column " << j;
            }
            EXPECT_EQ(sorted(solver->get_actives()), varying);
            EXPECT_EQ(solver->get_dropped_indices(), dropped) << "after the full path";
            EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped)) << "one warning for each column";
        }
    }
}

/** @brief The tolerance of the options reaches the standardization of the copies at every lambda2: a column that
 *  varies by 1e-6 around a large mean is dropped at the tolerance 1e-6 by a solver that centers, and kept at the
 *  default tolerance and without centering. The native twin drops the same. */
TYPED_TEST(CTSolverPairs, TheToleranceOfTheOptionsDecidesWhichColumnsAreDropped) {
    const lg::ScopedWarningsOff quiet(true);
    Design design = low_design();
    const auto nearly_constant = [](const ct::MatrixXcd& M, Eigen::Index j) -> ct::VectorXcd {
        return (1e-6 * M.col(j)).array() + ct::Scalar(700.7, -1100.3);
    };
    design.X.col(3) = nearly_constant(low_design().X, 3);
    design.D.col(7) = nearly_constant(low_design().D, 7);

    const auto check = [&design]<typename T>(const CTSolverOptions& options, const std::vector<std::size_t>& dropped) {
        SCOPED_TRACE(tag_of<T>() + ", " + describe(options) + ", tol = " + std::to_string(options.tol));
        Problem c(design);
        const auto solver = make_solver<T>(c, options);
        EXPECT_EQ(solver->get_dropped_indices(), dropped);
        EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped));
        EXPECT_EQ(solver->get_inactives().size(), 40u - dropped.size());
    };
    for (const Flags& flags : writer_flags) {
        for (const double lambda2 : {0.0, 0.5}) {
            CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
            check.template operator()<typename TypeParam::Native>(options, {});
            check.template operator()<typename TypeParam::Wrapper>(options, {});
            options.tol = 1e-6;
            const std::vector<std::size_t> dropped =
                flags.intercept ? std::vector<std::size_t>{3, 27} : std::vector<std::size_t>{};
            check.template operator()<typename TypeParam::Native>(options, dropped);
            check.template operator()<typename TypeParam::Wrapper>(options, dropped);
        }
    }
}

namespace {

/** @brief The tolerance at which the near copy of design_with_a_near_copy() counts as collinear. */
constexpr double tolerance_of_the_near_copy = 1e-4;

/** @brief The low design with a constant column 17 and with a column 1 that is close to column 0: the share of it
 *  outside of column 0 is 2e-5, below the tolerance 1e-4. The response lies between the two, closer to column 0,
 *  which enters first. Column 1 joins when the level fell by a fifth, and is refused there as collinear. The rest
 *  of the response is orthogonal to both, so it does not move that step. */
Design design_with_a_near_copy() {
    Design d = low_design();
    d.X.col(1) = low_design().X.col(0) + 4e-3 * low_design().X.col(1);
    d.X.col(17).setConstant(ct::Scalar(700.7, -1100.3));
    const ct::MatrixXcd both = standardized(d.X.leftCols(2), CTSolverScalingMode::L2);
    const ct::VectorXcd first = both.col(0);
    const ct::VectorXcd second = (both.col(1) - first * first.dot(both.col(1))).normalized();
    d.y.array() -= d.y.mean();
    d.y -= first * first.dot(d.y);
    d.y -= second * second.dot(d.y);
    d.y += 60.0 * both.col(0) + 40.0 * both.col(1);
    return d;
}

/** @brief The options of a run on design_with_a_near_copy(). At this tolerance the near copy counts as an exact one,
 *  and the tie seed draws column 0, so column 1 is the refused one. */
CTSolverOptions options_of_the_near_copy(double lambda2) {
    CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
    options.tol = tolerance_of_the_near_copy;
    options.tie_seed = 3;
    return options;
}

/** @brief The values of lambda2 at which the near copy is collinear for a solver of type T: 0, and any for an
 *  informed elastic net, whose penalty row is the same for two columns of one group. */
template <typename T>
std::vector<double> lambda2_values_of_the_near_copy() {
    return is_informed<T> ? std::vector<double>{0.0, 0.5} : std::vector<double>{0.0};
}

const std::string warning_of_the_near_copy =
    "variable 1 (0-based) is collinear with the active set and was refused.";

}  // namespace

/** @brief The columns that the wrapper dropped stand in front of the refusals of the inner solver, in the drop set
 *  and in the warnings, also when the refused variable has the smaller index. */
TYPED_TEST(CTSolverPairs, TheRefusalsOfTheInnerSolverFollowTheDropsOfTheWrapper) {
    const lg::ScopedWarningsOff quiet(true);
    const Design design = design_with_a_near_copy();
    const auto check = [&design]<typename T>(double lambda2) {
        const CTSolverOptions options = options_of_the_near_copy(lambda2);
        SCOPED_TRACE(tag_of<T>() + ", " + describe(options));
        Problem c(design);
        const auto solver = make_solver<T>(c, options);
        EXPECT_EQ(solver->get_dropped_indices(), std::vector<std::size_t>{17});
        solver->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        ASSERT_GE(solver->get_num_steps(), 2u);
        EXPECT_EQ(solver->get_actions()[0], std::vector<int>{1});
        EXPECT_EQ(solver->get_actions()[1], std::vector<int>{-2});
        EXPECT_EQ(solver->get_dropped_indices(), (std::vector<std::size_t>{17, 1}));
        EXPECT_EQ(solver->get_warnings(), (std::vector<std::string>{drop_warning(17), warning_of_the_near_copy}));
    };
    for (const double lambda2 : lambda2_values_of_the_near_copy<typename TypeParam::Native>()) {
        check.template operator()<typename TypeParam::Native>(lambda2);
        check.template operator()<typename TypeParam::Wrapper>(lambda2);
    }
}

/** @brief Without a penalty the native solver, its wrapper and the loaded forms of both draw one of two exact copies
 *  as CT-LARS does. With a penalty none of them draws, so the tie seed changes nothing. */
TYPED_TEST(CTSolverPairs, AnExactCopyIsDrawnWithoutAPenaltyAlone) {
    const lg::ScopedWarningsOff quiet(true);
    Design design = design_with_a_near_copy();
    design.X.col(1) = design.X.col(0);
    const TemporaryFile file;
    const auto options_at = [](double lambda2, int tie_seed) {
        CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
        options.tie_seed = tie_seed;
        return options;
    };
    const auto actions_of = [](auto& solver) {
        solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        return solver.get_actions();
    };
    const auto check = [&]<typename T>(const CTSolverOptions& options, const std::vector<std::vector<int>>& expected) {
        SCOPED_TRACE(tag_of<T>() + ", " + describe(options) + ", tie seed " + std::to_string(options.tie_seed));
        Problem c(design);
        const auto solver = make_solver<T>(c, options);
        solver->save(file.path());
        T loaded = T::load(file.path(), c.X_map, c.D_map);
        EXPECT_EQ(actions_of(loaded), expected) << "after load()";
        EXPECT_EQ(actions_of(*solver), expected);
    };
    Problem r(design);
    const auto with_a_penalty = actions_of(*make_solver<typename TypeParam::Native>(r, options_at(0.5, 0)));

    std::set<int> first_picks;
    for (int tie_seed = 0; tie_seed < 16; ++tie_seed) {
        Problem c(design);
        lars::CTSolverLARS plain(c.X_map, c.D_map, c.y_map, options_at(0.0, tie_seed));
        const auto of_lars = actions_of(plain);
        first_picks.insert(of_lars.at(0).at(0));
        check.template operator()<typename TypeParam::Native>(options_at(0.0, tie_seed), of_lars);
        check.template operator()<typename TypeParam::Wrapper>(options_at(0.0, tie_seed), of_lars);
        check.template operator()<typename TypeParam::Native>(options_at(0.5, tie_seed), with_a_penalty);
        check.template operator()<typename TypeParam::Wrapper>(options_at(0.5, tie_seed), with_a_penalty);
    }
    EXPECT_EQ(first_picks, (std::set<int>{1, 2}));
}

/** @brief set_tolerance() reaches the wrapper and its inner solver, also through the base class: a tolerance far
 *  above every correlation ends the path where it stands, and alpha is 1 because lambda1 + lambda2 lies below it. */
TYPED_TEST(CTSolverPairs, SetToleranceEndsThePathOfBothSolvers) {
    const auto check = []<typename T>(double lambda2) {
        const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
        SCOPED_TRACE(tag_of<T>() + ", " + describe(options));
        Problem c(low_design());
        const auto solver = make_solver<T>(c, options);
        solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        const std::size_t steps = solver->get_num_steps();
        static_cast<CTSolverBase&>(*solver).set_tolerance(1e6);
        solver->execute_step(/*T_stop=*/4, /*early_stop=*/true);
        EXPECT_EQ(solver->get_num_steps(), steps);
        if constexpr (ReportsAlpha<T>) {
            EXPECT_EQ(solver->get_alpha(), 1.0);
        } else if constexpr (!is_informed<T>) {
            ADD_FAILURE() << tag_of<T>() << " has no get_alpha()";
        }
    };
    for (const double lambda2 : {0.0, 0.5}) {
        check.template operator()<typename TypeParam::Native>(lambda2);
        check.template operator()<typename TypeParam::Wrapper>(lambda2);
    }
}


// ------------------------------------------------------------------------------------------------
// Entries that are not finite
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief The refusal of an entry of X or D by the wrapper T. */
template <typename T>
std::string refusal_of_an_entry(const std::string& matrix, Eigen::Index row, Eigen::Index column,
                                const std::string& number) {
    const std::string j = std::to_string(column);
    return tag_of<T>() + ": " + matrix + "(" + std::to_string(row) + ", " + j +
           ") is not finite (NaN or Inf in the real or imaginary part; 0-based indices). Got: " + number +
           ". The solver standardizes a copy of " + matrix + ", which turns that column into NaN: clean or impute "
           "column " + j + " before constructing the solver, or construct it with normalize = false and intercept "
           "= false.";
}

/** @brief The refusal of an entry of y by the solver T. */
template <typename T>
std::string refusal_of_an_entry_of_y(Eigen::Index row, const std::string& number) {
    return tag_of<T>() + ": y(" + std::to_string(row) + ") is not finite (NaN or Inf in the real or imaginary part; "
           "0-based index). Got: " + number + ". Clean or impute this entry before constructing the solver.";
}

}  // namespace

/** @brief A wrapper that centers or scales refuses a NaN or an infinity in X and in D at every lambda2, with the
 *  indices of the caller and under its own tag, before anything is written or held. */
TYPED_TEST(CTSolverWrappers, AnEntryOfTheDesignThatIsNotFiniteIsRefused) {
    for (const Flags& flags : writer_flags) {
        for (const double lambda2 : {0.0, 0.5}) {
            const CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
            Design wrong_X = low_design();
            wrong_X.X(5, 2) = ct::Scalar(1.5, nan_value);
            expect_refused_construction<TypeParam>(wrong_X, options,
                                                   refusal_of_an_entry<TypeParam>("X", 5, 2, "(1.5, NaN)"));
            Design infinite_X = low_design();
            infinite_X.X(59, 19) = ct::Scalar(-inf_value, 0.25);
            expect_refused_construction<TypeParam>(infinite_X, options,
                                                   refusal_of_an_entry<TypeParam>("X", 59, 19, "(-Inf, 0.25)"));
            Design wrong_D = low_design();
            wrong_D.D(0, 6) = ct::Scalar(inf_value, -2.0);
            expect_refused_construction<TypeParam>(wrong_D, options,
                                                   refusal_of_an_entry<TypeParam>("D", 0, 6, "(Inf, -2)"));
        }
    }
}

/** @brief A wrapper that centers or scales refuses a NaN or an infinity in the response at every lambda2. */
TYPED_TEST(CTSolverWrappers, AResponseThatIsNotFiniteIsRefused) {
    for (const Flags& flags : writer_flags) {
        for (const double lambda2 : {0.0, 0.5}) {
            const CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
            Design wrong = low_design();
            wrong.y(17) = ct::Scalar(1.5, nan_value);
            expect_refused_construction<TypeParam>(wrong, options,
                                                   refusal_of_an_entry_of_y<TypeParam>(17, "(1.5, NaN)"));
            wrong = low_design();
            wrong.y(59) = ct::Scalar(-inf_value, -2.0);
            expect_refused_construction<TypeParam>(wrong, options,
                                                   refusal_of_an_entry_of_y<TypeParam>(59, "(-Inf, -2)"));
        }
    }
}

/** @brief A wrapper names the entry that its twin names: the first one of X column by column, then the first one of
 *  D, then the first one of y. */
TYPED_TEST(CTSolverPairs, TheFirstEntryThatIsNotFiniteIsNamed) {
    using Native = typename TypeParam::Native;
    using Wrapper = typename TypeParam::Wrapper;
    const ct::Scalar bad(nan_value, 0.5);
    Design design = low_design();
    design.y(3) = design.y(41) = bad;
    const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, 0.5);
    // The text of a native solver up to the number, which the wrapper shares behind its own tag
    const auto expect_the_entry = [&](const std::string& entry, const std::string& wrapper_text) {
        Problem c(design);
        try {
            (void)make_solver<Native>(c, options);
            ADD_FAILURE() << "the native solver took " << entry;
        } catch (const std::invalid_argument& e) {
            EXPECT_EQ(std::string(e.what()).rfind(tag_of<Native>() + ": " + entry + " is not finite", 0), 0u)
                << e.what();
        }
        expect_refused_construction<Wrapper>(design, options, wrapper_text);
    };
    expect_the_entry("y(3)", refusal_of_an_entry_of_y<Wrapper>(3, "(NaN, 0.5)"));
    design.D(50, 4) = design.D(2, 11) = bad;
    expect_the_entry("D(50, 4)", refusal_of_an_entry<Wrapper>("D", 50, 4, "(NaN, 0.5)"));
    design.X(30, 2) = design.X(5, 4) = bad;
    expect_the_entry("X(30, 2)", refusal_of_an_entry<Wrapper>("X", 30, 2, "(NaN, 0.5)"));
}

/** @brief A wrapper with both flags off checks no entry, as a reader does, also on precentered data. */
TYPED_TEST(CTSolverWrappers, WithoutTheTwoFlagsNoEntryIsChecked) {
    for (const bool precentered : {false, true}) {
        for (const double lambda2 : {0.0, 0.5}) {
            CTSolverOptions options = options_of(/*normalize=*/false, /*intercept=*/false, lambda2);
            options.precentered = precentered;
            SCOPED_TRACE(describe(options));
            Design design = low_design();
            design.X(5, 2) = ct::Scalar(1.5, nan_value);
            design.D(0, 6) = ct::Scalar(inf_value, 0.0);
            design.y(17) = ct::Scalar(0.0, -inf_value);
            Problem c(design);
            EXPECT_NO_THROW((void)make_solver<TypeParam>(c, options));
            EXPECT_TRUE(c.keeps_its_bits());
        }
    }
}


// ------------------------------------------------------------------------------------------------
// The getters beside the path
// ------------------------------------------------------------------------------------------------

/** @brief Before the first step a solver of a pair has no knot, and alpha is 1. */
TYPED_TEST(CTSolverPairs, BeforeTheFirstStepThereIsNoKnotAndAlphaIsOne) {
    const auto check = []<typename T>(double lambda2) {
        SCOPED_TRACE(tag_of<T>() + ", lambda2 = " + std::to_string(lambda2));
        Problem c(low_design());
        const auto solver = make_solver<T>(c, options_of(/*normalize=*/true, /*intercept=*/true, lambda2));
        if constexpr (ReportsItsKnots<T>) {
            EXPECT_TRUE(solver->get_lambda().empty());
        } else {
            ADD_FAILURE() << tag_of<T>() << " has no get_lambda()";
        }
        if constexpr (ReportsAlpha<T>) {
            EXPECT_EQ(solver->get_alpha(), 1.0);
        } else if constexpr (!is_informed<T>) {
            ADD_FAILURE() << tag_of<T>() << " has no get_alpha()";
        }
    };
    for (const double lambda2 : {0.0, 0.5}) {
        check.template operator()<typename TypeParam::Native>(lambda2);
        check.template operator()<typename TypeParam::Wrapper>(lambda2);
    }
}

/** @brief At every step the intercept is the mean of y minus the means of the raw columns times the coefficients of
 *  get_beta(), a product without a conjugate. Without an intercept 0 comes back for any step. */
TYPED_TEST(CTSolverWrappers, TheInterceptBelongsToTheRawDataAndTheCoefficientsOfItsStep) {
    for (const bool normalize : {false, true}) {
        for (const double lambda2 : {0.0, 0.1, 1.0}) {
            CTSolverOptions options = options_of(normalize, /*intercept=*/true, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(low_design());
            {
                const auto solver = make_solver<TypeParam>(c, options);
                solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
                const int last = static_cast<int>(solver->get_num_steps());
                ASSERT_GE(last, 2);
                for (int step = 0; step <= last; ++step) {
                    const ct::VectorXcd beta = solver->get_beta(step);
                    ct::Scalar expected = c.y0.mean();
                    for (Eigen::Index j = 0; j < 20; ++j) {
                        expected -= c.X0.col(j).mean() * beta(j) + c.D0.col(j).mean() * beta(20 + j);
                    }
                    EXPECT_LE(std::abs(solver->get_intercept(step) - expected), 1e-10) << "step " << step;
                }
                EXPECT_EQ(solver->get_intercept(-1), solver->get_intercept(last));
            }
            for (const bool precentered : {false, true}) {
                options.intercept = false;
                options.precentered = precentered;
                const auto solver = make_solver<TypeParam>(c, options);
                solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
                for (const int step : {-2, -1, 0, 1, 999}) {
                    EXPECT_EQ(solver->get_intercept(step), ct::Scalar(0.0, 0.0)) << "step " << step;
                }
            }
        }
    }
}

/** @brief A wrapper refuses a step outside of the path in the words of its twin and under its own tag, in
 *  get_intercept() and in get_beta(), at every lambda2, also after a load. */
TYPED_TEST(CTSolverPairs, AStepOutsideOfThePathIsRefused) {
    const TemporaryFile file;
    const auto expect_the_refusals = []<typename T>(const T& solver) {
        const int last = static_cast<int>(solver.get_num_steps());
        ASSERT_GE(last, 2);
        for (const int step : {last + 1, 999, -2}) {
            const std::string rest = "step must be in [0, " + std::to_string(last) +
                                     "], or -1 for the last step. Got: " + std::to_string(step);
            expect_refusal<std::out_of_range>([&] { (void)solver.get_intercept(step); },
                                              tag_of<T>() + ": get_intercept(): " + rest);
            expect_refusal<std::out_of_range>([&] { (void)solver.get_beta(step); },
                                              tag_of<T>() + ": get_beta(): " + rest);
        }
    };
    const auto check = [&]<typename T>(const CTSolverOptions& options) {
        SCOPED_TRACE(tag_of<T>() + ", " + describe(options));
        Problem c(low_design());
        const auto solver = make_solver<T>(c, options);
        solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        expect_the_refusals(*solver);
        solver->save(file.path());
        expect_the_refusals(T::load(file.path(), c.X_map, c.D_map));
    };
    for (const bool normalize : {false, true}) {
        for (const double lambda2 : {0.0, 0.5}) {
            const CTSolverOptions options = options_of(normalize, /*intercept=*/true, lambda2);
            check.template operator()<typename TypeParam::Native>(options);
            check.template operator()<typename TypeParam::Wrapper>(options);
        }
    }
}

namespace {

/** @brief Prepared data on which the first step draws from the tie engine without a tie: the second dummy is the
 *  first one plus 4e-5 of another column, so their correlations with y, about 3, differ by 2e-6. All others are
 *  far below. */
Design design_with_two_dummies_in_one_band() {
    Design d = prepared(low_design(), CTSolverScalingMode::L2);
    d.D.col(1) = d.D.col(0) + 4e-5 * d.D.col(1);
    d.D.col(1) /= d.D.col(1).norm();
    d.y = 3.0 * d.D.col(0) + 0.05 * d.X.col(2);
    return d;
}

/** @brief The options for design_with_two_dummies_in_one_band(): the tolerance 1e-5 counts both dummies as candidates
 *  of the first step, since the band of a tie is the tolerance times the largest correlation, and T_stop = 1
 *  leaves one of them by a draw. */
CTSolverOptions options_of_the_band(long long tie_seed) {
    CTSolverOptions options = precentered_reader(0.5);
    options.tol = 1e-5;
    options.tie_seed = tie_seed;
    return options;
}

}  // namespace

/** @brief get_rng() of a wrapper is the engine that draws, also through the base class: it starts at the tie seed,
 *  moves with a draw as the one of the native twin does, and comes back with the archive. */
TYPED_TEST(CTSolverPairs, TheEngineOfAWrapperIsTheOneThatDraws) {
    const Design design = design_with_two_dummies_in_one_band();
    const TemporaryFile file;
    const auto engine_of = [](const CTSolverBase& solver) { return solver.get_rng(); };
    std::set<std::size_t> survivors;
    for (const std::uint32_t seed : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}) {
        SCOPED_TRACE("seed " + std::to_string(seed));
        Problem a(design), b(design), c(design);
        const auto native = make_solver<typename TypeParam::Native>(a, options_of_the_band(seed));
        const auto wrapper = make_solver<typename TypeParam::Wrapper>(b, options_of_the_band(seed));
        EXPECT_TRUE(engine_of(*wrapper) == std::mt19937(seed)) << "the engine of the tie seed";
        native->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        wrapper->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        ASSERT_FALSE(engine_of(*native) == std::mt19937(seed)) << "the step draws";
        EXPECT_TRUE(engine_of(*wrapper) == engine_of(*native)) << "the engine moved with the draw";
        ASSERT_EQ(wrapper->get_active_dummy_indices().size(), 1u);
        EXPECT_EQ(wrapper->get_active_dummy_indices(), native->get_active_dummy_indices());
        survivors.insert(wrapper->get_active_dummy_indices().front());

        // The setter seeds the same engine, through the base class
        const auto by_setter = make_solver<typename TypeParam::Wrapper>(c, options_of_the_band(99));
        static_cast<CTSolverBase&>(*by_setter).set_tie_seed(seed);
        EXPECT_TRUE(engine_of(*by_setter) == std::mt19937(seed)) << "the engine of set_tie_seed()";
        by_setter->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        EXPECT_TRUE(engine_of(*by_setter) == engine_of(*native)) << "the draw after set_tie_seed()";

        wrapper->save(file.path());
        const auto loaded = TypeParam::Wrapper::load(file.path(), b.X_map, b.D_map);
        EXPECT_TRUE(engine_of(loaded) == engine_of(*native)) << "the engine of a loaded wrapper";
    }
    EXPECT_EQ(survivors, (std::set<std::size_t>{20, 21})) << "the seed decides which dummy is left";
}

namespace {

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

/** @brief Returns the largest team that the regions of the library ran on during @p call. */
template <typename Call>
int largest_team_during(Call&& call) {
    omp_utils::team_probe::enable(true);
    omp_utils::team_probe::reset();
    call();
    const int team = omp_utils::team_probe::max_team();
    omp_utils::team_probe::enable(false);
    omp_utils::team_probe::reset();
    return team;
}

/** @brief The number of columns of X, and of D, that vary in long_design_with_few_varying_columns(). */
constexpr std::size_t num_varying = 20;

/** @brief A design of 2,000 x 500 entries for X and for D, the work of a team, in which only every 25th column
 *  varies. The passes of the inner solver over the 40 candidates stay far below that work. */
const Design& long_design_with_few_varying_columns() {
    static const Design design = [] {
        constexpr Eigen::Index n = 2000, p = 500;
        Design d{shifted_columns(n, p, 41, ct::Scalar(3.0, 1.0)), shifted_columns(n, p, 42, ct::Scalar(-2.0, 1.5)),
                 {}};
        for (Eigen::Index j = 0; j < p; ++j) {
            if (j % 25 == 0) { continue; }
            d.X.col(j).setConstant(ct::Scalar(0.37 * static_cast<double>(j), 1.3));
            d.D.col(j).setConstant(ct::Scalar(-0.7, 0.11 * static_cast<double>(j)));
        }
        d.y = ct::Scalar(2.0, 1.0) * d.X.col(0) - 1.5 * d.X.col(100) + 0.2 * d.D.col(75);
        return d;
    }();
    return design;
}

}  // namespace

/** @brief The standardization of the copies runs on a team under the thread budget of the options. Every other pass
 *  of the construction is too small for a team here, because 40 columns are candidates. */
TYPED_TEST(CTSolverWrappers, TheStandardizationOfTheCopiesRunsUnderTheThreadBudget) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    const lg::ScopedWarningsOff quiet(true);
    Problem c(long_design_with_few_varying_columns());
    for (const double lambda2 : {0.0, 0.5}) {
        SCOPED_TRACE("lambda2 = " + std::to_string(lambda2));
        CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
        std::unique_ptr<TypeParam> solver;
        EXPECT_EQ(largest_team_during([&] { solver = make_solver<TypeParam>(c, options); }), 1) << "budget 1";
        ASSERT_EQ(solver->get_inactives().size(), 2 * num_varying) << "the other columns are dropped";
        options.n_threads = 2;
        EXPECT_EQ(largest_team_during([&] { solver = make_solver<TypeParam>(c, options); }), 2) << "budget 2";
        EXPECT_EQ(solver->get_num_threads(), 2);
    }
}

/** @brief The standardization of the copies gives the same bits for every thread budget: each getter of a wrapper
 *  with a budget of 4 returns the bits of the one with a budget of 1, the drop set and the warnings in the order of
 *  the columns included. */
TYPED_TEST(CTSolverWrappers, TheStandardizationGivesTheSameBitsForEveryBudget) {
    const lg::ScopedWarningsOff quiet(true);
    std::vector<std::size_t> dropped;
    for (std::size_t j = 0; j < 1000; ++j) {
        if (j % 25 != 0) { dropped.push_back(j); }
    }
    for (const bool normalize : {false, true}) {
        for (const double lambda2 : {0.0, 0.5}) {
            CTSolverOptions options = options_of(normalize, /*intercept=*/true, lambda2);
            SCOPED_TRACE(describe(options));
            // Without the drop set the path would run over hundreds of proportional columns, so it is not started
            const auto run_with = [&](int n_threads) {
                Problem c(long_design_with_few_varying_columns());
                options.n_threads = n_threads;
                const auto solver = make_solver<TypeParam>(c, options);
                EXPECT_TRUE(solver->get_dropped_indices() == dropped)
                    << "budget " << n_threads << ": " << solver->get_dropped_indices().size() << " columns dropped";
                if (solver->get_dropped_indices().size() == dropped.size()) {
                    solver->execute_step(/*T_stop=*/3, /*early_stop=*/true);
                }
                return state_of(*solver);
            };
            const State one = run_with(1), four = run_with(4);
            EXPECT_GE(one.num_steps, 3u);
            EXPECT_TRUE(one.warnings == drop_warnings(dropped)) << one.warnings.size() << " warnings";
            EXPECT_EQ(differing_getters(one, four), no_getter);
        }
    }
}


// ------------------------------------------------------------------------------------------------
// Warnings, tags and the progress header
// ------------------------------------------------------------------------------------------------

/** @brief A wrapper does not write the data of the caller, so it logs no warning about data that are standardized
 *  already. Its native twin logs one for X and one for D. */
TYPED_TEST(CTSolverPairs, AWrapperLogsNoWarningAboutStandardizedData) {
    lg::ScopedWarningCollector printed;
    for (const Flags& flags : writer_flags) {
        for (const CTSolverScalingMode mode : both_modes) {
            const Design design{standardized(low_design().X, mode, flags.intercept, flags.normalize),
                                standardized(low_design().D, mode, flags.intercept, flags.normalize),
                                low_design().y};
            for (const double lambda2 : {0.0, 0.5}) {
                CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
                options.scaling_mode = mode;
                SCOPED_TRACE(describe(options));
                Problem a(design), b(design);
                const auto native = make_solver<typename TypeParam::Native>(a, options);
                EXPECT_EQ(native->get_warnings().size(), 2u);
                EXPECT_EQ(printed.take().size(), 2u);
                const auto wrapper = make_solver<typename TypeParam::Wrapper>(b, options);
                EXPECT_EQ(wrapper->get_warnings(), no_text);
                EXPECT_EQ(printed.take(), no_text);
                wrapper->execute_step(/*T_stop=*/2, /*early_stop=*/true);
                EXPECT_EQ(wrapper->get_warnings(), no_text) << "after a step";
                EXPECT_EQ(printed.take(), no_text) << "after a step";
            }
        }
    }
}

/** @brief Every warning is printed once, under the tag of the solver, and recorded once, without a tag: the one
 *  about a dropped column by the constructor, the one of the inner solver by the step that refuses a variable.
 *  Further steps, a load and the steps after it repeat none. */
TYPED_TEST(CTSolverPairs, EveryWarningIsPrintedAndRecordedOnce) {
    const Design design = design_with_a_near_copy();
    const TemporaryFile file;
    lg::ScopedWarningCollector printed;
    const auto check = [&]<typename T>(double lambda2) {
        const CTSolverOptions options = options_of_the_near_copy(lambda2);
        SCOPED_TRACE(tag_of<T>() + ", " + describe(options));
        const std::vector<std::string> of_the_column{drop_warning(17)}, of_the_copy{warning_of_the_near_copy};
        const std::vector<std::string> both{drop_warning(17), warning_of_the_near_copy};
        const auto expect_nothing_new = [&](const T& solver, const char* when) {
            EXPECT_EQ(printed.take(), no_text) << when;
            EXPECT_EQ(solver.get_warnings(), both) << when;
        };

        Problem c(design);
        const auto solver = make_solver<T>(c, options);
        EXPECT_EQ(printed.take(), behind_the_tag(tag_of<T>(), of_the_column)) << "the construction";
        EXPECT_EQ(solver->get_warnings(), of_the_column) << "the construction";
        solver->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        EXPECT_EQ(printed.take(), behind_the_tag(tag_of<T>(), of_the_copy)) << "the step that refuses";
        EXPECT_EQ(solver->get_warnings(), both) << "the step that refuses";
        solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        expect_nothing_new(*solver, "further steps");

        solver->save(file.path());
        T loaded = T::load(file.path(), c.X_map, c.D_map);
        expect_nothing_new(loaded, "load()");
        loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);
        expect_nothing_new(loaded, "the steps after load()");

        Problem other(design);
        const auto built = make_solver<T>(other, options);
        built->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        (void)printed.take();
        load_into(*built, archive_of(*solver));
        expect_nothing_new(*built, "the load into a built solver");
        built->execute_step(/*T_stop=*/3, /*early_stop=*/true);
        expect_nothing_new(*built, "the steps after the load into a built solver");
    };
    for (const double lambda2 : lambda2_values_of_the_near_copy<typename TypeParam::Native>()) {
        check.template operator()<typename TypeParam::Native>(lambda2);
        check.template operator()<typename TypeParam::Wrapper>(lambda2);
    }
}

/** @brief A solver saved before its first step warns after the load, once and under its own tag. */
TYPED_TEST(CTSolverPairs, ALoadedSolverWarnsUnderItsOwnTag) {
    const Design design = design_with_a_near_copy();
    const TemporaryFile file;
    lg::ScopedWarningCollector printed;
    const auto check = [&]<typename T>(double lambda2) {
        SCOPED_TRACE(tag_of<T>() + ", lambda2 = " + std::to_string(lambda2));
        Problem c(design);
        const auto solver = make_solver<T>(c, options_of_the_near_copy(lambda2));
        solver->save(file.path());
        T loaded = T::load(file.path(), c.X_map, c.D_map);
        (void)printed.take();
        loaded.execute_step(/*T_stop=*/2, /*early_stop=*/true);
        EXPECT_EQ(printed.take(), behind_the_tag(tag_of<T>(), {warning_of_the_near_copy}));
        EXPECT_EQ(loaded.get_warnings(), (std::vector<std::string>{drop_warning(17), warning_of_the_near_copy}));
        expect_refusal<std::invalid_argument>([&] { loaded.set_tolerance(-1.0); },
                                              tag_of<T>() + ": tol must be positive and finite. Got: -1");
        expect_refusal<std::invalid_argument>([&] { loaded.set_num_threads(0); },
                                              tag_of<T>() + ": n_threads must be >= 1. Got: 0");
    };
    for (const double lambda2 : lambda2_values_of_the_near_copy<typename TypeParam::Native>()) {
        check.template operator()<typename TypeParam::Native>(lambda2);
        check.template operator()<typename TypeParam::Wrapper>(lambda2);
    }
}

/** @brief clear_warnings() lasts: neither the next steps nor a load bring back a text, one of the standardization or
 *  one of the inner solver. */
TYPED_TEST(CTSolverPairs, AClearedWarningDoesNotComeBack) {
    const lg::ScopedWarningsOff quiet(true);
    const Design design = design_with_a_near_copy();
    const TemporaryFile file;
    const auto check = [&]<typename T>(double lambda2) {
        SCOPED_TRACE(tag_of<T>() + ", lambda2 = " + std::to_string(lambda2));
        Problem c(design);
        const auto solver = make_solver<T>(c, options_of_the_near_copy(lambda2));
        solver->clear_warnings();
        solver->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        EXPECT_EQ(solver->get_warnings(), std::vector<std::string>{warning_of_the_near_copy})
            << "the warning of the constructor is cleared, the one of the step is new";
        solver->clear_warnings();
        solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        EXPECT_EQ(solver->get_warnings(), no_text) << "after further steps";

        solver->save(file.path());
        T loaded = T::load(file.path(), c.X_map, c.D_map);
        EXPECT_EQ(loaded.get_warnings(), no_text) << "after load()";
        loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);
        EXPECT_EQ(loaded.get_warnings(), no_text) << "after the steps of the loaded solver";

        Problem other(design);
        const auto built = make_solver<T>(other, options_of_the_near_copy(lambda2));
        built->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        load_into(*built, archive_of(*solver));
        EXPECT_EQ(built->get_warnings(), no_text) << "after the load into a built solver";
        built->execute_step(/*T_stop=*/3, /*early_stop=*/true);
        EXPECT_EQ(built->get_warnings(), no_text) << "after the steps of the built solver";
    };
    for (const double lambda2 : lambda2_values_of_the_near_copy<typename TypeParam::Native>()) {
        check.template operator()<typename TypeParam::Native>(lambda2);
        check.template operator()<typename TypeParam::Wrapper>(lambda2);
    }
}

/** @brief A tolerance of the options that is refused has one text in both solvers of a pair, under the name that the
 *  shared checks of a constructor carry. */
TYPED_TEST(CTSolverPairs, ARefusedToleranceOfTheOptionsHasOneText) {
    struct Refused {
        double tol;
        std::string number;
    };
    const std::vector<Refused> values{{0.0, "0"}, {-1.0, "-1"}, {nan_value, "NaN"}, {inf_value, "Inf"},
                                      {-inf_value, "-Inf"}};
    for (const Flags& flags : every_flags) {
        for (const double lambda2 : {0.0, 0.5}) {
            for (const Refused& refused : values) {
                CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
                options.tol = refused.tol;
                const std::string text = "CT-solver: tol must be positive and finite. Got: " + refused.number;
                expect_refused_construction<typename TypeParam::Native>(low_design(), options, text);
                expect_refused_construction<typename TypeParam::Wrapper>(low_design(), options, text);
            }
        }
    }
}

/** @brief With verbose the constructor of a wrapper writes one progress header, the one of its twin under its own tag:
 *  the n data rows and the columns. No line names the inner solver. */
TYPED_TEST(CTSolverPairs, AWrapperWritesTheProgressHeaderOfItsTwin) {
    using Native = typename TypeParam::Native;
    using Wrapper = typename TypeParam::Wrapper;
    const lg::ScopedWarningsOff quiet(true);
    const auto headers_of = []<typename T>(const Design& design, const CTSolverOptions& options) {
        Problem c(design);
        const ProgressLines progress;
        const auto solver = make_solver<T>(c, options);
        std::vector<std::string> headers;
        for (const std::string& line : ProgressLines::lines()) {
            EXPECT_EQ(line.find("CTLARS"), std::string::npos) << line;
            if (line.find(" sequence") != std::string::npos) { headers.push_back(line); }
        }
        return headers;
    };
    const Design high = with_columns_without_variation(high_design());
    const Design low = with_columns_without_variation(low_design());
    for (const Design* design : {&high, &low}) {
        for (const double lambda2 : {0.0, 0.5}) {
            CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
            options.verbose = true;
            const std::string n = std::to_string(design->X.rows());
            SCOPED_TRACE("n = " + n + ", " + describe(options));
            const auto header_of = [&](const std::string& tag) {
                const Eigen::Index p = design->X.cols(), num_dummies = design->D.cols();
                return "[Info] " + tag + " sequence\n  Samples (n): " + n + "\n  Features (p): " +
                       std::to_string(p + num_dummies) + " (" + std::to_string(p) + " real + " +
                       std::to_string(num_dummies) + " dummies)\n";
            };
            EXPECT_EQ(headers_of.template operator()<Native>(*design, options),
                      std::vector<std::string>{header_of(tag_of<Native>())});
            EXPECT_EQ(headers_of.template operator()<Wrapper>(*design, options),
                      std::vector<std::string>{header_of(tag_of<Wrapper>())});
        }
    }
}


// ------------------------------------------------------------------------------------------------
// A wrapper without data
// ------------------------------------------------------------------------------------------------

/** @brief The tests of an elastic net without data: a wrapper answers as a native solver without a path does. A call
 *  that needs the inner solver stands in a test of its own, so an end of the process takes no other test with it. */
template <typename T>
class CTSolverWithoutData : public ::testing::Test {};

using ElasticNets = ::testing::Types<lars::CTSolverENET, lars::CTSolverENETAug, lars::CTSolverIENET,
                                     lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverWithoutData, ElasticNets, NameOfASolver);

namespace {

/** @brief Expects the answers of the getters that return a value for a solver without a path. */
template <typename T>
void expect_the_answers_without_a_path(const T& solver) {
    EXPECT_EQ(solver.get_num_steps(), 0u);
    EXPECT_EQ(solver.get_num_actives(), 0u);
    EXPECT_EQ(solver.get_num_active_dummies(), 0u);
    EXPECT_TRUE(solver.get_rss().empty());
    EXPECT_TRUE(solver.get_r2().empty());
    EXPECT_TRUE(solver.get_dof().empty());
    EXPECT_TRUE(solver.get_cp().empty());
    EXPECT_TRUE(solver.get_cp(1.0).empty());
    EXPECT_TRUE(solver.get_actions().empty());
    EXPECT_TRUE(solver.get_actives().empty());
    EXPECT_TRUE(solver.get_inactives().empty());
    EXPECT_TRUE(solver.get_dropped_indices().empty());
    EXPECT_TRUE(solver.get_active_predictor_indices().empty());
    EXPECT_TRUE(solver.get_active_dummy_indices().empty());
    EXPECT_TRUE(solver.get_warnings().empty());
    EXPECT_EQ(solver.get_residuals().size(), 0);
    EXPECT_FALSE(solver.is_connected());
    EXPECT_FALSE(solver.holds_preprocessed());
    EXPECT_EQ(solver.get_lambda2(), 0.0);
    if constexpr (ReportsItsKnots<T>) {
        EXPECT_TRUE(solver.get_lambda().empty());
    } else {
        ADD_FAILURE() << tag_of<T>() << " has no get_lambda()";
    }
    if constexpr (ReportsAlpha<T>) {
        EXPECT_EQ(solver.get_alpha(), 1.0);
    } else if constexpr (!is_informed<T>) {
        ADD_FAILURE() << tag_of<T>() << " has no get_alpha()";
    }
    if constexpr (is_informed<T>) {
        EXPECT_EQ(solver.get_num_groups(), 0u);
        EXPECT_EQ(solver.get_groups().size(), 0);
    }
}

/** @brief Expects the refusals of the calls that need a path or the data. */
template <typename T>
void expect_the_refusals_without_a_path(T& solver) {
    for (const int step : {-1, 0, 3}) {
        expect_refusal<std::logic_error>([&] { (void)solver.get_beta(step); },
                                         tag_of<T>() + ": get_beta(): no path is available.");
        expect_refusal<std::logic_error>([&] { (void)solver.get_intercept(step); },
                                         tag_of<T>() + ": get_intercept(): no path is available.");
    }
    expect_refusal<std::logic_error>([&] { solver.execute_step(/*T_stop=*/1, /*early_stop=*/true); },
                                     tag_of<T>() + ": the solver is not connected to a design matrix. Call "
                                                   "reconnect().");
}

}  // namespace

/** @brief get_beta() of a solver without data refuses every step. */
TYPED_TEST(CTSolverWithoutData, GetBetaRefuses) {
    const TypeParam solver;
    for (const int step : {-1, 0, 3}) {
        expect_refusal<std::logic_error>([&] { (void)solver.get_beta(step); },
                                         tag_of<TypeParam>() + ": get_beta(): no path is available.");
    }
}

/** @brief get_intercept() of a solver without data refuses every step: by default a solver has an intercept. */
TYPED_TEST(CTSolverWithoutData, GetInterceptRefuses) {
    const TypeParam solver;
    for (const int step : {-1, 0, 3}) {
        expect_refusal<std::logic_error>([&] { (void)solver.get_intercept(step); },
                                         tag_of<TypeParam>() + ": get_intercept(): no path is available.");
    }
}

/** @brief get_beta_path() of a solver without data is a path without a step. */
TYPED_TEST(CTSolverWithoutData, GetBetaPathIsEmpty) {
    const TypeParam solver;
    const auto path = solver.get_beta_path();
    EXPECT_TRUE(path.steps.empty());
    EXPECT_EQ(path.p_total, 0u);
}

/** @brief execute_step() of a solver without data is refused, and the solver stays without a path. */
TYPED_TEST(CTSolverWithoutData, ExecuteStepRefuses) {
    TypeParam solver;
    expect_refusal<std::logic_error>([&] { solver.execute_step(/*T_stop=*/1, /*early_stop=*/true); },
                                     tag_of<TypeParam>() + ": the solver is not connected to a design matrix. Call "
                                                           "reconnect().");
    EXPECT_EQ(solver.get_num_steps(), 0u);
}

/** @brief The other getters of a solver without data return empty sequences and the values before a first step. */
TYPED_TEST(CTSolverWithoutData, TheOtherGettersAreEmpty) {
    const TypeParam solver;
    expect_the_answers_without_a_path(solver);
}

/** @brief The setters of a solver without data keep their value, and refuse as those of a solver with data. */
TYPED_TEST(CTSolverWithoutData, TheSettersKeepTheirValue) {
    // The tolerance and the tie band have no getter
    struct Opened : TypeParam {
        using TypeParam::eps_;
        using TypeParam::exch_tie_alpha_;
        using TypeParam::exch_tie_floor_;
    };
    Opened solver;
    solver.set_tolerance(1e-3);
    expect_refusal<std::invalid_argument>([&] { solver.set_tolerance(-1.0); },
                                          tag_of<TypeParam>() + ": tol must be positive and finite. Got: -1");
    EXPECT_EQ(solver.eps_, 1e-3);
    solver.set_num_threads(3);
    expect_refusal<std::invalid_argument>([&] { solver.set_num_threads(0); },
                                          tag_of<TypeParam>() + ": n_threads must be >= 1. Got: 0");
    EXPECT_EQ(solver.get_num_threads(), 3);
    solver.set_tie_seed(12345u);
    EXPECT_TRUE(solver.get_rng() == std::mt19937(12345u));
    solver.set_exchangeable_tie(0.25, 0.75);
    EXPECT_EQ(solver.exch_tie_alpha_, 0.25);
    EXPECT_EQ(solver.exch_tie_floor_, 0.75);
    solver.clear_warnings();
}

/** @brief The archive of a wrapper without data gives a wrapper without data, by load() and by a load into a built
 *  wrapper with a path, which is gone then. */
TYPED_TEST(CTSolverWrappers, AnArchiveWithoutDataGivesAWrapperWithoutData) {
    const TemporaryFile file;
    TypeParam().save(file.path());
    MatMap no_columns(nullptr, 60, 0);
    {
        SCOPED_TRACE("load()");
        TypeParam loaded = TypeParam::load(file.path(), no_columns, no_columns);
        expect_the_answers_without_a_path(loaded);
        expect_the_refusals_without_a_path(loaded);
        EXPECT_TRUE(loaded.get_beta_path().steps.empty());
        loaded.set_tolerance(1e-3);
        loaded.set_num_threads(2);
        EXPECT_EQ(loaded.get_num_threads(), 2);
    }
    {
        SCOPED_TRACE("the load into a built wrapper");
        Problem c(low_design());
        const auto built = make_solver<TypeParam>(c, options_of(/*normalize=*/true, /*intercept=*/true, 0.5));
        built->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        load_into(*built, archive_of(TypeParam()));
        expect_the_answers_without_a_path(*built);
        expect_the_refusals_without_a_path(*built);
        EXPECT_TRUE(built->get_beta_path().steps.empty());
        built->set_tolerance(1e-3);
        built->set_num_threads(2);
        EXPECT_EQ(built->get_num_threads(), 2);
    }
}


// ------------------------------------------------------------------------------------------------
// Save and load of a wrapper
// ------------------------------------------------------------------------------------------------

/** @brief Under every flag, both scaling modes and lambda2 0 and 0.5 a loaded wrapper returns the bits of the saved
 *  one from every getter and goes on as the saved one, by load() and by a load into a wrapper that was built on
 *  other data of the same sizes. A second save writes the same bytes. */
TYPED_TEST(CTSolverWrappers, ALoadedWrapperIsTheSavedOne) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    Design other = low_design();
    other.X.array() *= ct::Scalar(0.0, 1.5);
    other.y = other.X.col(3) + low_design().y;
    for (const Flags& flags : every_flags) {
        // A reader keeps a zero column, which the informed pair picks, so it gets the design without one
        const Design design = flags.normalize || flags.intercept
                                  ? with_columns_without_variation(low_design(), flags.intercept)
                                  : low_design();
        for (const CTSolverScalingMode mode : both_modes) {
            for (const double lambda2 : {0.0, 0.5}) {
                CTSolverOptions options = options_of(flags.normalize, flags.intercept, lambda2);
                options.precentered = !flags.intercept && mode == CTSolverScalingMode::L2;
                options.scaling_mode = mode;
                options.tie_seed = 7;
                options.tol = 1e-12;
                options.exch_tie_alpha = 0.25;
                options.exch_tie_floor = 0.75;
                SCOPED_TRACE(describe(options));
                Problem c(design), d(other);
                const auto saved = make_solver<TypeParam>(c, options);
                saved->execute_step(/*T_stop=*/2, /*early_stop=*/true);
                const State at_save = state_of(*saved);
                saved->save(file.path());
                const std::string bytes = archive_of(*saved);

                TypeParam loaded = TypeParam::load(file.path(), c.X_map, c.D_map);
                EXPECT_EQ(differing_getters(at_save, state_of(loaded)), no_getter) << "after load()";
                EXPECT_TRUE(archive_of(loaded) == bytes) << "a second save, after load()";
                EXPECT_EQ(TieBand::of(loaded), std::pair(0.25, 0.75)) << "after load()";

                // The built wrapper has other flags, another lambda2, a path, a tie seed and a tolerance of its own
                CTSolverOptions built_options = options_of(!flags.normalize, !flags.intercept, 1.0);
                built_options.tie_seed = 3;
                const auto built = make_solver<TypeParam>(d, built_options);
                built->execute_step(/*T_stop=*/1, /*early_stop=*/true);
                load_into(*built, bytes);
                EXPECT_EQ(differing_getters(at_save, state_of(*built)), no_getter)
                    << "after the load into a built wrapper";
                EXPECT_TRUE(archive_of(*built) == bytes) << "a second save, after the load into a built wrapper";
                EXPECT_EQ(TieBand::of(*built), std::pair(0.25, 0.75)) << "after the load into a built wrapper";

                saved->execute_step(/*T_stop=*/4, /*early_stop=*/true);
                loaded.execute_step(/*T_stop=*/4, /*early_stop=*/true);
                built->execute_step(/*T_stop=*/4, /*early_stop=*/true);
                ASSERT_GT(saved->get_num_steps(), at_save.num_steps);
                const State continued = state_of(*saved);
                EXPECT_EQ(differing_getters(continued, state_of(loaded)), no_getter) << "the steps after load()";
                EXPECT_EQ(differing_getters(continued, state_of(*built)), no_getter)
                    << "the steps after the load into a built wrapper";
            }
        }
    }
}

/** @brief A wrapper takes an archive of other sizes: other rows, dummies, groups, flags and lambda2. It is then the
 *  wrapper that load() gives. */
TYPED_TEST(CTSolverWrappers, AnArchiveOfOtherSizesLoadsIntoABuiltWrapper) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    const Design large = with_columns_without_variation(high_design());
    const Design small{low_design().X.leftCols(8), low_design().D.leftCols(8), low_design().y};
    for (const bool into_the_small_one : {false, true}) {
        SCOPED_TRACE(into_the_small_one ? "into 8 predictors" : "into 20 predictors");
        const Design& source = into_the_small_one ? large : small;
        const Design& target = into_the_small_one ? small : large;
        Problem c(source), d(target);
        const double lambda2 = into_the_small_one ? 0.5 : 0.0;
        const auto saved = make_solver<TypeParam>(c, options_of(/*normalize=*/true, /*intercept=*/true, lambda2));
        saved->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        saved->save(file.path());
        CTSolverOptions built_options = options_of(/*normalize=*/false, /*intercept=*/true, 1.0);
        built_options.tie_seed = 3;
        const auto built = make_solver<TypeParam>(d, built_options);
        built->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        load_into(*built, archive_of(*saved));

        TypeParam loaded = TypeParam::load(file.path(), c.X_map, c.D_map);
        EXPECT_EQ(differing_getters(state_of(*saved), state_of(*built)), no_getter);
        EXPECT_EQ(built->get_dummy_start_index(), saved->get_dummy_start_index());
        if constexpr (is_informed<TypeParam>) {
            EXPECT_EQ(built->get_num_groups(), saved->get_num_groups());
            EXPECT_EQ(built->get_groups(), saved->get_groups());
        }
        built->execute_step(/*T_stop=*/4, /*early_stop=*/true);
        loaded.execute_step(/*T_stop=*/4, /*early_stop=*/true);
        EXPECT_EQ(differing_getters(state_of(loaded), state_of(*built)), no_getter);
    }
}

/** @brief A loaded inner solver runs its regions under the thread budget of the wrapper that it is loaded into. The
 *  budget is no part of the archive, so load() gives a wrapper with a budget of 1. */
TYPED_TEST(CTSolverWrappers, ALoadedInnerSolverTakesTheThreadBudgetOfTheWrapper) {
    if (size_of_a_team_of_two() < 2) { GTEST_SKIP() << "the runtime gives no team of two here"; }
    // A pass over the inactive columns stays above the work of a team, 1e6 entries, for more than 90 steps
    constexpr Eigen::Index n = 1100, p = 500;
    Design large{shifted_columns(n, p, 51, ct::Scalar(3.0, 1.0)), shifted_columns(n, p, 52, ct::Scalar(-2.0, 1.5)),
                 {}};
    // The response carries noise: without it the path ends at the fit of three columns, before a second dummy
    large.y = ct::Scalar(2.0, 1.0) * large.X.col(1) - 1.5 * large.X.col(4) + large.D.col(2) +
              shifted_columns(n, 1, 53, ct::Scalar(0.0, 0.0)).col(0);
    const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, 0.0);
    const TemporaryFile file;
    Problem c(large);
    const auto saved = make_solver<TypeParam>(c, options);
    saved->execute_step(/*T_stop=*/1, /*early_stop=*/true);
    saved->save(file.path());

    CTSolverOptions two = options;
    two.n_threads = 2;
    const auto built = make_solver<TypeParam>(c, two);
    load_into(*built, archive_of(*saved));
    EXPECT_EQ(built->get_num_threads(), 2);
    EXPECT_EQ(largest_team_during([&] { built->execute_step(/*T_stop=*/2, /*early_stop=*/true); }), 2);

    TypeParam loaded = TypeParam::load(file.path(), c.X_map, c.D_map);
    EXPECT_EQ(loaded.get_num_threads(), 1);
    EXPECT_EQ(largest_team_during([&] { loaded.execute_step(/*T_stop=*/2, /*early_stop=*/true); }), 1);
    EXPECT_EQ(differing_getters(state_of(loaded), state_of(*built)), no_getter);
}

namespace {

/** @brief A small design with dropped columns and a wrapper on it, for the loads that are refused. */
Design design_of_a_refused_load() {
    Design d{low_design().X.leftCols(8), low_design().D.leftCols(8), low_design().y};
    d.X.col(3).setConstant(ct::Scalar(700.7, -1100.3));
    d.D.col(5).setConstant(ct::Scalar(-3.0, 2.0));
    return d;
}

/** @brief The bytes of the numbers as an archive holds them. */
template <typename Number>
std::string bytes_of(const std::vector<Number>& values) {
    std::string bytes(values.size() * sizeof(Number), '\0');
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

/** @brief Replaces every occurrence of @p before in @p bytes by @p after, of the same length, and returns how many
 *  there were. */
std::size_t replace_all(std::string& bytes, const std::string& before, const std::string& after) {
    std::size_t count = 0;
    for (std::size_t at = bytes.find(before); at != std::string::npos; at = bytes.find(before, at + after.size())) {
        bytes.replace(at, before.size(), after);
        ++count;
    }
    return count;
}

/** @brief Expects that @p call throws a std::exception and returns whether it did. */
template <typename Call>
bool is_refused(Call&& call) {
    try {
        call();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

}  // namespace

/** @brief A file that was cut anywhere is refused by load() and by a load into a built wrapper, which stays as it
 *  was: every getter returns its bits, and the path goes on as if no load had been tried. */
TYPED_TEST(CTSolverWrappers, ACutFileChangesNothing) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    for (const double lambda2 : {0.0, 0.5}) {
        SCOPED_TRACE("lambda2 = " + std::to_string(lambda2));
        const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
        // The file holds a wrapper of the same sizes on other data
        Design other = design_of_a_refused_load();
        other.y = other.X.col(2) - other.X.col(6) + 0.1 * low_design().y;
        Problem o(other), c(design_of_a_refused_load()), t(design_of_a_refused_load());
        const auto saved = make_solver<TypeParam>(o, options);
        saved->execute_step(/*T_stop=*/3, /*early_stop=*/true);
        const std::string bytes = archive_of(*saved);

        const auto built = make_solver<TypeParam>(c, options);
        built->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        const auto untouched = make_solver<TypeParam>(t, options);
        untouched->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        const State before = state_of(*built);
        ASSERT_EQ(differing_getters(before, state_of(*untouched)), no_getter);

        // The first cuts lie close together, in the sizes and the statistics, the others over the whole file
        std::vector<std::size_t> cuts;
        for (std::size_t size = 1; size < 700; size += 23) { cuts.push_back(size); }
        for (std::size_t part = 1; part < 48; ++part) { cuts.push_back(bytes.size() * part / 48); }
        cuts.push_back(bytes.size() - 1);
        for (const std::size_t size : cuts) {
            SCOPED_TRACE(std::to_string(size) + " of " + std::to_string(bytes.size()) + " bytes");
            const std::string cut = bytes.substr(0, size);
            EXPECT_THROW(load_into(*built, cut), std::runtime_error);
            ASSERT_EQ(differing_getters(before, state_of(*built)), no_getter);
            write_file(file.path(), cut);
            EXPECT_THROW((void)TypeParam::load(file.path(), c.X_map, c.D_map), std::runtime_error);
        }
        built->execute_step(/*T_stop=*/4, /*early_stop=*/true);
        untouched->execute_step(/*T_stop=*/4, /*early_stop=*/true);
        ASSERT_GT(built->get_num_steps(), before.num_steps);
        EXPECT_EQ(differing_getters(state_of(*untouched), state_of(*built)), no_getter) << "the steps after the loads";

        // The whole file loads
        load_into(*built, bytes);
        EXPECT_EQ(differing_getters(state_of(*saved), state_of(*built)), no_getter) << "the whole file";
    }
}

/** @brief A file whose fields do not fit its sizes is refused, and a built wrapper stays as it was: a dropped column
 *  beyond the p + L columns, a drop set of the wrapper that is not the one of its inner solver, a tie band with a
 *  width that is NaN or a floor of 1, an augmented X with rows and columns exchanged, and a group beyond the M
 *  groups. */
TYPED_TEST(CTSolverWrappers, ADamagedFileChangesNothing) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    for (const double lambda2 : {0.0, 0.5}) {
        CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
        options.exch_tie_alpha = 0.25;
        options.exch_tie_floor = 0.75;
        Problem c(design_of_a_refused_load());
        const auto saved = make_solver<TypeParam>(c, options);
        saved->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        const std::string bytes = archive_of(*saved);

        using Band = std::vector<double>;
        struct Damage {
            std::string name, before, after;
            bool first_alone = false;  // the first occurrence is the field of the wrapper, the second the inner one
        };
        using Sizes = std::vector<std::uint64_t>;
        const std::uint64_t penalty_rows = lambda2 == 0.0 ? 0u : (is_informed<TypeParam> ? 2u : 16u);
        std::vector<Damage> damages{
            {"the drop set", bytes_of(Sizes{2, 3, 13}), bytes_of(Sizes{2, 3, 16})},
            {"the drop set of the wrapper alone", bytes_of(Sizes{2, 3, 13}), bytes_of(Sizes{2, 3, 12}), true},
            {"the width of the tie band", bytes_of(Band{0.25, 0.75}), bytes_of(Band{nan_value, 0.75})},
            {"the floor of the tie band", bytes_of(Band{0.25, 0.75}), bytes_of(Band{0.25, 1.0})},
            {"the augmented X", bytes_of(Sizes{60 + penalty_rows, 8}), bytes_of(Sizes{8, 60 + penalty_rows})}};
        if constexpr (is_informed<TypeParam>) {
            damages.push_back({"the groups", bytes_of(std::vector<std::int32_t>{0, 0, 0, 0, 1, 1, 1, 1}),
                               bytes_of(std::vector<std::int32_t>{0, 0, 0, 0, 1, 1, 1, 5})});
        }
        for (const Damage& damage : damages) {
            SCOPED_TRACE(damage.name + ", lambda2 = " + std::to_string(lambda2));
            std::string damaged = bytes;
            const std::size_t first = damaged.find(damage.before);
            if (first == std::string::npos) {
                ADD_FAILURE() << "the archive does not hold " << damage.name;
                continue;
            }
            if (damage.first_alone) {
                damaged.replace(first, damage.before.size(), damage.after);
            } else {
                replace_all(damaged, damage.before, damage.after);
            }
            Problem d(design_of_a_refused_load());
            const auto built = make_solver<TypeParam>(d, options);
            built->execute_step(/*T_stop=*/1, /*early_stop=*/true);
            const State before = state_of(*built);
            if (is_refused([&] { load_into(*built, damaged); })) {
                EXPECT_EQ(differing_getters(before, state_of(*built)), no_getter);
            } else {
                ADD_FAILURE() << "the load into a built wrapper took the file";
            }
            write_file(file.path(), damaged);
            EXPECT_TRUE(is_refused([&] { (void)TypeParam::load(file.path(), c.X_map, c.D_map); }))
                << "load() took the file";
        }
    }
}

/** @brief A refused load says why, under the tag of the wrapper, and the static load names the file. The file here
 *  holds a drop set of the wrapper that is not the one of its inner solver. */
TYPED_TEST(CTSolverWrappers, ARefusedLoadSaysWhyUnderTheTagOfTheWrapper) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, /*lambda2=*/0.5);
    Problem s(design_of_a_refused_load()), c(design_of_a_refused_load());
    const auto saved = make_solver<TypeParam>(s, options);
    saved->execute_step(/*T_stop=*/2, /*early_stop=*/true);
    std::string damaged = archive_of(*saved);
    const std::string before = bytes_of(std::vector<std::uint64_t>{2, 3, 13});
    const std::size_t first = damaged.find(before);
    ASSERT_NE(first, std::string::npos) << "the archive does not hold the drop set";
    damaged.replace(first, before.size(), bytes_of(std::vector<std::uint64_t>{2, 3, 12}));

    const std::string why = ": the file is cut, damaged or of another solver: the field dropped_indices_ holds a value "
                            "that no solver with p = 8 and L = 8 writes.";
    const auto built = make_solver<TypeParam>(c, options);
    expect_refusal<std::runtime_error>([&] { load_into(*built, damaged); }, tag_of<TypeParam>() + ": load()" + why);
    write_file(file.path(), damaged);
    expect_refusal<std::runtime_error>([&] { (void)TypeParam::load(file.path(), c.X_map, c.D_map); },
                                       tag_of<TypeParam>() + ": load() of '" + file.path() + "'" + why);
}

/** @brief A wrapper that was moved from has no data. A reconnect() gives it none, and a step says so in place of
 *  returning without a word. */
TYPED_TEST(CTSolverWrappers, AMovedFromWrapperRefusesAStepAlsoAfterAReconnect) {
    const lg::ScopedWarningsOff quiet(true);
    Problem c(low_design());
    const auto source = make_solver<TypeParam>(c, options_of(/*normalize=*/true, /*intercept=*/true, /*lambda2=*/0.5));
    source->execute_step(/*T_stop=*/2, /*early_stop=*/true);
    TypeParam target(std::move(*source));
    const std::size_t steps = target.get_num_steps();
    target.execute_step(/*T_stop=*/4, /*early_stop=*/true);
    EXPECT_GT(target.get_num_steps(), steps) << "the target of the move goes on";

    const std::string expected =
        tag_of<TypeParam>() + ": the solver is not connected to a design matrix. Call reconnect().";
    try {
        source->reconnect(c.X_map, c.D_map);
    } catch (const std::exception&) {
        // A refusal of the reconnect() is as good: the step below is refused in both cases
    }
    expect_refusal<std::logic_error>([&] { source->execute_step(/*T_stop=*/4, /*early_stop=*/true); }, expected);
}

/** @brief A file whose group ids leave one id out is refused: no constructor writes such groups, and the empty group
 *  has no size to divide a penalty by. */
TEST(CTSolverInformedWrapper, AGapInTheGroupIdsOfAFileIsRefused) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    using Wrapper = lars::CTSolverIENETAug;
    // Twelve predictors are three groups of four
    const Design design{low_design().X.leftCols(12), low_design().D.leftCols(12), low_design().y};
    for (const double lambda2 : {0.0, 0.5}) {
        SCOPED_TRACE("lambda2 = " + std::to_string(lambda2));
        const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, lambda2);
        Problem s(design), c(design);
        const auto saved = make_solver<Wrapper>(s, options);
        saved->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        std::string damaged = archive_of(*saved);
        ASSERT_GE(replace_all(damaged, bytes_of(std::vector<std::int32_t>{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2}),
                              bytes_of(std::vector<std::int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2})),
                  1u)
            << "the archive does not hold the groups";

        const std::string why = ": the file is cut, damaged or of another solver: the field groups_ holds a value "
                                "that no solver with p = 12 and L = 12 writes.";
        const auto built = make_solver<Wrapper>(c, options);
        built->execute_step(/*T_stop=*/1, /*early_stop=*/true);
        const State before = state_of(*built);
        expect_refusal<std::runtime_error>([&] { load_into(*built, damaged); }, "CTIENETAug: load()" + why);
        EXPECT_EQ(differing_getters(before, state_of(*built)), no_getter);
        write_file(file.path(), damaged);
        expect_refusal<std::runtime_error>([&] { (void)Wrapper::load(file.path(), c.X_map, c.D_map); },
                                           "CTIENETAug: load() of '" + file.path() + "'" + why);
    }
}

/** @brief The tolerance of a wrapper is part of its archive: get_alpha() of a loaded CT-ENET-Aug reads the saved
 *  one, and not the one of the solver that the file is loaded into. */
TEST(CTSolverRidgeWrapper, TheToleranceIsPartOfTheArchive) {
    const lg::ScopedWarningsOff quiet(true);
    const TemporaryFile file;
    using Wrapper = lars::CTSolverENETAug;
    const CTSolverOptions options = options_of(/*normalize=*/true, /*intercept=*/true, /*lambda2=*/0.5);
    Problem s(low_design()), c(low_design());
    const auto saved = make_solver<Wrapper>(s, options);
    saved->execute_step(/*T_stop=*/2, /*early_stop=*/true);
    ASSERT_LT(saved->get_alpha(), 1.0);
    // Below a tolerance of 1e6 both penalties count as zero, and alpha is 1 then
    saved->set_tolerance(1e6);
    ASSERT_EQ(saved->get_alpha(), 1.0);
    const std::string bytes = archive_of(*saved);

    const auto built = make_solver<Wrapper>(c, options);
    built->execute_step(/*T_stop=*/2, /*early_stop=*/true);
    ASSERT_LT(built->get_alpha(), 1.0);
    load_into(*built, bytes);
    EXPECT_EQ(built->get_alpha(), 1.0);
    write_file(file.path(), bytes);
    EXPECT_EQ(Wrapper::load(file.path(), c.X_map, c.D_map).get_alpha(), 1.0);
}

}  // namespace ctrex::test::ctsolvers::ad::pairs
