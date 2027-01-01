// The rules that the T-solvers share: a solver that centers or scales drops a column without variation and refuses
// an entry that is not finite, it speaks under its own tag from its constructor on, an elastic net refuses an
// infinite lambda2 and reports its inputs, and get_intercept() names itself when it refuses a step.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace bufreg = ctrex::utils::buffer_registry;
namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;
using ctrex::ctsolvers::ad::CTSolverOptions;

namespace ctrex::test::ctsolvers::ad::shared_rules {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

constexpr Eigen::Index num_rows = 40;
constexpr Eigen::Index num_predictors = 8;  // and one layer of as many dummies
constexpr double inf_value = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

/** @brief A design matrix, a dummy matrix and a response. */
struct Design {
    ct::MatrixXcd X;
    ct::MatrixXcd D;
    ct::VectorXcd y;
};

/** @brief Complex Gaussian columns with means far from 0 and unequal spreads. */
ct::MatrixXcd shifted_columns(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        M.col(j) *= 1.0 + 0.25 * static_cast<double>(j % 8);
        M.col(j).array() += ct::Scalar(1.5, -0.5 * static_cast<double>(j % 8 + 1));
    }
    return M;
}

/** @brief Raw data: neither centered nor scaled, three active variables, noise and the intercept (4, -3). */
Design raw_design() {
    Design d{shifted_columns(num_rows, num_predictors, 5), shifted_columns(num_rows, num_predictors, 6), {}};
    d.y = d.X.col(0) * ct::Scalar(2.0, 1.0) - d.X.col(5) * 1.5 + d.D.col(1) * 0.3 +
          shifted_columns(num_rows, 1, 9).col(0) * 0.5;
    d.y.array() += ct::Scalar(4.0, -3.0);
    return d;
}

/** @brief The raw data with a constant and a zero column in X (3 and 7) and in D (7 and 3), the last column of
 *  each group of four. The mean of the constant in X is rounded, so centering leaves a residue in the column
 *  that is small relative to its mean only. */
Design design_without_variation_in_four_columns() {
    Design d = raw_design();
    d.X.col(3).setConstant(ct::Scalar(700.7, -1100.3));
    d.X.col(7).setZero();
    d.D.col(3).setZero();
    d.D.col(7).setConstant(ct::Scalar(-3.0, 2.0));
    return d;
}

/** @brief The columns of design_without_variation_in_four_columns() that vary, in unified indices. */
const std::vector<std::size_t> varying_columns{0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14};

/** @brief The raw data without the last column of each group of four: groups of three are left. */
Design design_of_the_varying_columns() {
    const Design raw = raw_design();
    Design d{ct::MatrixXcd(num_rows, 6), ct::MatrixXcd(num_rows, 6), raw.y};
    for (Eigen::Index r = 0; r < 6; ++r) {
        d.X.col(r) = raw.X.col(static_cast<Eigen::Index>(varying_columns[static_cast<std::size_t>(r)]));
        d.D.col(r) = raw.D.col(static_cast<Eigen::Index>(varying_columns[static_cast<std::size_t>(r)]));
    }
    return d;
}

/** @brief True when two arrays hold the same bits. */
template <typename Matrix>
bool same_bits(const Matrix& A, const Matrix& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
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

    /** @brief Returns whether a live solver holds X or D. */
    bool is_claimed() const { return bufreg::is_claimed(X.data()) || bufreg::is_claimed(D.data()); }
};

/** @brief The solvers that read lambda2. */
template <typename T>
constexpr bool is_elastic_net =
    std::is_same_v<T, lars::CTSolverENET> || std::is_same_v<T, lars::CTSolverENETAug> ||
    std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The solvers that take groups. */
template <typename T>
constexpr bool is_informed = std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The tag in front of every text of a solver of type T. */
template <typename T>
std::string tag_of() {
    if constexpr (std::is_same_v<T, lars::CTSolverLARS>) { return "CTLARS"; }
    if constexpr (std::is_same_v<T, lars::CTSolverENET>) { return "CTENET"; }
    if constexpr (std::is_same_v<T, lars::CTSolverENETAug>) { return "CTENETAug"; }
    if constexpr (std::is_same_v<T, lars::CTSolverIENET>) { return "CTIENET"; }
    if constexpr (std::is_same_v<T, lars::CTSolverIENETAug>) { return "CTIENETAug"; }
    if constexpr (std::is_same_v<T, omp::CTSolverOMP>) { return "CTOMP"; }
}

/** @brief Builds a solver of type T. An informed elastic net gets groups of @p group_size neighbours. */
template <typename T>
std::unique_ptr<T> make_solver(Problem& c, const CTSolverOptions& options, Eigen::Index group_size = 4) {
    if constexpr (is_informed<T>) {
        Eigen::VectorXi groups(c.X.cols());
        for (Eigen::Index j = 0; j < c.X.cols(); ++j) { groups(j) = static_cast<int>(j / group_size); }
        return std::make_unique<T>(c.X_map, c.D_map, c.y_map, groups, options);
    } else {
        return std::make_unique<T>(c.X_map, c.D_map, c.y_map, options);
    }
}

/** @brief The two flags that make a writer of a solver. */
struct Flags {
    bool normalize;
    bool intercept;
};
constexpr std::array<Flags, 3> writer_flags{Flags{false, true}, Flags{true, false}, Flags{true, true}};

/** @brief The options with these flags and this lambda2. */
CTSolverOptions options_of(const Flags& flags, double lambda2) {
    return CTSolverOptions{.normalize = flags.normalize, .intercept = flags.intercept, .lambda2 = lambda2};
}

/** @brief The values of lambda2 that a test runs: 0 and 0.5 for an elastic net, one value for another solver. */
template <typename T>
std::vector<double> lambda2_values() {
    return is_elastic_net<T> ? std::vector<double>{0.0, 0.5} : std::vector<double>{0.0};
}

/** @brief The options as the text of a trace. */
std::string describe(const CTSolverOptions& options) {
    return std::string("normalize = ") + (options.normalize ? "true" : "false") + ", intercept = " +
           (options.intercept ? "true" : "false") + ", precentered = " + (options.precentered ? "true" : "false") +
           ", lambda2 = " + std::to_string(options.lambda2);
}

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

/** @brief Expects that the constructor of T refuses the design with the std::invalid_argument @p expected before
 *  it writes: X, D and y keep their bits, and no solver holds them. */
template <typename T>
void expect_refused_construction(const Design& design, const CTSolverOptions& options, const std::string& expected) {
    SCOPED_TRACE(describe(options));
    Problem c(design);
    expect_refusal<std::invalid_argument>([&] { (void)make_solver<T>(c, options); }, expected);
    EXPECT_TRUE(c.keeps_its_bits());
    EXPECT_FALSE(c.is_claimed());
}

/** @brief The recorded warnings about dropped columns, in the order of the columns. */
std::vector<std::string> drop_warnings(const std::vector<std::size_t>& columns) {
    std::vector<std::string> texts;
    for (const std::size_t j : columns) {
        texts.push_back("column " + std::to_string(j) +
                        " (0-based) has a variance below the tolerance and was dropped.");
    }
    return texts;
}

/** @brief The texts behind the tag of a solver, as they are printed. */
std::vector<std::string> behind_the_tag(const std::string& tag, std::vector<std::string> texts) {
    for (std::string& text : texts) { text.insert(0, tag + ": "); }
    return texts;
}

/** @brief Returns the largest modulus of the entries of A - B. */
template <typename Matrix>
double largest_deviation(const Matrix& A, const Matrix& B) {
    return (A - B).cwiseAbs().maxCoeff();
}

}  // namespace


/** @brief The tests of the solvers that standardize the data of the caller in place under a writer flag. */
template <typename T>
class CTSolverRulesOfAWriter : public ::testing::Test {};

using InPlaceSolvers = ::testing::Types<lars::CTSolverLARS, omp::CTSolverOMP, lars::CTSolverENET,
                                        lars::CTSolverIENET>;
TYPED_TEST_SUITE(CTSolverRulesOfAWriter, InPlaceSolvers);


// ------------------------------------------------------------------------------------------------
// A column without variation
// ------------------------------------------------------------------------------------------------

/** @brief A solver that centers drops a constant and a zero column of X and of D, with and without the scaling.
 *  They are no candidates, keep the coefficient 0 on the full path, give one warning each, and come back with
 *  restore(). */
TYPED_TEST(CTSolverRulesOfAWriter, InterceptDropsAColumnWithoutVariation) {
    const lg::ScopedWarningsOff quiet(true);
    const std::vector<std::size_t> dropped{3, 7, 11, 15};
    for (const bool normalize : {false, true}) {
        for (const double lambda2 : lambda2_values<TypeParam>()) {
            const CTSolverOptions options = options_of({normalize, /*intercept=*/true}, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(design_without_variation_in_four_columns());
            const auto solver = make_solver<TypeParam>(c, options);
            EXPECT_EQ(solver->get_dropped_indices(), dropped);
            EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped));
            EXPECT_EQ(solver->get_inactives(), varying_columns);

            solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
            const ct::MatrixXcd path = solver->get_beta_path().dense();
            for (const std::size_t j : dropped) {
                EXPECT_EQ(path.row(static_cast<Eigen::Index>(j)).cwiseAbs().maxCoeff(), 0.0) << "column " << j;
            }
            EXPECT_EQ(solver->get_num_actives(), varying_columns.size());
            EXPECT_EQ(solver->get_dropped_indices(), dropped) << "the path drops no further column";
            EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped)) << "one warning per column";

            solver->restore();
            EXPECT_TRUE(c.X.isApprox(c.X0, 1e-12));
            EXPECT_TRUE(c.D.isApprox(c.D0, 1e-12));
        }
    }
}

/** @brief A solver that scales without centering drops a zero column of X and of D and keeps a constant one,
 *  whose norm is not small. */
TYPED_TEST(CTSolverRulesOfAWriter, NormalizeAloneDropsAZeroColumnAndKeepsAConstantOne) {
    const lg::ScopedWarningsOff quiet(true);
    const std::vector<std::size_t> dropped{7, 11};
    for (const double lambda2 : lambda2_values<TypeParam>()) {
        const CTSolverOptions options = options_of({/*normalize=*/true, /*intercept=*/false}, lambda2);
        SCOPED_TRACE(describe(options));
        Problem c(design_without_variation_in_four_columns());
        const auto solver = make_solver<TypeParam>(c, options);
        EXPECT_EQ(solver->get_dropped_indices(), dropped);
        EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped));
    }
}

/** @brief A solver that neither centers nor scales tests no column and writes nothing, also when the caller
 *  states centered data. */
TYPED_TEST(CTSolverRulesOfAWriter, AReaderDropsNoColumn) {
    for (const bool precentered : {false, true}) {
        for (const double lambda2 : lambda2_values<TypeParam>()) {
            CTSolverOptions options = options_of({/*normalize=*/false, /*intercept=*/false}, lambda2);
            options.precentered = precentered;
            SCOPED_TRACE(describe(options));
            Problem c(design_without_variation_in_four_columns());
            const auto solver = make_solver<TypeParam>(c, options);
            EXPECT_TRUE(solver->get_dropped_indices().empty());
            EXPECT_TRUE(solver->get_warnings().empty());
            EXPECT_EQ(solver->get_inactives().size(), static_cast<std::size_t>(2 * num_predictors));
            EXPECT_TRUE(c.keeps_its_bits());
        }
    }
}

/** @brief A column that varies by 1e-6 around a large mean is kept at the default tolerance and dropped at the
 *  tolerance 1e-6 by a solver that centers. Without centering its norm is not small, so it is kept. No other
 *  column is dropped. */
TYPED_TEST(CTSolverRulesOfAWriter, TheToleranceDecidesWhetherANearlyConstantColumnIsDropped) {
    const lg::ScopedWarningsOff quiet(true);
    Design design = raw_design();
    const auto nearly_constant = [](const ct::MatrixXcd& M, Eigen::Index j) -> ct::VectorXcd {
        return (1e-6 * M.col(j)).array() + ct::Scalar(700.7, -1100.3);
    };
    design.X.col(3) = nearly_constant(design.X, 3);
    design.D.col(7) = nearly_constant(design.D, 7);

    for (const Flags& flags : writer_flags) {
        for (const double lambda2 : lambda2_values<TypeParam>()) {
            CTSolverOptions options = options_of(flags, lambda2);
            SCOPED_TRACE(describe(options));
            {
                Problem c(design);
                const auto solver = make_solver<TypeParam>(c, options);
                EXPECT_TRUE(solver->get_dropped_indices().empty()) << "default tolerance";
                EXPECT_TRUE(solver->get_warnings().empty()) << "default tolerance";
            }
            options.tol = 1e-6;
            const std::vector<std::size_t> dropped =
                flags.intercept ? std::vector<std::size_t>{3, 15} : std::vector<std::size_t>{};
            Problem c(design);
            const auto solver = make_solver<TypeParam>(c, options);
            EXPECT_EQ(solver->get_dropped_indices(), dropped) << "tolerance 1e-6";
            EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped)) << "tolerance 1e-6";
        }
    }
}

/** @brief A dropped column leaves no trace in the path of the others: the full path is the one on the data
 *  without these columns. A group of an informed elastic net counts the dropped predictor, so its weight
 *  lambda2 / 4 is the weight 0.75 lambda2 / 3 of the group without it. */
TYPED_TEST(CTSolverRulesOfAWriter, ThePathOfTheOtherColumnsIsThePathWithoutTheDroppedOnes) {
    const lg::ScopedWarningsOff quiet(true);
    constexpr double tolerance = 1e-9;
    for (const bool normalize : {false, true}) {
        for (const double lambda2 : lambda2_values<TypeParam>()) {
            const CTSolverOptions options = options_of({normalize, /*intercept=*/true}, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(design_without_variation_in_four_columns());
            const auto solver = make_solver<TypeParam>(c, options);
            EXPECT_EQ(solver->get_dropped_indices().size(), 4u);
            solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);

            CTSolverOptions reduced_options = options;
            if constexpr (is_informed<TypeParam>) { reduced_options.lambda2 = 0.75 * lambda2; }
            Problem r(design_of_the_varying_columns());
            const auto reduced = make_solver<TypeParam>(r, reduced_options, /*group_size=*/3);
            ASSERT_TRUE(reduced->get_dropped_indices().empty());
            reduced->execute_step(/*T_stop=*/0, /*early_stop=*/false);

            auto expected_actions = reduced->get_actions();
            for (std::vector<int>& step : expected_actions) {
                for (int& action : step) {
                    const std::size_t position = static_cast<std::size_t>(std::abs(action) - 1);
                    const int column = static_cast<int>(varying_columns[position]);
                    action = action > 0 ? column + 1 : -(column + 1);
                }
            }
            EXPECT_EQ(solver->get_actions(), expected_actions);
            EXPECT_EQ(solver->get_dof(), reduced->get_dof());

            // Every variable enters, so the last step is the one at the bound: values are compared before it
            const ct::MatrixXcd full_path = solver->get_beta_path().dense();
            const ct::MatrixXcd full_reduced_path = reduced->get_beta_path().dense();
            ASSERT_EQ(full_path.cols(), full_reduced_path.cols());
            ASSERT_GT(full_path.cols(), 2);
            const ct::MatrixXcd path = full_path.leftCols(full_path.cols() - 1);
            const ct::MatrixXcd reduced_path = full_reduced_path.leftCols(full_reduced_path.cols() - 1);
            const double largest = reduced_path.cwiseAbs().maxCoeff();
            for (std::size_t j = 0; j < varying_columns.size(); ++j) {
                const ct::VectorXcd row = path.row(static_cast<Eigen::Index>(varying_columns[j]));
                const ct::VectorXcd reduced_row = reduced_path.row(static_cast<Eigen::Index>(j));
                EXPECT_LE(largest_deviation(row, reduced_row), tolerance * largest) << "column " << varying_columns[j];
            }
            for (std::size_t k = 0; k + 1 < reduced->get_rss().size(); ++k) {
                EXPECT_NEAR(solver->get_rss()[k], reduced->get_rss()[k], tolerance * reduced->get_rss()[0])
                    << "step " << k;
                EXPECT_LE(std::abs(solver->get_intercept(static_cast<int>(k)) -
                                   reduced->get_intercept(static_cast<int>(k))),
                          tolerance * std::max(1.0, std::abs(reduced->get_intercept(0))))
                    << "step " << k;
            }
        }
    }
}

/** @brief A writer under intercept alone centers and does not scale: it runs the path of a reader on data that
 *  were centered beforehand, with the same actions and degrees of freedom and the same coefficients and RSS.
 *  The norms of the working columns are the ones of the centered data. */
TYPED_TEST(CTSolverRulesOfAWriter, InterceptAloneCentersAndDoesNotScale) {
    constexpr double tolerance = 1e-9;
    const Design raw = raw_design();
    Design centered = raw;
    for (Eigen::Index j = 0; j < centered.X.cols(); ++j) { centered.X.col(j).array() -= centered.X.col(j).mean(); }
    for (Eigen::Index j = 0; j < centered.D.cols(); ++j) { centered.D.col(j).array() -= centered.D.col(j).mean(); }
    centered.y.array() -= centered.y.mean();
    for (const double lambda2 : lambda2_values<TypeParam>()) {
        SCOPED_TRACE("lambda2 = " + std::to_string(lambda2));
        Problem w(raw);
        const auto writer = make_solver<TypeParam>(w, options_of({/*normalize=*/false, /*intercept=*/true}, lambda2));
        EXPECT_LE(largest_deviation(w.X, centered.X), 1e-12 * centered.X.cwiseAbs().maxCoeff());
        EXPECT_LE(largest_deviation(w.D, centered.D), 1e-12 * centered.D.cwiseAbs().maxCoeff());
        writer->execute_step(/*T_stop=*/0, /*early_stop=*/false);

        Problem r(centered);
        CTSolverOptions reader_options = options_of({/*normalize=*/false, /*intercept=*/false}, lambda2);
        reader_options.precentered = true;
        const auto reader = make_solver<TypeParam>(r, reader_options);
        reader->execute_step(/*T_stop=*/0, /*early_stop=*/false);

        EXPECT_EQ(writer->get_actions(), reader->get_actions());
        EXPECT_EQ(writer->get_dof(), reader->get_dof());
        // Every variable enters, so the last step is the one at the bound: values are compared before it
        const ct::MatrixXcd full_path = writer->get_beta_path().dense();
        const ct::MatrixXcd full_reader_path = reader->get_beta_path().dense();
        ASSERT_EQ(full_path.cols(), full_reader_path.cols());
        ASSERT_GT(full_path.cols(), 2);
        const ct::MatrixXcd path = full_path.leftCols(full_path.cols() - 1);
        const ct::MatrixXcd reader_path = full_reader_path.leftCols(full_reader_path.cols() - 1);
        EXPECT_LE(largest_deviation(path, reader_path), tolerance * reader_path.cwiseAbs().maxCoeff());
        ASSERT_EQ(writer->get_rss().size(), reader->get_rss().size());
        for (std::size_t k = 0; k + 1 < reader->get_rss().size(); ++k) {
            EXPECT_NEAR(writer->get_rss()[k], reader->get_rss()[k], tolerance * reader->get_rss()[0]) << "step " << k;
        }
    }
}

/** @brief A constant column is dropped whatever the number of rows. Centering leaves the rounding error of
 *  the mean in every entry, and the norm of that residue grows as n^1.5, faster than the bound of the
 *  tolerance. A column that varies by 1e-10 of its mean lies far above the residue and stays. */
TEST(CTSolverRulesOfTheStandardization, AConstantColumnIsDroppedInALongDesignToo) {
    const lg::ScopedWarningsOff quiet(true);
    constexpr Eigen::Index columns = 40;
    for (const Eigen::Index rows : {Eigen::Index{300}, Eigen::Index{2000}, Eigen::Index{20000}}) {
        Design d{ct::MatrixXcd(rows, columns), shifted_columns(rows, 2, 32), shifted_columns(rows, 1, 33).col(0)};
        // Constants of many sizes whose mean is rounded, and beside each a column that varies a little
        std::vector<std::size_t> constants;
        for (Eigen::Index j = 0; j < columns; ++j) {
            const ct::Scalar value(0.37 * static_cast<double>(j + 1), 1e3 / static_cast<double>(j + 3));
            d.X.col(j).setConstant(value);
            if (j % 2 == 1) {
                for (Eigen::Index i = 0; i < rows; ++i) { d.X(i, j) *= 1.0 + 1e-10 * static_cast<double>(i % 5 - 2); }
            } else {
                constants.push_back(static_cast<std::size_t>(j));
            }
        }
        for (const bool normalize : {false, true}) {
            Problem c(d);
            const auto solver = make_solver<lars::CTSolverLARS>(
                c, CTSolverOptions{.normalize = normalize, .intercept = true});
            EXPECT_EQ(solver->get_dropped_indices(), constants) << rows << " rows, normalize = " << normalize;
        }
    }
}

/** @brief The columns are tested on a team as well. The drop set of a solver that only centers is sorted, and
 *  its warnings come in the order of the columns, whatever thread budget it has. The matrix holds 1e6 entries,
 *  the work from which on a team forms. */
TEST(CTSolverRulesOfTheStandardization, TheDropSetOfATeamIsTheOneOfOneThread) {
    const lg::ScopedWarningsOff quiet(true);
    constexpr Eigen::Index size = 1000;
    const std::vector<std::size_t> dropped{3, 250, 499, 500, 750, 999, 1002};
    Design wide{shifted_columns(size, size, 21), shifted_columns(size, 5, 22), {}};
    wide.y = wide.X.col(1) * 2.0 + wide.D.col(0);
    for (const std::size_t j : dropped) {
        if (j < static_cast<std::size_t>(size)) {
            // The mean of 1,000 such entries is rounded, so the centered column is no exact zero
            const ct::Scalar value(3.3 + 0.1 * static_cast<double>(j % 7), 0.7);
            wide.X.col(static_cast<Eigen::Index>(j)).setConstant(value);
        } else {
            wide.D.col(static_cast<Eigen::Index>(j) - size).setZero();
        }
    }
    for (const int n_threads : {1, 4}) {
        Problem c(wide);
        const auto solver = make_solver<lars::CTSolverLARS>(
            c, CTSolverOptions{.normalize = false, .intercept = true, .n_threads = n_threads});
        EXPECT_EQ(solver->get_dropped_indices(), dropped) << "n_threads = " << n_threads;
        EXPECT_EQ(solver->get_warnings(), drop_warnings(dropped)) << "n_threads = " << n_threads;
    }
}


// ------------------------------------------------------------------------------------------------
// Entries that are not finite
// ------------------------------------------------------------------------------------------------

/** @brief A solver that centers or scales refuses a NaN or an infinity in the response before it writes, and
 *  names the first such entry. */
TYPED_TEST(CTSolverRulesOfAWriter, AResponseThatIsNotFiniteIsRefused) {
    struct Entry {
        Eigen::Index row;
        ct::Scalar value;
        std::string text;
    };
    const std::string reason = " is not finite (NaN or Inf in the real or imaginary part; 0-based index). Got: ";
    const std::vector<Entry> entries{{0, {1.5, nan_value}, "y(0)" + reason + "(1.5, NaN)."},
                                     {17, {inf_value, -2.0}, "y(17)" + reason + "(Inf, -2)."},
                                     {39, {0.25, -inf_value}, "y(39)" + reason + "(0.25, -Inf)."}};
    const std::string advice = " Clean or impute this entry before constructing the solver.";
    for (const Flags& flags : writer_flags) {
        for (const double lambda2 : lambda2_values<TypeParam>()) {
            const CTSolverOptions options = options_of(flags, lambda2);
            Design all_entries = raw_design();
            for (const Entry& entry : entries) {
                Design design = raw_design();
                design.y(entry.row) = entry.value;
                all_entries.y(entry.row) = entry.value;
                expect_refused_construction<TypeParam>(design, options,
                                                       tag_of<TypeParam>() + ": " + entry.text + advice);
            }
            expect_refused_construction<TypeParam>(all_entries, options,
                                                   tag_of<TypeParam>() + ": " + entries.front().text + advice);
        }
    }
}

/** @brief A solver that neither centers nor scales takes the data as given, also with an entry of the response
 *  that is not finite. */
TYPED_TEST(CTSolverRulesOfAWriter, AReaderTakesAResponseThatIsNotFinite) {
    for (const bool precentered : {false, true}) {
        Design design = raw_design();
        design.y(17) = ct::Scalar(inf_value, nan_value);
        Problem c(design);
        CTSolverOptions options = options_of({/*normalize=*/false, /*intercept=*/false}, 0.5);
        options.precentered = precentered;
        SCOPED_TRACE(describe(options));
        EXPECT_NO_THROW((void)make_solver<TypeParam>(c, options));
        EXPECT_TRUE(c.keeps_its_bits());
    }
}


// ------------------------------------------------------------------------------------------------
// The tag of a text during the construction
// ------------------------------------------------------------------------------------------------

/** @brief The refusal of an entry of X or D that is not finite carries the tag of the solver that is built. */
TYPED_TEST(CTSolverRulesOfAWriter, ARefusedEntryOfTheDesignCarriesTheTagOfTheSolver) {
    const auto refusal = [](const std::string& matrix, const std::string& entry, const std::string& column) {
        return tag_of<TypeParam>() + ": " + matrix + entry + " is not finite (NaN or Inf in the real or imaginary "
               "part; 0-based indices). Got: (1.5, NaN). A writer standardizes " + matrix +
               " in place, which turns that column into NaN: clean or impute column " + column +
               " before constructing the solver, or construct a reader (normalize = false, intercept = false).";
    };
    for (const Flags& flags : writer_flags) {
        const CTSolverOptions options = options_of(flags, 0.5);
        Design wrong_X = raw_design();
        wrong_X.X(5, 2) = ct::Scalar(1.5, nan_value);
        expect_refused_construction<TypeParam>(wrong_X, options, refusal("X", "(5, 2)", "2"));
        Design wrong_D = raw_design();
        wrong_D.D(0, 6) = ct::Scalar(1.5, nan_value);
        expect_refused_construction<TypeParam>(wrong_D, options, refusal("D", "(0, 6)", "6"));
    }
}

/** @brief The refusal of a matrix that another solver holds carries the tag of the solver that is built, not
 *  the one of the holder, for X and for D. */
TYPED_TEST(CTSolverRulesOfAWriter, TheRefusalOfAHeldMatrixCarriesTheTagOfTheSolver) {
    const auto refusal = [](const std::string& matrix) {
        return tag_of<TypeParam>() + ": the input matrix " + matrix + " is already held by another live CT-solver or "
               "CT-Rex selector, which preprocessed it in place, also through a view that shares its memory. A "
               "second in-place preprocessing is not idempotent (it moves the data by rounding) and would corrupt "
               "both. Standardize once in front and construct the solvers with normalize = false and intercept = "
               "false (a reader claims no buffer), or restore() the holder, or let it go out of scope first.";
    };
    const CTSolverOptions options = options_of({/*normalize=*/true, /*intercept=*/true}, 0.5);
    Problem held(raw_design());
    const auto holder = make_solver<lars::CTSolverLARS>(held, options);
    const ct::MatrixXcd X_held = held.X, D_held = held.D;

    Problem other(raw_design());
    const auto build = [&](MatMap& X, MatMap& D) {
        if constexpr (is_informed<TypeParam>) {
            const TypeParam solver(X, D, other.y_map, Eigen::VectorXi::Zero(num_predictors), options);
        } else {
            const TypeParam solver(X, D, other.y_map, options);
        }
    };
    expect_refusal<std::logic_error>([&] { build(held.X_map, other.D_map); }, refusal("X"));
    expect_refusal<std::logic_error>([&] { build(other.X_map, held.D_map); }, refusal("D"));

    EXPECT_TRUE(other.keeps_its_bits());
    EXPECT_FALSE(other.is_claimed()) << "a refused solver holds nothing";
    EXPECT_TRUE(same_bits(held.X, X_held) && same_bits(held.D, D_held)) << "the data of the holder stay";
    EXPECT_TRUE(holder->holds_preprocessed());
}

/** @brief The warnings that a constructor prints carry the tag of the solver that is built, the one about a
 *  dropped column and the one about data that are standardized already. The recorded texts have no tag. */
TYPED_TEST(CTSolverRulesOfAWriter, ThePrintedWarningsOfAConstructorCarryTheTagOfTheSolver) {
    const std::string tag = tag_of<TypeParam>();
    lg::ScopedWarningCollector printed;
    {
        const CTSolverOptions options = options_of({/*normalize=*/true, /*intercept=*/true}, 0.5);
        Problem c(design_without_variation_in_four_columns());
        const auto solver = make_solver<TypeParam>(c, options);
        const std::vector<std::string> expected = drop_warnings({3, 7, 11, 15});
        EXPECT_EQ(printed.take(), behind_the_tag(tag, expected));
        EXPECT_EQ(solver->get_warnings(), expected);
    }
    {
        Design centered = raw_design();
        centered.X.rowwise() -= centered.X.colwise().mean().eval();
        centered.D.rowwise() -= centered.D.colwise().mean().eval();
        const auto text = [](const std::string& matrix) {
            return "the input matrix " + matrix + " was already centered (every column within 1e-10) before this "
                   "solver preprocessed it in place. The second transformation moves the data by rounding. If " +
                   matrix + " was standardized in front, construct the solver with normalize = false and intercept "
                   "= false, and with precentered = true for centered data. If another solver preprocessed it, call "
                   "restore() on that solver first.";
        };
        Problem c(centered);
        const auto solver = make_solver<TypeParam>(c, options_of({/*normalize=*/false, /*intercept=*/true}, 0.5));
        const std::vector<std::string> expected{text("X"), text("D")};
        EXPECT_EQ(printed.take(), behind_the_tag(tag, expected));
        EXPECT_EQ(solver->get_warnings(), expected);
    }
}

namespace {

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

}  // namespace

/** @brief The progress lines of a constructor with verbose name the solver that is built, and an elastic net
 *  does not call itself CT-LARS. */
TYPED_TEST(CTSolverRulesOfAWriter, TheProgressLinesOfAConstructorNameTheSolver) {
    const std::string tag = tag_of<TypeParam>();
    CTSolverOptions options = options_of({/*normalize=*/true, /*intercept=*/true}, 0.5);
    options.verbose = true;
    Problem c(raw_design());
    const ProgressLines progress;
    const auto solver = make_solver<TypeParam>(c, options);
    const std::vector<std::string> lines = ProgressLines::lines();
    ASSERT_FALSE(lines.empty());
    EXPECT_EQ(lines.front().rfind("[Info] " + tag + " sequence", 0), 0u) << lines.front();
    for (const std::string& line : lines) {
        if (tag != "CTLARS") { EXPECT_EQ(line.find("CTLARS"), std::string::npos) << line; }
    }
}


// ------------------------------------------------------------------------------------------------
// lambda2 and the getters of the inputs
// ------------------------------------------------------------------------------------------------

/** @brief The tests of the solvers that read lambda2. */
template <typename T>
class CTSolverRulesOfAnElasticNet : public ::testing::Test {};

using ElasticNets = ::testing::Types<lars::CTSolverENET, lars::CTSolverENETAug, lars::CTSolverIENET,
                                     lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverRulesOfAnElasticNet, ElasticNets);

/** @brief An infinite lambda2 is refused under every flag before X or D is written. A large finite one builds. */
TYPED_TEST(CTSolverRulesOfAnElasticNet, AnInfiniteLambda2IsRefused) {
    const Design design = raw_design();
    for (const Flags& flags : {Flags{false, false}, Flags{false, true}, Flags{true, false}, Flags{true, true}}) {
        expect_refused_construction<TypeParam>(design, options_of(flags, inf_value),
                                               tag_of<TypeParam>() + ": lambda2 must be finite. Got: Inf");
        Problem c(design);
        EXPECT_NO_THROW((void)make_solver<TypeParam>(c, options_of(flags, 1e10)));
    }
}

/** @brief A NaN and a negative lambda2, minus infinity included, are refused as negative values are, before X or
 *  D is written. */
TYPED_TEST(CTSolverRulesOfAnElasticNet, ANaNAndANegativeLambda2KeepTheirSentence) {
    const Design design = raw_design();
    const std::string sentence = tag_of<TypeParam>() + ": lambda2 must be >= 0. Got: ";
    for (const Flags& flags : {Flags{false, false}, Flags{true, true}}) {
        expect_refused_construction<TypeParam>(design, options_of(flags, nan_value), sentence + "NaN");
        expect_refused_construction<TypeParam>(design, options_of(flags, -inf_value), sentence + "-Inf");
        expect_refused_construction<TypeParam>(design, options_of(flags, -0.5), sentence + "-0.5");
    }
}

/** @brief A solver with a getter of lambda2 that returns a double and does not throw. */
template <typename T>
concept ReportsLambda2 = requires(const T& solver) {
    { solver.get_lambda2() } noexcept -> std::same_as<double>;
};

/** @brief Every elastic net reports the lambda2 of its options, 0.1 by default, also after a load. */
TYPED_TEST(CTSolverRulesOfAnElasticNet, TheLambda2OfTheOptionsIsReported) {
    if constexpr (ReportsLambda2<TypeParam>) {
        Problem c(raw_design());
        for (const double lambda2 : {0.0, 0.5}) {
            const auto solver = make_solver<TypeParam>(c, options_of({false, false}, lambda2));
            EXPECT_EQ(solver->get_lambda2(), lambda2);
            const std::string file = ::testing::TempDir() + "ctrex_rules_lambda2_" + tag_of<TypeParam>() + ".bin";
            solver->save(file);
            EXPECT_EQ(TypeParam::load(file, c.X_map, c.D_map).get_lambda2(), lambda2);
            std::remove(file.c_str());
        }
        EXPECT_EQ(make_solver<TypeParam>(c, CTSolverOptions{})->get_lambda2(), 0.1);
    } else {
        FAIL() << tag_of<TypeParam>() << " has no get_lambda2() that returns a double and is noexcept";
    }
}

/** @brief The tests of the solvers that take groups. */
template <typename T>
class CTSolverRulesOfAnInformedElasticNet : public ::testing::Test {};

using InformedElasticNets = ::testing::Types<lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverRulesOfAnInformedElasticNet, InformedElasticNets);

/** @brief A solver with a getter of the number of groups that returns a std::size_t and does not throw. */
template <typename T>
concept ReportsItsNumberOfGroups = requires(const T& solver) {
    { solver.get_num_groups() } noexcept -> std::same_as<std::size_t>;
};

/** @brief An informed elastic net reports the number of its groups and not the one of its columns: three groups
 *  whose members are no neighbours, over eight predictors and two layers of dummies, also after a load. */
TYPED_TEST(CTSolverRulesOfAnInformedElasticNet, TheNumberOfGroupsIsReported) {
    if constexpr (ReportsItsNumberOfGroups<TypeParam>) {
        Design design = raw_design();
        design.D = shifted_columns(num_rows, 2 * num_predictors, 7);
        Eigen::VectorXi groups(num_predictors);
        groups << 2, 0, 1, 0, 2, 1, 1, 0;
        for (const double lambda2 : {0.0, 0.5}) {
            Problem c(design);
            const TypeParam solver(c.X_map, c.D_map, c.y_map, groups, options_of({false, false}, lambda2));
            EXPECT_EQ(solver.get_num_groups(), 3u) << "lambda2 = " << lambda2;
            const std::string file = ::testing::TempDir() + "ctrex_rules_groups_" + tag_of<TypeParam>() + ".bin";
            solver.save(file);
            EXPECT_EQ(TypeParam::load(file, c.X_map, c.D_map).get_num_groups(), 3u) << "lambda2 = " << lambda2;
            std::remove(file.c_str());
        }
    } else {
        FAIL() << tag_of<TypeParam>() << " has no get_num_groups() that returns a std::size_t and is noexcept";
    }
}


// ------------------------------------------------------------------------------------------------
// The step argument of get_intercept()
// ------------------------------------------------------------------------------------------------

/** @brief The tests of all six solvers. */
template <typename T>
class CTSolverRulesOfEverySolver : public ::testing::Test {};

using EverySolver = ::testing::Types<lars::CTSolverLARS, omp::CTSolverOMP, lars::CTSolverENET,
                                     lars::CTSolverENETAug, lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverRulesOfEverySolver, EverySolver);

/** @brief get_intercept() refuses a step outside of the path under its own name, and get_beta() keeps its text. */
TYPED_TEST(CTSolverRulesOfEverySolver, GetInterceptNamesItselfWhenItRefusesAStep) {
    const std::string tag = tag_of<TypeParam>();
    for (const bool normalize : {false, true}) {
        for (const double lambda2 : lambda2_values<TypeParam>()) {
            const CTSolverOptions options = options_of({normalize, /*intercept=*/true}, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(raw_design());
            const auto solver = make_solver<TypeParam>(c, options);
            solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
            const int last = static_cast<int>(solver->get_num_steps());
            ASSERT_GE(last, 2);
            for (const int step : {last + 1, 999, -2}) {
                const std::string rest = "step must be in [0, " + std::to_string(last) +
                                         "], or -1 for the last step. Got: " + std::to_string(step);
                expect_refusal<std::out_of_range>([&] { (void)solver->get_intercept(step); },
                                                  tag + ": get_intercept(): " + rest);
                expect_refusal<std::out_of_range>([&] { (void)solver->get_beta(step); },
                                                  tag + ": get_beta(): " + rest);
            }
        }
    }
}

/** @brief At every step of the path the intercept is the mean of y minus the means of the raw columns times the
 *  coefficients of get_beta(), and -1 reads the last step. Without an intercept 0 comes back for any step. */
TYPED_TEST(CTSolverRulesOfEverySolver, TheInterceptBelongsToTheCoefficientsOfItsStep) {
    for (const double lambda2 : lambda2_values<TypeParam>()) {
        for (const bool normalize : {false, true}) {
            const CTSolverOptions options = options_of({normalize, /*intercept=*/true}, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(raw_design());
            const auto solver = make_solver<TypeParam>(c, options);
            solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
            const int last = static_cast<int>(solver->get_num_steps());
            for (int step = 0; step <= last; ++step) {
                const ct::VectorXcd beta = solver->get_beta(step);
                ct::Scalar expected = c.y0.mean();
                for (Eigen::Index j = 0; j < num_predictors; ++j) {
                    expected -= c.X0.col(j).mean() * beta(j) + c.D0.col(j).mean() * beta(num_predictors + j);
                }
                EXPECT_LE(std::abs(solver->get_intercept(step) - expected), 1e-10) << "step " << step;
            }
            EXPECT_EQ(solver->get_intercept(-1), solver->get_intercept(last));
        }
        for (const bool normalize : {false, true}) {
            const CTSolverOptions options = options_of({normalize, /*intercept=*/false}, lambda2);
            SCOPED_TRACE(describe(options));
            Problem c(raw_design());
            const auto solver = make_solver<TypeParam>(c, options);
            solver->execute_step(/*T_stop=*/2, /*early_stop=*/true);
            for (const int step : {-2, -1, 0, 1, 999}) {
                EXPECT_EQ(solver->get_intercept(step), ct::Scalar(0.0, 0.0)) << "step " << step;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The tie band
// ------------------------------------------------------------------------------------------------

/** @brief Reads the tie band of a solver, two protected fields of the base. */
struct TieBand : ctrex::ctsolvers::ad::CTSolverBase {
    static double alpha(const CTSolverBase& solver) { return solver.*(&TieBand::exch_tie_alpha_); }
    static double floor(const CTSolverBase& solver) { return solver.*(&TieBand::exch_tie_floor_); }
};

/** @brief A tie band whose width is negative or not finite or whose floor lies outside [0, 1) is refused: by a
 *  constructor before X or D is written, and by the setter, which leaves the band as it was. */
TYPED_TEST(CTSolverRulesOfEverySolver, ATieBandOutOfRangeIsRefused) {
    const std::string alpha_text = ": exch_tie_alpha must be >= 0 and finite. Got: ";
    const std::string floor_text = ": exch_tie_floor must be in [0, 1). Got: ";
    const std::vector<std::pair<double, std::string>> bad_alphas{
        {-0.25, "-0.25"}, {nan_value, "NaN"}, {inf_value, "Inf"}, {-inf_value, "-Inf"}};
    const std::vector<std::pair<double, std::string>> bad_floors{
        {7.0, "7"}, {1.0, "1"}, {-0.1, "-0.1"}, {nan_value, "NaN"}, {inf_value, "Inf"}};

    const Design design = raw_design();
    for (const Flags& flags : {Flags{false, false}, Flags{true, true}}) {
        for (const auto& [alpha, number] : bad_alphas) {
            CTSolverOptions options = options_of(flags, 0.5);
            options.exch_tie_alpha = alpha;
            expect_refused_construction<TypeParam>(design, options, "CT-solver" + alpha_text + number);
        }
        for (const auto& [floor, number] : bad_floors) {
            // The floor is checked also while the band is off
            for (const double alpha : {0.0, 0.25}) {
                CTSolverOptions options = options_of(flags, 0.5);
                options.exch_tie_alpha = alpha;
                options.exch_tie_floor = floor;
                expect_refused_construction<TypeParam>(design, options, "CT-solver" + floor_text + number);
            }
        }
    }

    Problem c(design);
    CTSolverOptions options = options_of({false, false}, 0.5);
    options.exch_tie_alpha = 0.25;
    options.exch_tie_floor = 0.0;
    const auto solver = make_solver<TypeParam>(c, options);
    for (const auto& [alpha, number] : bad_alphas) {
        expect_refusal<std::invalid_argument>([&] { solver->set_exchangeable_tie(alpha, 0.75); },
                                              tag_of<TypeParam>() + alpha_text + number);
    }
    for (const auto& [floor, number] : bad_floors) {
        expect_refusal<std::invalid_argument>([&] { solver->set_exchangeable_tie(0.5, floor); },
                                              tag_of<TypeParam>() + floor_text + number);
    }
    EXPECT_EQ(TieBand::alpha(*solver), 0.25);
    EXPECT_EQ(TieBand::floor(*solver), 0.0);
    solver->set_exchangeable_tie(0.5, 0.999);
    EXPECT_EQ(TieBand::alpha(*solver), 0.5);
    EXPECT_EQ(TieBand::floor(*solver), 0.999);
}

// ------------------------------------------------------------------------------------------------
// The tie seed
// ------------------------------------------------------------------------------------------------

/** @brief A tie seed above 2^32 - 1, whose upper bits the engine cannot take, is refused: by a constructor before X
 *  or D is written, and by the setter, which leaves the engine as it was. The largest seed is taken. */
TYPED_TEST(CTSolverRulesOfEverySolver, ATieSeedBeyondTheEngineIsRefused) {
    constexpr long long largest = std::numeric_limits<std::uint32_t>::max();
    const std::string text = ": tie_seed must be <= 4294967295. Got: ";
    const std::vector<std::pair<long long, std::string>> bad_seeds{
        {largest + 1, "4294967296"}, {std::numeric_limits<long long>::max(), "9223372036854775807"}};

    const Design design = raw_design();
    for (const Flags& flags : {Flags{false, false}, Flags{true, true}}) {
        for (const auto& [seed, number] : bad_seeds) {
            CTSolverOptions options = options_of(flags, 0.5);
            options.tie_seed = seed;
            expect_refused_construction<TypeParam>(design, options, "CT-solver" + text + number);
        }
    }

    Problem c(design);
    CTSolverOptions options = options_of({false, false}, 0.5);
    options.tie_seed = largest;
    const auto solver = make_solver<TypeParam>(c, options);
    const std::mt19937 of_the_largest(std::numeric_limits<std::uint32_t>::max());
    EXPECT_TRUE(solver->get_rng() == of_the_largest);
    solver->set_tie_seed(7);
    for (const auto& [seed, number] : bad_seeds) {
        expect_refusal<std::invalid_argument>([&] { solver->set_tie_seed(seed); },
                                              tag_of<TypeParam>() + text + number);
        EXPECT_TRUE(solver->get_rng() == std::mt19937(7u)) << "a refused seed must change nothing";
    }
    solver->set_tie_seed(largest);
    EXPECT_TRUE(solver->get_rng() == of_the_largest);
}

/** @brief A tie seed below 0 is drawn from std::random_device by the setter as by the options: two solvers get two
 *  engines, and none is that of the seed 2^32 - 1, the bits of -1. */
TYPED_TEST(CTSolverRulesOfEverySolver, ANegativeTieSeedOfTheSetterIsDrawn) {
    Problem c(raw_design());
    const auto first = make_solver<TypeParam>(c, options_of({false, false}, 0.5));
    const auto second = make_solver<TypeParam>(c, options_of({false, false}, 0.5));
    for (const long long seed : {-1LL, std::numeric_limits<long long>::min()}) {
        first->set_tie_seed(seed);
        second->set_tie_seed(seed);
        // Each comparison is equal with probability 2^-32
        EXPECT_FALSE(first->get_rng() == second->get_rng()) << "seed " << seed;
        EXPECT_FALSE(first->get_rng() == std::mt19937(static_cast<std::uint32_t>(seed))) << "seed " << seed;
        const std::mt19937 former = first->get_rng();
        first->set_tie_seed(seed);
        EXPECT_FALSE(first->get_rng() == former) << "seed " << seed << ", set again";
    }
}

// ------------------------------------------------------------------------------------------------
// The Kahan refresh interval
// ------------------------------------------------------------------------------------------------

/** @brief CT-ENET recomputes its correlations in every step, so it refuses a refresh interval, also through a
 *  reference to CT-LARS. CT-LARS and CT-IENET read the interval and take it. */
TEST(CTSolverRulesOfCTENET, AKahanRefreshIntervalIsRefused) {
    const std::string text = "CTENET: the Kahan refresh interval is not read by this solver, which recomputes its "
                             "correlations in every step. Got: ";
    Problem c(raw_design());
    const CTSolverOptions reader = options_of({false, false}, 0.5);
    const auto enet = make_solver<lars::CTSolverENET>(c, reader);
    for (const std::size_t interval : {std::size_t{30}, std::size_t{0}, enet->get_kahan_refresh_interval()}) {
        const std::string expected = text + std::to_string(interval);
        expect_refusal<std::invalid_argument>([&] { enet->set_kahan_refresh_interval(interval); }, expected);
        lars::CTSolverLARS& as_lars = *enet;
        expect_refusal<std::invalid_argument>([&] { as_lars.set_kahan_refresh_interval(interval); }, expected);
    }
    const auto lars_solver = make_solver<lars::CTSolverLARS>(c, reader);
    lars_solver->set_kahan_refresh_interval(30);
    EXPECT_EQ(lars_solver->get_kahan_refresh_interval(), 30u);
    const auto ienet = make_solver<lars::CTSolverIENET>(c, reader);
    ienet->set_kahan_refresh_interval(30);
    EXPECT_EQ(ienet->get_kahan_refresh_interval(), 30u);
}

}  // namespace ctrex::test::ctsolvers::ad::shared_rules
