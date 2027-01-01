// The length of a step of the path solvers. A column joins where its correlation modulus reaches the level of the
// active ones, a tied column joins at once in a step of length 0, and no tolerance of the options takes part. So
// the path follows the definition of complex LARS also at ties, and it ends at least squares.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
using ctrex::ctsolvers::ad::CTSolverBase;
using ctrex::ctsolvers::ad::CTSolverOptions;

namespace ctrex::test::ctsolvers::ad::step_rule {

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

    /** @brief Returns the columns of X and D side by side. */
    ct::MatrixXcd columns() const {
        ct::MatrixXcd Z(X.rows(), X.cols() + D.cols());
        Z << X, D;
        return Z;
    }
};

/** @brief Seeded complex Gaussian columns. */
ct::MatrixXcd drawn(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    return M;
}

/** @brief 30 rows, 6 variables and 6 dummies of unit norm, three active variables and noise. */
Design plain_design(std::uint64_t seed) {
    constexpr Eigen::Index n = 30, p = 6;
    Design d{drawn(n, p, seed), drawn(n, p, seed + 100000), drawn(n, 1, seed + 200000).col(0)};
    for (Eigen::Index j = 0; j < p; ++j) {
        d.X.col(j).normalize();
        d.D.col(j).normalize();
    }
    d.y += 2.0 * d.X.col(0) - d.X.col(1) + ct::Scalar(0.0, 1.0) * d.X.col(3);
    return d;
}

/** @brief The plain design with its first @p tied variables scaled to one correlation modulus with y, the
 *  largest of all. The columns are not orthogonal. */
Design tied_at_the_start(std::uint64_t seed, Eigen::Index tied) {
    Design d = plain_design(seed);
    const Eigen::VectorXd c = (d.columns().adjoint() * d.y).cwiseAbs();
    for (Eigen::Index j = 0; j < tied; ++j) { d.X.col(j) *= 1.5 * c.maxCoeff() / c(j); }
    return d;
}

/** @brief The plain design with its last three variables replaced: they are orthonormal, orthogonal to all other
 *  columns, and have one small correlation modulus with y. So they are tied when the path reaches them. */
Design tied_in_the_middle(std::uint64_t seed) {
    Design d = plain_design(seed);
    const Eigen::Index n = d.X.rows();
    ct::MatrixXcd others(n, 9);
    others << d.X.leftCols(3), d.D;
    const ct::MatrixXcd Q = Eigen::HouseholderQR<ct::MatrixXcd>(others).householderQ() * ct::MatrixXcd::Identity(n, 9);
    ct::MatrixXcd rest = drawn(n, 3, seed + 300000);
    rest -= Q * (Q.adjoint() * rest);
    const ct::MatrixXcd E = Eigen::HouseholderQR<ct::MatrixXcd>(rest).householderQ() * ct::MatrixXcd::Identity(n, 3);
    d.y -= E * (E.adjoint() * d.y);
    const double level = 0.25 * (others.adjoint() * d.y).cwiseAbs().maxCoeff();
    for (Eigen::Index j = 0; j < 3; ++j) {
        d.X.col(3 + j) = E.col(j);
        d.y += level * std::polar(1.0, 0.9 * static_cast<double>(j)) * E.col(j);
    }
    return d;
}

/** @brief The solvers that take groups. */
template <typename T>
constexpr bool is_informed = std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The columns as given: no scaling, no centering. */
CTSolverOptions reader_options(double lambda2 = 0.0) {
    return CTSolverOptions{.normalize = false, .intercept = false, .lambda2 = lambda2};
}

/** @brief A solver of type T after its path on a copy of the design, without warnings on the console. */
template <typename T>
struct Path {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    MatMap X_map, D_map;
    VecMap y_map;
    std::unique_ptr<T> solver;

    Path(const Design& d, const CTSolverOptions& options, std::size_t T_stop = 0)
        : X(d.X), D(d.D), y(d.y), X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()),
          y_map(y.data(), y.size()) {
        const lg::ScopedWarningsOff quiet(true);
        if constexpr (is_informed<T>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < X.cols(); ++j) { groups(j) = static_cast<int>(j / 3); }
            solver = std::make_unique<T>(X_map, D_map, y_map, groups, options);
        } else {
            solver = std::make_unique<T>(X_map, D_map, y_map, options);
        }
        solver->execute_step(T_stop, /*early_stop=*/T_stop > 0);
    }
};

/** @brief How far a path of plain LARS is from its definition. */
struct Distance {
    double above = 0.0;   ///< an inactive column above the lowest active one, in units of the first knot
    double spread = 0.0;  ///< the active moduli apart, in units of the first knot
    double end = 0.0;     ///< the last RSS off least squares, in units of |y|^2
};

/** @brief Measures a path at lambda2 = 0 on columns as given. The active set of a step comes from the actions:
 *  after a step of length 0 an active column still has the coefficient 0. */
template <typename T>
Distance distance_from_the_definition(const Design& d, const T& solver) {
    const ct::MatrixXcd Z = d.columns();
    const double first_knot = (Z.adjoint() * d.y).cwiseAbs().maxCoeff();
    std::vector<int> state(static_cast<std::size_t>(Z.cols()), 0);  // 0 inactive, 1 active, 2 refused
    Distance distance;
    const auto& actions = solver.get_actions();
    for (std::size_t k = 0; k < actions.size(); ++k) {
        for (const int action : actions[k]) {
            state[static_cast<std::size_t>(std::abs(action) - 1)] = action > 0 ? 1 : 2;
        }
        const ct::VectorXcd c = Z.adjoint() * (d.y - Z * solver.get_beta(static_cast<int>(k + 1)));
        double lowest = std::numeric_limits<double>::max(), highest = 0.0, inactive = 0.0;
        for (Eigen::Index j = 0; j < c.size(); ++j) {
            const double modulus = std::abs(c(j));
            if (state[static_cast<std::size_t>(j)] == 1) {
                lowest = std::min(lowest, modulus);
                highest = std::max(highest, modulus);
            } else if (state[static_cast<std::size_t>(j)] == 0) {
                inactive = std::max(inactive, modulus);
            }
        }
        distance.above = std::max(distance.above, (inactive - lowest) / first_knot);
        distance.spread = std::max(distance.spread, (highest - lowest) / first_knot);
    }
    const ct::VectorXcd fit = Z * Eigen::CompleteOrthogonalDecomposition<ct::MatrixXcd>(Z).solve(d.y);
    distance.end = std::abs(solver.get_rss().back() - (d.y - fit).squaredNorm()) / d.y.squaredNorm();
    return distance;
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
    }
};

}  // namespace


// ========================================================================================
// The joining time of one column
// ========================================================================================

/** @brief Two moduli within 2^-32 of each other, relative to the larger, are tied. */
TEST(CTSolverJoiningTime, TheTieToleranceIsTwoToTheMinus32) {
    EXPECT_EQ(CTSolverBase::corr_tie_tolerance, 0x1p-32);
}

/** @brief Four columns whose joining time is known by hand, as fractions of the full step. */
TEST(CTSolverJoiningTime, AColumnJoinsWhereItReachesTheLevel) {
    struct Case { ct::Scalar alpha; ct::Scalar kappa; double fraction; };
    for (const Case& c : {Case{{0.0, 0.0}, {0.5, 0.0}, 0.5}, Case{{0.0, 1.0}, {0.5, 0.0}, 0.375},
                          Case{{1.0, 0.0}, {0.5, 0.0}, 0.75}, Case{{2.0, 0.0}, {0.5, 0.0}, 0.5}}) {
        EXPECT_DOUBLE_EQ(StepProbe::joining_fraction(c.alpha, c.kappa), c.fraction)
            << "alpha = " << c.alpha << ", kappa = " << c.kappa;
    }
}

/** @brief On 2,000 drawn columns the joining time solves |kappa - t alpha| = 1 - t, lies in (0, 1], and before it
 *  the column is below the level. */
TEST(CTSolverJoiningTime, TheJoiningTimeIsTheFirstRootOfTheLevelEquation) {
    const ct::MatrixXcd draws = drawn(2000, 2, 77);
    for (Eigen::Index i = 0; i < draws.rows(); ++i) {
        const ct::Scalar alpha = 1.5 * draws(i, 0);
        const double modulus = 0.05 + 0.9 * std::abs(std::tanh(draws(i, 1).real()));
        const ct::Scalar kappa = std::polar(modulus, std::arg(draws(i, 1)));
        const double t = StepProbe::joining_fraction(alpha, kappa);
        ASSERT_GT(t, 0.0) << "alpha = " << alpha << ", kappa = " << kappa;
        ASSERT_LE(t, 1.0 + 1e-12);
        ASSERT_NEAR(std::abs(kappa - t * alpha), 1.0 - t, 1e-12) << "alpha = " << alpha << ", kappa = " << kappa;
        for (const double share : {0.25, 0.5, 0.75, 0.99}) {
            ASSERT_LT(std::abs(kappa - share * t * alpha), 1.0 - share * t) << "a root lies before the joining time";
        }
    }
}

/** @brief A tied column joins at once, also one that would fall behind the active ones. The tie reaches 2^-32
 *  of the modulus below the level and no further: 3/4 of it is tied, 3/2 of it is not. */
TEST(CTSolverJoiningTime, ATiedColumnJoinsAtOnce) {
    const ct::Scalar at_the_level = std::polar(1.0, 0.4);
    const ct::Scalar rises = std::polar(0.5, 2.0), falls_behind = 2.0 * at_the_level;
    for (const ct::Scalar alpha : {rises, falls_behind, ct::Scalar(0.0, 0.0)}) {
        EXPECT_EQ(StepProbe::joining_fraction(alpha, at_the_level), 0.0) << "alpha = " << alpha;
        const ct::Scalar inside = (1.0 - 0.75 * 0x1p-32) * at_the_level, outside = (1.0 - 1.5 * 0x1p-32) * at_the_level;
        EXPECT_EQ(StepProbe::joining_fraction(alpha, inside), 0.0) << "alpha = " << alpha;
        EXPECT_GT(StepProbe::joining_fraction(alpha, outside), 0.0) << "alpha = " << alpha;
    }
}


// ========================================================================================
// The path of the five path solvers
// ========================================================================================

/** @brief The tests of every path solver at lambda2 = 0, where all five follow the path of plain complex LARS. */
template <typename T>
class CTSolverStepRule : public ::testing::Test {};

using PathSolvers = ::testing::Types<lars::CTSolverLARS, lars::CTSolverENET, lars::CTSolverENETAug, lars::CTSolverIENET,
                                     lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverStepRule, PathSolvers, NameOfASolver);

/** @brief Orthonormal columns, three of them with |x^H y| = 2. They join at the knot 2 in three steps, of which
 *  the first two have the length 0, and the path ends at least squares, the coefficients x^H y. */
TYPED_TEST(CTSolverStepRule, ThreeTiedColumnsJoinAtOneKnot) {
    constexpr Eigen::Index n = 12;
    Design d{ct::MatrixXcd::Zero(n, 6), ct::MatrixXcd::Zero(n, 6), ct::VectorXcd::Zero(n)};
    for (Eigen::Index j = 0; j < 6; ++j) {
        d.X(j, j) = 1.0;
        d.D(j + 6, j) = 1.0;
    }
    const std::vector<ct::Scalar> coefficients{{2.0, 0.0}, {0.0, 2.0}, {-2.0, 0.0},
                                               {1.0, 0.0}, {0.5, 0.0}, {0.25, 0.0}};
    for (Eigen::Index j = 0; j < 6; ++j) { d.y(j) = coefficients[static_cast<std::size_t>(j)]; }

    const Path<TypeParam> path(d, reader_options());
    const std::vector<double>& knots = path.solver->get_lambda();
    const std::vector<double>& rss = path.solver->get_rss();
    ASSERT_GE(knots.size(), 6u);
    EXPECT_EQ(knots[0], 2.0);
    EXPECT_EQ(knots[1], 2.0);
    EXPECT_EQ(knots[2], 2.0);
    EXPECT_EQ(rss[1], rss[0]) << "the first step has the length 0";
    EXPECT_EQ(rss[2], rss[0]) << "the second step has the length 0";
    EXPECT_LT(rss[3], rss[0]);
    EXPECT_EQ(path.solver->get_beta(2).cwiseAbs().maxCoeff(), 0.0);

    const ct::VectorXcd beta = path.solver->get_beta();
    for (Eigen::Index j = 0; j < 6; ++j) {
        EXPECT_NEAR(std::abs(beta(j) - coefficients[static_cast<std::size_t>(j)]), 0.0, 1e-12) << "variable " << j;
    }
    EXPECT_LT(rss.back(), 1e-24);
}

/** @brief On 8 data sets per family, without a tie, with two and four columns tied at the start and with three
 *  tied in the middle: after every step the active columns have one correlation modulus, no inactive column lies
 *  above it, and the path ends at least squares. */
TYPED_TEST(CTSolverStepRule, ThePathFollowsTheDefinitionAlsoAtTies) {
    for (int family = 0; family < 4; ++family) {
        for (std::uint64_t seed = 1; seed <= 8; ++seed) {
            SCOPED_TRACE(::testing::Message() << "family " << family << ", seed " << seed);
            const Design d = family == 0 ? plain_design(seed) : family == 1 ? tied_at_the_start(seed, 2)
                           : family == 2 ? tied_at_the_start(seed, 4) : tied_in_the_middle(seed);
            const Path<TypeParam> path(d, reader_options());
            const Distance distance = distance_from_the_definition(d, *path.solver);
            EXPECT_LT(distance.above, 1e-9);
            EXPECT_LT(distance.spread, 1e-9);
            EXPECT_LT(distance.end, 1e-9);
        }
    }
}

/** @brief Tied columns with a step of length 0 between them: two tied at the start give one such step, four give
 *  three, and three tied in the middle give two. */
TYPED_TEST(CTSolverStepRule, TiedColumnsJoinInStepsOfLengthZero) {
    const auto steps_of_length_zero = [](const Design& d) {
        const Path<TypeParam> path(d, reader_options());
        const std::vector<double>& rss = path.solver->get_rss();
        int count = 0;
        for (std::size_t k = 1; k < rss.size(); ++k) { count += rss[k] == rss[k - 1]; }
        return count;
    };
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        SCOPED_TRACE(::testing::Message() << "seed " << seed);
        EXPECT_EQ(steps_of_length_zero(plain_design(seed)), 0);
        EXPECT_EQ(steps_of_length_zero(tied_at_the_start(seed, 2)), 1);
        EXPECT_EQ(steps_of_length_zero(tied_at_the_start(seed, 4)), 3);
        EXPECT_EQ(steps_of_length_zero(tied_in_the_middle(seed)), 2);
    }
}

/** @brief Which of two tied columns joins first does not change the path. One of them is made larger by 1e-13
 *  in turn, on 400 data sets: the knots and the RSS of every step agree, at a full path and at early stops. */
TYPED_TEST(CTSolverStepRule, TheOrderOfTiedColumnsDoesNotChangeThePath) {
    for (std::uint64_t seed = 1; seed <= 400; ++seed) {
        SCOPED_TRACE(::testing::Message() << "seed " << seed);
        Design first = tied_at_the_start(seed, 2), second = first;
        first.X.col(0) *= 1.0 + 1e-13;
        second.X.col(1) *= 1.0 + 1e-13;
        for (const std::size_t T_stop : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
            const Path<TypeParam> a(first, reader_options(), T_stop), b(second, reader_options(), T_stop);
            const std::vector<double>& knots_a = a.solver->get_lambda();
            const std::vector<double>& knots_b = b.solver->get_lambda();
            const std::vector<double>& rss_a = a.solver->get_rss();
            const std::vector<double>& rss_b = b.solver->get_rss();
            ASSERT_NE(a.solver->get_actions().at(0), b.solver->get_actions().at(0)) << "the other column joins first";
            ASSERT_EQ(knots_a.size(), knots_b.size());
            for (std::size_t k = 0; k < knots_a.size(); ++k) {
                ASSERT_NEAR(knots_a[k], knots_b[k], 1e-9 * knots_a[0]) << "knot " << k + 1 << ", T_stop " << T_stop;
                ASSERT_NEAR(rss_a[k + 1], rss_b[k + 1], 1e-9 * rss_a[0]) << "step " << k + 1 << ", T_stop " << T_stop;
            }
        }
    }
}

/** @brief At the bound of the active set, with more columns than rows, the last step is the full least-squares
 *  step: the path ends with a residual of rounding size. */
TYPED_TEST(CTSolverStepRule, AtTheBoundThePathEndsAtTheInterpolation) {
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        constexpr Eigen::Index n = 10, p = 8;
        Design d{drawn(n, p, seed), drawn(n, p, seed + 100000), drawn(n, 1, seed + 200000).col(0)};
        const Path<TypeParam> path(d, reader_options());
        EXPECT_EQ(path.solver->get_num_actives(), static_cast<std::size_t>(n));
        EXPECT_LT(path.solver->get_rss().back(), 1e-20 * d.y.squaredNorm()) << "seed " << seed;
    }
}


// ========================================================================================
// A pair of columns that differ by a phase, under a ridge
// ========================================================================================

/** @brief The tests of the two elastic nets with lambda2 > 0. */
template <typename T>
class CTSolverStepRuleUnderARidge : public ::testing::Test {};

using ElasticNets = ::testing::Types<lars::CTSolverENET, lars::CTSolverENETAug>;
TYPED_TEST_SUITE(CTSolverStepRuleUnderARidge, ElasticNets, NameOfASolver);

/** @brief x1 = e1 and x2 = i e1 are no collinear pair under a ridge. They are tied at the start, join at one knot
 *  and share the coefficient: the path ends at 1 + lambda2 times the ridge solution, (1.2, -1.2i, 1, 0.5). */
TYPED_TEST(CTSolverStepRuleUnderARidge, APhasePairSharesItsCoefficient) {
    constexpr Eigen::Index n = 8;
    Design d{ct::MatrixXcd::Zero(n, 4), ct::MatrixXcd::Zero(n, 2), ct::VectorXcd::Zero(n)};
    d.X(0, 0) = 1.0;
    d.X(0, 1) = ct::Scalar(0.0, 1.0);
    d.X(1, 2) = 1.0;
    d.X(2, 3) = 1.0;
    d.D(5, 0) = 1.0;
    d.D(6, 1) = 1.0;
    d.y(0) = 2.0;
    d.y(1) = 1.0;
    d.y(2) = 0.5;

    const Path<TypeParam> path(d, reader_options(/*lambda2=*/0.5));
    const ct::VectorXcd beta = path.solver->get_beta();
    const std::vector<ct::Scalar> expected{{1.2, 0.0}, {0.0, -1.2}, {1.0, 0.0}, {0.5, 0.0}};
    for (Eigen::Index j = 0; j < 4; ++j) {
        EXPECT_NEAR(std::abs(beta(j) - expected[static_cast<std::size_t>(j)]), 0.0, 1e-12) << "variable " << j;
    }
    EXPECT_EQ(path.solver->get_rss().at(1), path.solver->get_rss().at(0)) << "the first step has the length 0";
}

}  // namespace ctrex::test::ctsolvers::ad::step_rule
