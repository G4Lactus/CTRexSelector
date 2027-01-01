// A column that depends on others. The rank test of a new column refuses it at a floor that the tolerance cannot
// lower, and a path solver caps a step at Cmax / A_A, beyond which no column joins. So no coefficient of a path
// with a dependent column runs away, and the path ends at least squares. A path has no step limit: however many
// columns are refused, it goes on to its stop.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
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
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;
using ctrex::ctsolvers::ad::CTSolverBase;
using ctrex::ctsolvers::ad::CTSolverOptions;

namespace ctrex::test::ctsolvers::ad::dependent_columns {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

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

/** @brief How the last column of X depends on others. */
enum class Dependence { PHASE_COPY, SUM };

/** @brief The columns of X that are dependent as a set: the last one and those it is made of. */
std::vector<Eigen::Index> dependent_set(Dependence kind, Eigen::Index p) {
    if (kind == Dependence::PHASE_COPY) { return {0, p - 1}; }
    return {0, 1, p - 1};
}

/** @brief 60 rows, 10 variables and 10 dummies. The last variable is column 0 with another phase, or the sum of
 *  the columns 0 and 1, so X has the rank 9. */
Design design_with_a_dependent_column(Dependence kind, std::uint64_t seed) {
    constexpr Eigen::Index n = 60, p = 10;
    Design d{drawn(n, p, seed), drawn(n, p, seed + 1000), drawn(n, 1, seed + 2000).col(0)};
    if (kind == Dependence::PHASE_COPY) {
        d.X.col(p - 1) = std::polar(1.0, 0.7) * d.X.col(0);
    } else {
        d.X.col(p - 1) = d.X.col(0) + d.X.col(1);
    }
    d.y += 2.0 * d.X.col(0) - d.X.col(1) + d.X.col(5);
    return d;
}

/** @brief The solvers that take groups. */
template <typename T>
constexpr bool is_informed = std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The full path of a solver of type T on a copy of the design, without warnings on the console. */
template <typename T>
struct FullPath {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    MatMap X_map, D_map;
    VecMap y_map;
    std::unique_ptr<T> solver;

    FullPath(const Design& d, const CTSolverOptions& options)
        : X(d.X), D(d.D), y(d.y), X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()),
          y_map(y.data(), y.size()) {
        const lg::ScopedWarningsOff quiet(true);
        if constexpr (is_informed<T>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < X.cols(); ++j) { groups(j) = static_cast<int>(j / 5); }
            solver = std::make_unique<T>(X_map, D_map, y_map, groups, options);
        } else {
            solver = std::make_unique<T>(X_map, D_map, y_map, options);
        }
        solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
    }

    /** @brief Returns how many of the columns are active at the end of the path. */
    int active_among(const std::vector<Eigen::Index>& columns) const {
        const ct::VectorXcd beta = solver->get_beta();
        const auto is_active = [&](Eigen::Index j) { return std::abs(beta(j)) > 0.0; };
        return static_cast<int>(std::ranges::count_if(columns, is_active));
    }
};

/** @brief Scaling without centering and no ridge, so a dependent column is collinear for every solver. */
CTSolverOptions plain_options() { return CTSolverOptions{.normalize = true, .intercept = false, .lambda2 = 0.0}; }

/** @brief Returns the residual sum of squares of least squares of y on the columns of X and D. */
double least_squares_rss(const Design& d) {
    ct::MatrixXcd Z(d.X.rows(), d.X.cols() + d.D.cols());
    Z << d.X, d.D;
    const ct::VectorXcd fit = Z * Eigen::CompleteOrthogonalDecomposition<ct::MatrixXcd>(Z).solve(d.y);
    return (d.y - fit).squaredNorm();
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


/** @brief The tests of every solver on a design with a dependent column. */
template <typename T>
class CTSolverDependentColumn : public ::testing::Test {};

using AllSolvers = ::testing::Types<lars::CTSolverLARS, lars::CTSolverENET, lars::CTSolverENETAug, lars::CTSolverIENET,
                                    lars::CTSolverIENETAug, omp::CTSolverOMP>;
TYPED_TEST_SUITE(CTSolverDependentColumn, AllSolvers, NameOfASolver);

/** @brief The floor is 1e-12 of the squared norm of the new column. */
TEST(CTSolverRankTest, TheFloorIsAPartInATrillion) { EXPECT_EQ(CTSolverBase::rank_tolerance_floor, 1e-12); }

/** @brief On 12 data sets per kind of dependence the dependent columns are never all active, no coefficient
 *  runs away, neither the RSS nor a knot rises along the path, and the path ends at least squares. */
TYPED_TEST(CTSolverDependentColumn, ThePathStaysBoundedAndEndsAtLeastSquares) {
    for (const Dependence kind : {Dependence::PHASE_COPY, Dependence::SUM}) {
        for (std::uint64_t seed = 1; seed <= 12; ++seed) {
            SCOPED_TRACE(std::string(kind == Dependence::PHASE_COPY ? "phase copy" : "sum") + ", seed " +
                         std::to_string(seed));
            const Design d = design_with_a_dependent_column(kind, seed);
            const FullPath<TypeParam> path(d, plain_options());
            const std::vector<Eigen::Index> dependent = dependent_set(kind, d.X.cols());

            EXPECT_LT(path.active_among(dependent), static_cast<int>(dependent.size()));
            EXPECT_LT(path.solver->get_beta().cwiseAbs().maxCoeff(), 10.0) << "the true coefficients are at most 2";

            const std::vector<double>& rss = path.solver->get_rss();
            for (std::size_t k = 1; k < rss.size(); ++k) {
                ASSERT_LE(rss[k], rss[k - 1] * (1.0 + 1e-12)) << "the RSS rises at step " << k;
            }
            // CT-OMP has no knots
            if constexpr (requires { path.solver->get_lambda(); }) {
                const std::vector<double>& knots = path.solver->get_lambda();
                for (std::size_t k = 1; k < knots.size(); ++k) {
                    ASSERT_LE(knots[k], knots[k - 1] * (1.0 + 1e-9)) << "the knot rises at step " << k + 1;
                }
            }
            EXPECT_NEAR(rss.back(), least_squares_rss(d), 1e-9 * d.y.squaredNorm());
        }
    }
}

/** @brief A column at the distance delta from an active one has the test value delta^2. It is refused below the
 *  floor of 1e-12 and joins above it. A tolerance above the floor makes the test stricter, and one below the
 *  floor changes nothing. The response holds the direction that parts the two columns, so the second one is
 *  tried before the path ends, also at the tolerance 1e-8. */
TYPED_TEST(CTSolverDependentColumn, TheRankTestRefusesBelowItsFloorAndTheToleranceCanOnlyRaiseIt) {
    struct Case { double delta; double tol; bool refused; };
    const double default_tol = CTSolverOptions().tol;
    for (const Case& c : {Case{1e-5, default_tol, false}, Case{1e-7, default_tol, true}, Case{1e-5, 1e-8, true},
                          Case{1e-7, 2e-15, true}}) {
        SCOPED_TRACE(::testing::Message() << "delta = " << c.delta << ", tol = " << c.tol);
        constexpr Eigen::Index n = 40;
        Design d{drawn(n, 5, 21), drawn(n, 5, 22), drawn(n, 1, 23).col(0)};
        d.X.col(0).normalize();
        ct::VectorXcd direction = d.X.col(1) - d.X.col(0) * d.X.col(0).dot(d.X.col(1));
        direction.normalize();
        d.X.col(1) = d.X.col(0) + c.delta * direction;
        d.y = 2.0 * d.X.col(0) + 0.2 * d.X.col(3) + 0.05 * d.y + direction;

        CTSolverOptions options = plain_options();
        options.tol = c.tol;
        const FullPath<TypeParam> path(d, options);
        const std::vector<std::size_t>& dropped = path.solver->get_dropped_indices();
        const bool refused = std::ranges::any_of(dropped, [](std::size_t j) { return j <= 1; });
        EXPECT_EQ(refused, c.refused);
        EXPECT_EQ(path.active_among({0, 1}), c.refused ? 1 : 2);
    }
}

/** @brief A path has no step limit. 300 copies of the first variable with other phases stand in front of 12
 *  free variables and 20 dummies, n = 30. A path solver refuses every copy in a step of its own, more steps than
 *  8 times its 30 rows, and goes on to its stop at 3 dummies. CT-OMP refuses only the copies that tie with the
 *  first variable when it joins, since its residual is orthogonal to them afterwards. */
TYPED_TEST(CTSolverDependentColumn, ManyRefusedColumnsDoNotEndThePath) {
    constexpr Eigen::Index n = 30, copies = 300, free = 12;
    for (std::uint64_t seed = 1; seed <= 3; ++seed) {
        SCOPED_TRACE(::testing::Message() << "seed " << seed);
        Design d{ct::MatrixXcd(n, 1 + copies + free), drawn(n, 20, seed + 1000), drawn(n, 1, seed + 2000).col(0)};
        const ct::MatrixXcd columns = drawn(n, 1 + free, seed);
        d.X.col(0) = columns.col(0);
        for (Eigen::Index c = 1; c <= copies; ++c) {
            d.X.col(c) = std::polar(1.0, 0.02 * static_cast<double>(c)) * columns.col(0);
        }
        d.X.rightCols(free) = columns.rightCols(free);
        d.y += 3.0 * d.X.col(0) + d.X.col(1 + copies);

        const lg::ScopedWarningsOff quiet(true);
        ct::MatrixXcd X = d.X, D = d.D;
        ct::VectorXcd y = d.y;
        MatMap X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols());
        VecMap y_map(y.data(), y.size());
        std::unique_ptr<TypeParam> solver;
        if constexpr (is_informed<TypeParam>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < X.cols(); ++j) { groups(j) = static_cast<int>(j / 5); }
            solver = std::make_unique<TypeParam>(X_map, D_map, y_map, groups, plain_options());
        } else {
            solver = std::make_unique<TypeParam>(X_map, D_map, y_map, plain_options());
        }
        solver->execute_step(/*T_stop=*/3, /*early_stop=*/true);

        EXPECT_EQ(solver->get_num_active_dummies(), 3u) << "the path reaches its stop";
        int active_of_the_copies = 0;
        const ct::VectorXcd beta = solver->get_beta();
        for (Eigen::Index c = 0; c <= copies; ++c) { active_of_the_copies += std::abs(beta(c)) > 0.0; }
        EXPECT_EQ(active_of_the_copies, 1);
        if constexpr (!std::is_same_v<TypeParam, omp::CTSolverOMP>) {
            EXPECT_EQ(solver->get_dropped_indices().size(), static_cast<std::size_t>(copies));
        }
    }
}

}  // namespace ctrex::test::ctsolvers::ad::dependent_columns
