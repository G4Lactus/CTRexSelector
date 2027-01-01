// The path of CT-LARS against a second path that the test computes from the definition alone: a least-squares solve
// per step and the entry of a column by bisection, without the Cholesky factor, the phases and the closed-form step
// length of the solver. Every property is measured on more rows than columns and on more columns than rows.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"

namespace ctrex::test::ctsolvers::ad::lars_definition {

namespace {

namespace ct = ctrex::utils::types;
namespace fx = ctrex::test::support;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace rnd = ctrex::utils::random;
using ctrex::ctsolvers::ad::CTSolverScalingMode;

constexpr Eigen::Index num_predictors = 15;  // and as many dummies
constexpr Eigen::Index more_rows = 50;       // n > p
constexpr Eigen::Index fewer_rows = 12;      // p > n

/** @brief A design matrix, a dummy matrix and a response. */
struct Design {
    std::string name;
    ct::MatrixXcd X, D;
    ct::VectorXcd y;

    /** @brief Returns the columns of X and D side by side. */
    ct::MatrixXcd columns() const {
        ct::MatrixXcd Z(X.rows(), X.cols() + D.cols());
        Z << X, D;
        return Z;
    }
};

/** @brief Complex Gaussian columns from the engine, each with a norm and a mean of its own. */
ct::MatrixXcd drawn_columns(Eigen::Index rows, Eigen::Index cols, std::mt19937_64& gen) {
    rnd::Normal normal;
    ct::MatrixXcd M(rows, cols);
    for (Eigen::Index j = 0; j < cols; ++j) {
        const double deviation = 1.0 + 0.25 * static_cast<double>(j % 4);
        for (Eigen::Index i = 0; i < rows; ++i) { M(i, j) = fx::draw_complex(normal, gen, deviation); }
        M.col(j).array() += ct::Scalar(0.3, -0.1 * static_cast<double>(j % 5));
    }
    return M;
}

/** @brief A drawn data set with three active variables, noise and an intercept. */
Design drawn_design(Eigen::Index rows, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    Design d{"seed " + std::to_string(seed) + ", " + std::to_string(rows) + " rows", {}, {}, {}};
    d.X = drawn_columns(rows, num_predictors, gen);
    d.D = drawn_columns(rows, num_predictors, gen);
    d.y = ct::Scalar(2.0, 1.0) * d.X.col(0) - d.X.col(4) + ct::Scalar(0.0, 1.0) * d.X.col(9) +
          drawn_columns(rows, 1, gen).col(0);
    return d;
}

/** @brief The data sets of the tests: three with more rows than variables and three with fewer. */
std::vector<Design> designs() {
    std::vector<Design> all;
    for (const Eigen::Index rows : {more_rows, fewer_rows}) {
        for (std::uint64_t seed = 1; seed <= 3; ++seed) { all.push_back(drawn_design(rows, seed)); }
    }
    return all;
}

/** @brief A LARS path: the columns in their order of entry, and per step the knot, the coefficients and the RSS. */
struct LarsPath {
    std::vector<std::size_t> order;
    std::vector<double> knots;
    ct::MatrixXcd beta;       ///< one column per step behind the zero column
    std::vector<double> rss;  ///< with the RSS of the zero coefficients in front
};

/** @brief The path of complex LARS from its definition. In a step the coefficients move on the line to least squares
 *  on the active columns, at the fraction t, so each active correlation is 1 - t times its value at the start. A
 *  column joins at the first t where its correlation has the modulus of the active ones.
 *  @param max_active The largest number of active columns: the rank of the data.
 *  @param T_stop The path ends with the step of this many dummies, 0 for the full path. */
LarsPath path_from_the_definition(const ct::MatrixXcd& Z, const ct::VectorXcd& y, std::size_t max_active,
                                  std::size_t T_stop) {
    LarsPath path;
    std::vector<Eigen::Index> active;
    std::vector<ct::VectorXcd> steps{ct::VectorXcd::Zero(Z.cols())};
    path.rss.push_back(y.squaredNorm());
    std::size_t dummies = 0;
    Eigen::Index joins = 0;
    (Z.adjoint() * y).cwiseAbs().maxCoeff(&joins);

    while (joins >= 0) {
        active.push_back(joins);
        path.order.push_back(static_cast<std::size_t>(joins));
        dummies += joins >= num_predictors ? 1 : 0;

        const ct::VectorXcd residual = y - Z * steps.back();
        const ct::VectorXcd at_start = Z.adjoint() * residual;
        const double level = std::abs(at_start(joins));
        path.knots.push_back(level);
        const ct::MatrixXcd A = Z(Eigen::placeholders::all, active);
        const ct::VectorXcd to_least_squares = A.colPivHouseholderQr().solve(residual);
        const ct::VectorXcd at_the_end = Z.adjoint() * (residual - A * to_least_squares);

        // The level minus the modulus of a column is concave in t and positive at 0, so it has one zero up to 1
        double t = 1.0;
        joins = -1;
        for (Eigen::Index j = 0; j < Z.cols() && active.size() < max_active; ++j) {
            if (std::find(active.begin(), active.end(), j) != active.end()) { continue; }
            const auto below_the_level = [&](double s) {
                return std::abs((1.0 - s) * at_start(j) + s * at_the_end(j)) < (1.0 - s) * level;
            };
            if (below_the_level(t)) { continue; }  // it joins after the best column so far
            double low = 0.0;
            for (int halving = 0; halving < 60; ++halving) {
                const double middle = 0.5 * (low + t);
                (below_the_level(middle) ? low : t) = middle;
            }
            joins = j;
        }

        ct::VectorXcd beta = steps.back();
        for (std::size_t k = 0; k < active.size(); ++k) {
            beta(active[k]) += t * to_least_squares(static_cast<Eigen::Index>(k));
        }
        steps.push_back(beta);
        path.rss.push_back((y - Z * beta).squaredNorm());
        if (T_stop > 0 && dummies == T_stop) { break; }
    }

    path.beta.resize(Z.cols(), static_cast<Eigen::Index>(steps.size()));
    for (std::size_t k = 0; k < steps.size(); ++k) { path.beta.col(static_cast<Eigen::Index>(k)) = steps[k]; }
    return path;
}

/** @brief How far a solver is from a path, over all steps: norms, so that a NaN of the solver stays visible. The
 *  coefficients are relative to those of the path, the knots to the first one and the RSS to |y|^2. */
struct Distance {
    bool same_order = false;
    double coefficients = 0.0, knots = 0.0, rss = 0.0, r2 = 0.0;
};

/** @brief Measures every step of the solver against the path. The other distances stay 0 when the order differs. */
Distance distance_between(const lars::CTSolverLARS& solver, const LarsPath& path) {
    Distance distance;
    distance.same_order = solver.get_actives() == path.order && solver.get_num_steps() == path.order.size();
    if (!distance.same_order) { return distance; }
    const auto values = [](const std::vector<double>& v) {
        return Eigen::Map<const Eigen::ArrayXd>(v.data(), static_cast<Eigen::Index>(v.size()));
    };
    distance.coefficients = (solver.get_beta_path().dense() - path.beta).norm() / path.beta.norm();
    distance.knots = (values(solver.get_lambda()) - values(path.knots)).matrix().norm() / path.knots[0];
    distance.rss = (values(solver.get_rss()) - values(path.rss)).matrix().norm() / path.rss[0];
    distance.r2 = (values(solver.get_r2()) - (1.0 - values(path.rss) / path.rss[0])).matrix().norm();
    return distance;
}

/** @brief Runs CT-LARS on the columns as they are and measures it against the definition. */
Distance distance_on_columns_as_given(const Design& d, std::size_t T_stop) {
    ct::MatrixXcd X = d.X, D = d.D;
    ct::VectorXcd y = d.y;
    Eigen::Map<Eigen::MatrixXcd> X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXcd> y_map(y.data(), y.size());
    lars::CTSolverLARS solver(X_map, D_map, y_map, {.normalize = false, .intercept = false});
    solver.execute_step(T_stop, /*early_stop=*/T_stop > 0);

    const ct::MatrixXcd Z = d.columns();
    return distance_between(
        solver, path_from_the_definition(Z, d.y, static_cast<std::size_t>(std::min(Z.rows(), Z.cols())), T_stop));
}

/** @brief Runs CT-LARS with its own centering and scaling and measures it against the definition on columns that are
 *  standardized here. A coefficient of a raw column is the one of its standardized column over the scale. */
Distance distance_on_raw_columns(const Design& d, CTSolverScalingMode mode, std::size_t T_stop) {
    ct::MatrixXcd X = d.X, D = d.D;
    ct::VectorXcd y = d.y;
    Eigen::Map<Eigen::MatrixXcd> X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXcd> y_map(y.data(), y.size());
    lars::CTSolverLARS solver(X_map, D_map, y_map, {.scaling_mode = mode});
    solver.execute_step(T_stop, /*early_stop=*/T_stop > 0);

    ct::MatrixXcd Z = d.columns();
    const auto n = static_cast<double>(Z.rows());
    Eigen::VectorXd scales(Z.cols());
    for (Eigen::Index j = 0; j < Z.cols(); ++j) {
        Z.col(j).array() -= Z.col(j).sum() / n;
        // Norm 1 under L2, standard deviation 1 under ZSCORE
        scales(j) = Z.col(j).norm() / (mode == CTSolverScalingMode::ZSCORE ? std::sqrt(n - 1.0) : 1.0);
        Z.col(j) /= scales(j);
    }
    const ct::VectorXcd centered = d.y.array() - d.y.sum() / n;
    LarsPath path =
        path_from_the_definition(Z, centered, static_cast<std::size_t>(std::min(Z.rows() - 1, Z.cols())), T_stop);
    for (Eigen::Index j = 0; j < Z.cols(); ++j) { path.beta.row(j) /= scales(j); }
    return distance_between(solver, path);
}

/** @brief Expects a solver on the path: the same order, and all values within 1e-10. */
void expect_on_the_path(const Distance& distance) {
    ASSERT_TRUE(distance.same_order) << "the columns join in another order or another number of steps";
    EXPECT_LT(distance.coefficients, 1e-10);
    EXPECT_LT(distance.knots, 1e-10);
    EXPECT_LT(distance.rss, 1e-10);
    EXPECT_LT(distance.r2, 1e-10);
}

}  // namespace

/** @brief The order of entry, the knots, the coefficients, the RSS and R2 of every step are those of the definition, up
 *  to the third dummy and on the full path. */
TEST(CTSolverLARSByDefinition, EveryStepIsTheOneOfTheDefinition) {
    for (const Design& d : designs()) {
        for (const std::size_t T_stop : {std::size_t{3}, std::size_t{0}}) {
            SCOPED_TRACE(d.name + ", T_stop " + std::to_string(T_stop));
            expect_on_the_path(distance_on_columns_as_given(d, T_stop));
        }
    }
}

/** @brief With its own centering and scaling the solver returns the coefficients of the raw columns, in both scaling
 *  modes and at every step. */
TEST(CTSolverLARSByDefinition, TheCoefficientsBelongToTheRawColumnsInBothScalingModes) {
    for (const Design& d : designs()) {
        for (const CTSolverScalingMode mode : {CTSolverScalingMode::L2, CTSolverScalingMode::ZSCORE}) {
            for (const std::size_t T_stop : {std::size_t{3}, std::size_t{0}}) {
                SCOPED_TRACE(d.name + (mode == CTSolverScalingMode::L2 ? ", L2" : ", ZSCORE") + ", T_stop " +
                             std::to_string(T_stop));
                expect_on_the_path(distance_on_raw_columns(d, mode, T_stop));
            }
        }
    }
}

}  // namespace ctrex::test::ctsolvers::ad::lars_definition
