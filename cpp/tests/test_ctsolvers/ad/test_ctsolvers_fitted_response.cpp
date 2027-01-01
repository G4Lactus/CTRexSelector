// A path whose active columns fit the response before the count calls the active system full: a response without
// noise, data that were centered in front without a word in the options, and rows of zeros. Nothing is left to fit
// there, so the path ends with that step, in every unit of the columns and of the response. T_stop stays the only
// stop of a path: in the data sets of this file with a noise of 1e-9 or 1e-10 of the signal it keeps its steps.
// The columns of a group are correlated up to 1 - 1e-9, and part of the data are real-valued.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/QR>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ctrex::test::ctsolvers::ad::fitted_response {

namespace {

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fpc = ctrex::utils::fp_classify;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
using ctrex::ctsolvers::ad::CTSolverOptions;

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

// ------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------

/** @brief The sizes of a data set: n rows, p variables in groups of @p group neighbours, and L dummies. */
struct Size {
    const char* name;
    Eigen::Index n, p, L, group;
};

/** @brief Both domains: more variables than rows, and more rows than variables. */
constexpr std::array<Size, 2> sizes{{{"p > n", 30, 60, 60, 5}, {"n >= p", 45, 40, 80, 4}}};

/** @brief What a data set is made of. */
struct Recipe {
    const char* name;
    Eigen::Index active;      ///< the number of active variables
    double noise;             ///< the norm of the noise over the norm of the signal
    bool centered;            ///< X, D and y are centered in front, which the options do not say
    Eigen::Index zero_rows;   ///< the last rows, which are zero in X, D and y
    bool falling;             ///< coefficients of modulus 1, 1e-3, 1e-6, ... instead of 0.5 to 1.5
    bool grouped;             ///< the variables of a group share one column, each with noise of its own
    double own = 0.1;         ///< that noise over the shared column: the correlation in a group is 1 / (1 + own^2)
    bool real = false;        ///< real-valued data, stored as complex numbers without an imaginary part
};

/** @brief A data set: the index of its size, its recipe and its seed. */
struct DataSet {
    std::size_t size;
    Recipe recipe;
    std::uint64_t seed;
};

/** @brief A design matrix, a dummy matrix, a response, and the active variables with their coefficients. */
struct Data {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    std::vector<std::size_t> support;
    std::vector<ct::Scalar> coefficients;
};

/** @brief Seeded complex Gaussian columns. */
ct::MatrixXcd drawn(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    return M;
}

/** @brief Columns of norm 1 and a response of active variables that are spread over the design, with drawn phases,
 *  and of noise. The variables are independent, or those of a group share one column with a phase of their own.
 *  Centering and rows of zeros come before the columns get their norm. */
Data data_of(const Size& size, const Recipe& recipe, std::uint64_t seed) {
    const Eigen::Index n = size.n;
    const auto columns = [&](Eigen::Index p, std::uint64_t own_seed) -> ct::MatrixXcd {
        const ct::MatrixXcd M = drawn(n, p, own_seed);
        if (recipe.real) { return M.real().cast<ct::Scalar>(); }
        return M;
    };
    const auto of_modulus = [&](double modulus, const ct::Scalar& draw) {
        if (recipe.real) { return ct::Scalar(draw.real() < 0.0 ? -modulus : modulus, 0.0); }
        return std::polar(modulus, std::arg(draw));
    };
    Data d{columns(size.p, seed), columns(size.L, seed + 100000), ct::VectorXcd::Zero(n), {}, {}};
    ct::VectorXcd noise = columns(1, seed + 200000).col(0);
    const ct::MatrixXcd draws = drawn(recipe.active, 2, seed + 300000);
    if (recipe.grouped) {
        const ct::MatrixXcd shared = columns(size.p / size.group, seed + 400000);
        const ct::MatrixXcd phases = drawn(size.p, 1, seed + 500000);
        for (Eigen::Index j = 0; j < size.p; ++j) {
            d.X.col(j) = of_modulus(1.0, phases(j, 0)) * shared.col(j / size.group) + recipe.own * d.X.col(j);
        }
    }
    if (recipe.centered) {
        d.X.rowwise() -= d.X.colwise().mean().eval();
        d.D.rowwise() -= d.D.colwise().mean().eval();
        noise.array() -= noise.mean();
    }
    d.X.bottomRows(recipe.zero_rows).setZero();
    d.D.bottomRows(recipe.zero_rows).setZero();
    noise.tail(recipe.zero_rows).setZero();
    d.X.colwise().normalize();
    d.D.colwise().normalize();

    for (Eigen::Index k = 0; k < recipe.active; ++k) {
        const Eigen::Index j = k * (size.p / recipe.active);
        const double modulus = recipe.falling ? std::pow(10.0, -3.0 * static_cast<double>(k))
                                              : 0.5 + std::abs(std::tanh(draws(k, 0).real()));
        d.support.push_back(static_cast<std::size_t>(j));
        d.coefficients.push_back(of_modulus(modulus, draws(k, 1)));
        d.y += d.coefficients.back() * d.X.col(j);
    }
    if (recipe.noise > 0.0) {
        const double factor = recipe.noise * d.y.norm() / noise.norm();
        d.y += factor * noise;
    }
    if (recipe.centered) { d.y.array() -= d.y.mean(); }
    return d;
}

/** @brief A response without noise of @p active variables with coefficients of modulus 0.5 to 1.5. */
constexpr Recipe without_noise(const char* name, Eigen::Index active, bool grouped) {
    return {name, active, 0.0, false, 0, false, grouped};
}

/** @brief Three active variables and a noise of half the signal on data that were centered in front. */
constexpr Recipe centered_in_front(const char* name, bool grouped) { return {name, 3, 0.5, true, 0, false, grouped}; }

/** @brief Three active variables and a noise of half the signal on data whose last three rows are zero. */
constexpr Recipe with_zero_rows(const char* name, bool grouped) { return {name, 3, 0.5, false, 3, false, grouped}; }

/** @brief Regular data: three active variables and a noise of @p noise times the signal. */
constexpr Recipe with_noise(const char* name, double noise, bool grouped) {
    return {name, 3, noise, false, 0, false, grouped};
}

/** @brief The index of a size in sizes. */
constexpr std::size_t wide = 0, tall = 1;

/** @brief Data sets in which the active columns fit the response before the count says so. In each of them a path
 *  of every one of the five solvers that does not end with the fit takes steps on rounding, in an order that
 *  depends on the units, while the order up to the fit is the same in all units. At n = 30 no response of 20 of
 *  the 60 variables is held before the count ends the path, so that case has data sets with n >= p alone. */
constexpr std::array<DataSet, 18> open_data_sets{{
    {wide, without_noise("no noise, 3 active, grouped", 3, true), 5},
    {wide, without_noise("no noise, 3 active, grouped", 3, true), 10},
    {wide, without_noise("no noise, 10 active, independent", 10, false), 71},
    {wide, without_noise("no noise, 10 active, grouped", 10, true), 14},
    {wide, centered_in_front("centered in front, independent", false), 64},
    {wide, centered_in_front("centered in front, grouped", true), 1},
    {wide, with_zero_rows("three rows of zeros, independent", false), 12},
    {wide, with_zero_rows("three rows of zeros, grouped", true), 1},
    {tall, without_noise("no noise, 3 active, grouped", 3, true), 1},
    {tall, without_noise("no noise, 3 active, grouped", 3, true), 2},
    {tall, without_noise("no noise, 10 active, independent", 10, false), 54},
    {tall, without_noise("no noise, 10 active, grouped", 10, true), 1},
    {tall, without_noise("no noise, 20 active, independent", 20, false), 48},
    {tall, without_noise("no noise, 20 active, grouped", 20, true), 45},
    {tall, centered_in_front("centered in front, independent", false), 1},
    {tall, centered_in_front("centered in front, grouped", true), 1},
    {tall, with_zero_rows("three rows of zeros, independent", false), 92},
    {tall, with_zero_rows("three rows of zeros, grouped", true), 1},
}};

/** @brief A recipe on groups whose columns carry the noise @p own of their own, complex or real-valued. */
constexpr Recipe with_own_noise(Recipe recipe, double own, bool real) {
    recipe.own = own;
    recipe.real = real;
    return recipe;
}

/** @brief Correlations of 1 - 1e-8 and of 1 - 1e-9 inside a group. The Cholesky factor removes a residual from the
 *  span of such columns only in part, and the running residual holds the rounding of large weights. In each of these
 *  data sets a path of every solver takes 1 to 89 steps on rounding when it projects its running residual once. */
constexpr double own_noise_1e8 = 1e-4, own_noise_1e9 = 3.1622776601683795e-5;
constexpr Recipe extreme_without_noise = without_noise("no noise, 10 active, at an extreme correlation", 10, true);
constexpr Recipe extreme_centered = centered_in_front("centered in front, at an extreme correlation", true);
constexpr Recipe extreme_with_zero_rows = with_zero_rows("three rows of zeros, at an extreme correlation", true);
constexpr std::array<DataSet, 21> data_sets_at_extreme_correlation{{
    {tall, with_own_noise(extreme_without_noise, own_noise_1e8, false), 30},
    {tall, with_own_noise(extreme_without_noise, own_noise_1e8, true), 2},
    {wide, with_own_noise(extreme_centered, own_noise_1e8, false), 12},
    {wide, with_own_noise(extreme_centered, own_noise_1e8, true), 27},
    {tall, with_own_noise(extreme_centered, own_noise_1e8, false), 11},
    {tall, with_own_noise(extreme_centered, own_noise_1e8, true), 20},
    {wide, with_own_noise(extreme_with_zero_rows, own_noise_1e8, false), 2},
    {wide, with_own_noise(extreme_with_zero_rows, own_noise_1e8, true), 7},
    {tall, with_own_noise(extreme_with_zero_rows, own_noise_1e8, false), 9},
    {tall, with_own_noise(extreme_with_zero_rows, own_noise_1e8, true), 45},
    {wide, with_own_noise(extreme_without_noise, own_noise_1e9, false), 14},
    {tall, with_own_noise(extreme_without_noise, own_noise_1e9, false), 13},
    {tall, with_own_noise(extreme_without_noise, own_noise_1e9, true), 1},
    {wide, with_own_noise(extreme_centered, own_noise_1e9, false), 1},
    {wide, with_own_noise(extreme_centered, own_noise_1e9, true), 4},
    {tall, with_own_noise(extreme_centered, own_noise_1e9, false), 2},
    {tall, with_own_noise(extreme_centered, own_noise_1e9, true), 2},
    {wide, with_own_noise(extreme_with_zero_rows, own_noise_1e9, false), 3},
    {wide, with_own_noise(extreme_with_zero_rows, own_noise_1e9, true), 3},
    {tall, with_own_noise(extreme_with_zero_rows, own_noise_1e9, false), 3},
    {tall, with_own_noise(extreme_with_zero_rows, own_noise_1e9, true), 3},
}};

/** @brief Coefficients of modulus 1, 1e-3 and 1e-6 without noise, on grouped columns. In these data sets a path of
 *  every solver that does not end with the fit takes a step on rounding. */
constexpr Recipe falling_coefficients{"coefficients 1, 1e-3, 1e-6, grouped", 3, 0.0, false, 0, true, true};
constexpr std::array<DataSet, 4> data_sets_with_falling_coefficients{{
    {wide, falling_coefficients, 3}, {wide, falling_coefficients, 10},
    {tall, falling_coefficients, 37}, {tall, falling_coefficients, 123},
}};

/** @brief Regular data with a noise that is small and still no rounding. At the noise 1e-10 these data sets leave a
 *  room of 10 to 15 at the bound of the rule, so at that noise a bound that is 16 times as large loses a step. */
constexpr std::array<DataSet, 8> data_sets_with_little_noise{{
    {wide, with_noise("noise 1e-9, independent", 1e-9, false), 18},
    {wide, with_noise("noise 1e-9, grouped", 1e-9, true), 20},
    {wide, with_noise("noise 1e-10, independent", 1e-10, false), 18},
    {wide, with_noise("noise 1e-10, grouped", 1e-10, true), 20},
    {tall, with_noise("noise 1e-9, independent", 1e-9, false), 28},
    {tall, with_noise("noise 1e-9, grouped", 1e-9, true), 27},
    {tall, with_noise("noise 1e-10, independent", 1e-10, false), 28},
    {tall, with_noise("noise 1e-10, grouped", 1e-10, true), 27},
}};

/** @brief Calls @p call with every data set of a list: its size, its recipe, the data and the text of a trace. */
template <std::size_t count, typename Call>
void for_each_data_set(const std::array<DataSet, count>& list, Call&& call) {
    for (const DataSet& one : list) {
        const Size& size = sizes[one.size];
        call(size, one.recipe, data_of(size, one.recipe, one.seed),
             std::string(size.name) + ", " + one.recipe.name + ", seed " + std::to_string(one.seed));
    }
}

// ------------------------------------------------------------------------------------------------
// Solvers
// ------------------------------------------------------------------------------------------------

/** @brief The solvers that take groups. */
template <typename T>
constexpr bool is_informed = std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief The ridge of an informed elastic net on columns of norm 1. */
constexpr double ridge = 3.0;

/** @brief lambda2 of a solver on a recipe, for columns of norm 1. A plain elastic net with a ridge has one more row
 *  per column, so its active columns never fit a response: it runs at 0. An informed one has one more row per
 *  group and runs with its ridge, and at 0 where the fit is the one of a response without noise. */
template <typename T>
double lambda2_of(const Recipe& recipe) {
    return is_informed<T> && recipe.noise > 0.0 ? ridge : 0.0;
}

/** @brief The units of a data set: a factor on every column of X and D, and a factor on the response. */
struct Units {
    double columns = 1.0, response = 1.0;
};

/** @brief Two further systems of units. No factor is a power of two, so every product is rounded anew. */
const std::array<Units, 2> other_units{{{1.0 / 3.0, 7.0}, {std::sqrt(5.0), 1.0 / 11.0}}};

/** @brief A solver of type T on its own copy of a data set in some units, after its whole path. It reads the columns
 *  as given: no scaling, no centering, and no word about a centering in front. lambda2 is the one for columns of
 *  norm 1. An informed solver gets the groups of the size. */
template <typename T>
struct Path {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    MatMap X_map, D_map;
    VecMap y_map;
    std::unique_ptr<T> solver;

    Path(const Data& d, const Size& size, double lambda2, const Units& units = {})
        : X(units.columns * d.X), D(units.columns * d.D), y(units.response * d.y),
          X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()), y_map(y.data(), y.size()) {
        const lg::ScopedWarningsOff quiet(true);
        const CTSolverOptions options{.normalize = false, .intercept = false,
                                      .lambda2 = lambda2 * units.columns * units.columns};
        if constexpr (is_informed<T>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < X.cols(); ++j) { groups(j) = static_cast<int>(j / size.group); }
            solver = std::make_unique<T>(X_map, D_map, y_map, groups, options);
        } else {
            solver = std::make_unique<T>(X_map, D_map, y_map, options);
        }
        solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
    }
};

/** @brief The step with which the active columns span the response of the system, 0 if they never do, the number of
 *  active columns there, and whether the count calls the system full only later. */
struct Fit {
    std::size_t step = 0, active = 0;
    bool before_the_count = false;
};

/** @brief Returns the fit of a path from its order of entry. The active columns span the response when they hold
 *  every active variable of a response without noise (lambda2 = 0), and when they are as many as the rank of
 *  their rows: the data rows that are neither zero nor lost by the centering, plus one row per group that holds
 *  an active column where an informed solver has a ridge. A dummy lies in the group of its variable. The count
 *  of a solver takes every data row. */
template <typename T>
Fit fit_of(const std::vector<std::vector<int>>& actions, const Data& d, const Size& size, const Recipe& recipe,
           double lambda2) {
    const auto p = static_cast<std::size_t>(size.p);
    const auto counted_rows = static_cast<std::size_t>(size.n);
    const std::size_t rows = counted_rows - (recipe.centered ? 1 : 0) - static_cast<std::size_t>(recipe.zero_rows);
    const bool group_rows = is_informed<T> && lambda2 > 0.0;
    const bool holds_the_response = recipe.noise == 0.0 && lambda2 == 0.0;

    std::size_t active = 0, held = 0;
    std::set<std::size_t> groups_held;
    for (std::size_t step = 0; step < actions.size(); ++step) {
        for (const int action : actions[step]) {
            if (action < 0) { continue; }  // a refused column
            const std::size_t column = static_cast<std::size_t>(action) - 1;
            ++active;
            held += static_cast<std::size_t>(std::ranges::count(d.support, column));
            if (group_rows) { groups_held.insert((column % p) / static_cast<std::size_t>(size.group)); }
        }
        if ((holds_the_response && held == d.support.size()) || active >= rows + groups_held.size()) {
            return {step + 1, active, active < counted_rows + groups_held.size()};
        }
    }
    return {};
}

/** @brief What the getters of a solver return. */
struct Getters {
    std::vector<std::vector<int>> actions;
    std::vector<std::size_t> actives, inactives, dropped, dof;
    std::size_t active_dummies, steps;
    std::vector<double> rss, r2, cp, knots;
    ct::VectorXcd beta, residuals;
    ct::MatrixXcd beta_path;
    ct::Scalar intercept;

    template <typename T>
    explicit Getters(const T& solver)
        : actions(solver.get_actions()), actives(solver.get_actives()), inactives(solver.get_inactives()),
          dropped(solver.get_dropped_indices()), dof(solver.get_dof()),
          active_dummies(solver.get_num_active_dummies()), steps(solver.get_num_steps()), rss(solver.get_rss()),
          r2(solver.get_r2()), cp(solver.get_cp()), knots(solver.get_lambda()), beta(solver.get_beta()),
          residuals(solver.get_residuals()), beta_path(solver.get_beta_path().dense()),
          intercept(solver.get_intercept()) {}
};

/** @brief Returns whether two lists hold the same numbers, where two NaN are the same: Cp has none on a step
 *  without a degree of freedom left. */
bool same_numbers(const std::vector<double>& a, const std::vector<double>& b) {
    return std::ranges::equal(a, b, [](double x, double y) { return x == y || (fpc::isnan(x) && fpc::isnan(y)); });
}

/** @brief Expects that every getter returns in @p now what it returned in @p before, bit for bit. */
void expect_no_change(const Getters& now, const Getters& before, const std::string& what) {
    SCOPED_TRACE(what);
    EXPECT_EQ(now.actions, before.actions);
    EXPECT_EQ(now.steps, before.steps);
    EXPECT_EQ(now.actives, before.actives);
    EXPECT_EQ(now.inactives, before.inactives);
    EXPECT_EQ(now.dropped, before.dropped);
    EXPECT_EQ(now.active_dummies, before.active_dummies);
    EXPECT_EQ(now.dof, before.dof);
    EXPECT_EQ(now.rss, before.rss);
    EXPECT_EQ(now.r2, before.r2);
    EXPECT_TRUE(same_numbers(now.cp, before.cp)) << "Cp";
    EXPECT_EQ(now.knots, before.knots);
    EXPECT_EQ(now.intercept, before.intercept);
    EXPECT_TRUE(now.beta == before.beta) << "the coefficients";
    EXPECT_TRUE(now.residuals == before.residuals) << "the residuals";
    EXPECT_TRUE(now.beta_path == before.beta_path) << "the coefficients of the steps";
}

/** @brief A file name in the temporary folder of the tests, removed at the end. */
class TemporaryFile {
public:
    TemporaryFile() {
        std::random_device device;
        path_ = ::testing::TempDir() + "ctrex_fitted_response_" + std::to_string(device()) + "_" +
                std::to_string(device()) + ".bin";
    }
    ~TemporaryFile() { std::remove(path_.c_str()); }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    /** @brief Returns the path of the file. */
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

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

/** @brief The largest RSS over its start that a fitted path may end with, and the largest norm of its residuals
 *  over the norm of the response. An exact fit leaves an RSS below 1e-29, and one step in front of the fit the
 *  RSS is above 1e-7 in every data set that was measured. */
constexpr double fitted_rss = 1e-16;
constexpr double fitted_residual = 1e-8;

}  // namespace

/** @brief A solver of type T with the tolerance @p tol on its own copy of a data set, after its whole path. */
template <typename T>
struct PathWithTolerance {
    Data d;
    MatMap X, D;
    VecMap y;
    std::unique_ptr<T> solver;

    PathWithTolerance(const Data& data, const Size& size, double lambda2, double tol)
        : d(data), X(d.X.data(), d.X.rows(), d.X.cols()), D(d.D.data(), d.D.rows(), d.D.cols()),
          y(d.y.data(), d.y.size()) {
        const lg::ScopedWarningsOff quiet(true);
        const CTSolverOptions options{.normalize = false, .intercept = false, .tol = tol, .lambda2 = lambda2};
        if constexpr (is_informed<T>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < X.cols(); ++j) { groups(j) = static_cast<int>(j / size.group); }
            solver = std::make_unique<T>(X, D, y, groups, options);
        } else {
            solver = std::make_unique<T>(X, D, y, options);
        }
        solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
    }
};

/** @brief Returns the largest modulus of x_j^H r - lambda2 / p_m s_m over the active columns j, over the first level,
 *  with the residuals r and the sum s_m of the coefficients of the group m of j. A full step leaves none. */
template <typename T>
double left_on_the_actives(const T& solver, const Data& d, const Size& size, double lambda2) {
    const ct::VectorXcd beta = solver.get_beta(), residuals = solver.get_residuals();
    const auto group_of = [&](Eigen::Index j) { return (j % size.p) / size.group; };
    ct::VectorXcd sums = ct::VectorXcd::Zero(size.p / size.group);
    for (Eigen::Index j = 0; j < beta.size(); ++j) { sums(group_of(j)) += beta(j); }
    double left = 0.0;
    for (const std::size_t active : solver.get_actives()) {
        const auto j = static_cast<Eigen::Index>(active);
        const ct::Scalar correlation = (j < size.p ? d.X.col(j) : d.D.col(j - size.p)).dot(residuals);
        left = std::max(left, std::abs(correlation - lambda2 / static_cast<double>(size.group) * sums(group_of(j))));
    }
    return left / (d.X.adjoint() * d.y).cwiseAbs().maxCoeff();
}

/** @brief The largest value that left_on_the_actives() may have behind a full step. On 2,000 further data sets per
 *  solver a full step leaves at most 1.3e-15, and a step that stops short of it at least 3.5e-9. */
constexpr double left_by_a_full_step = 1e-12;

/** @brief Returns the largest correlation modulus over the first one that the least-squares fit on the first @p count
 *  of the columns @p actives leaves in the other columns. The fit is one by an orthogonal decomposition. */
double level_behind_a_fit(const Data& d, const std::vector<std::size_t>& actives, std::size_t count) {
    ct::MatrixXcd all(d.X.rows(), d.X.cols() + d.D.cols());
    all << d.X, d.D;
    ct::MatrixXcd fitted(d.X.rows(), static_cast<Eigen::Index>(count));
    for (std::size_t k = 0; k < count; ++k) {
        fitted.col(static_cast<Eigen::Index>(k)) = all.col(static_cast<Eigen::Index>(actives[k]));
    }
    const ct::VectorXcd coefficients = fitted.colPivHouseholderQr().solve(d.y);
    const ct::VectorXcd rest = d.y - fitted * coefficients;
    Eigen::VectorXd left = (all.adjoint() * rest).cwiseAbs();
    for (std::size_t k = 0; k < count; ++k) { left(static_cast<Eigen::Index>(actives[k])) = 0.0; }
    return left.maxCoeff() / (all.adjoint() * d.y).cwiseAbs().maxCoeff();
}

/** @brief The tests of the five solvers that take a full step: CT-LARS, both elastic nets and both wrappers. */
template <typename T>
class CTSolverFittedResponse : public ::testing::Test {};

using SolversWithAFullStep = ::testing::Types<lars::CTSolverLARS, lars::CTSolverENET, lars::CTSolverENETAug,
                                              lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverFittedResponse, SolversWithAFullStep, NameOfASolver);

/** @brief A path ends with the step after which its active columns fit the response, also where the count does not
 *  call the system full: no step follows and no column is refused. One column joined per step. There the getters
 *  are true: the RSS and the residuals are rounding, and the coefficients give the response back. In both domains,
 *  on a response without noise with 3, 10 and 20 active variables, on data that were centered in front and on
 *  data with three rows of zeros. */
TYPED_TEST(CTSolverFittedResponse, APathEndsWithTheStepThatFitsTheResponse) {
    for_each_data_set(open_data_sets, [](const Size& size, const Recipe& recipe, const Data& d,
                                         const std::string& name) {
        SCOPED_TRACE(name);
        const double lambda2 = lambda2_of<TypeParam>(recipe);
        const Path<TypeParam> path(d, size, lambda2);
        const std::vector<std::vector<int>>& actions = path.solver->get_actions();
        const Fit fit = fit_of<TypeParam>(actions, d, size, recipe, lambda2);
        ASSERT_GT(fit.step, 0u) << "the active columns never fit the response";
        ASSERT_TRUE(fit.before_the_count) << "the count ends this path, so this data set tests nothing";

        EXPECT_EQ(actions.size(), fit.step) << "steps behind the fit, where nothing is left to fit";
        EXPECT_EQ(fit.active, fit.step) << "one column per step";
        EXPECT_EQ(path.solver->get_num_actives(), fit.step);
        EXPECT_TRUE(path.solver->get_dropped_indices().empty());
        const std::vector<double>& rss = path.solver->get_rss();
        EXPECT_LE(rss.back(), fitted_rss * rss.front());
        EXPECT_LE(path.solver->get_residuals().norm(), fitted_residual * d.y.norm());
        const ct::VectorXcd beta = path.solver->get_beta();
        const ct::VectorXcd returned = d.X * beta.head(size.p) + d.D * beta.tail(size.L);
        EXPECT_LE((d.y - returned).norm(), fitted_residual * d.y.norm()) << "the coefficients do not give y back";
    });
}

/** @brief On these cases the order of entry is free of the units: the columns times 1/3 with the response times 7,
 *  and the columns times sqrt(5) with the response over 11, give the actions of the first units. Behind the fit
 *  a step would run on rounding, which every system of units rounds in its own way. */
TYPED_TEST(CTSolverFittedResponse, TheOrderOfEntryIsFreeOfTheUnits) {
    for_each_data_set(open_data_sets, [](const Size& size, const Recipe& recipe, const Data& d,
                                         const std::string& name) {
        const double lambda2 = lambda2_of<TypeParam>(recipe);
        const Path<TypeParam> one(d, size, lambda2);
        for (const Units& units : other_units) {
            SCOPED_TRACE(::testing::Message() << name << ", columns times " << units.columns << ", response times "
                                              << units.response);
            const Path<TypeParam> other(d, size, lambda2, units);
            EXPECT_EQ(other.solver->get_actions(), one.solver->get_actions());
        }
    });
}

/** @brief A path that ended with the fit stays ended. A later call, for the whole path and for one dummy more,
 *  adds no step and changes no getter. A copy that is saved there and loaded returns the same in every getter,
 *  and its later calls add nothing either. */
TYPED_TEST(CTSolverFittedResponse, ALaterCallAndALoadedCopyAddNoStep) {
    const TemporaryFile file;
    for_each_data_set(open_data_sets, [&file](const Size& size, const Recipe& recipe, const Data& d,
                                              const std::string& name) {
        SCOPED_TRACE(name);
        const double lambda2 = lambda2_of<TypeParam>(recipe);
        Path<TypeParam> path(d, size, lambda2);
        const Fit fit = fit_of<TypeParam>(path.solver->get_actions(), d, size, recipe, lambda2);
        ASSERT_TRUE(fit.before_the_count) << "the count ends this path, so this data set tests nothing";
        ASSERT_EQ(path.solver->get_actions().size(), fit.step) << "the path does not end with the fit";
        const Getters at_the_end(*path.solver);

        const lg::ScopedWarningsOff quiet(true);
        path.solver->save(file.path());
        TypeParam loaded = TypeParam::load(file.path(), path.X_map, path.D_map);
        expect_no_change(Getters(loaded), at_the_end, "the loaded copy");

        for (TypeParam* solver : {path.solver.get(), &loaded}) {
            solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
            expect_no_change(Getters(*solver), at_the_end, solver == &loaded ? "the loaded copy, a call for the "
                                                           "whole path" : "a call for the whole path");
            solver->execute_step(solver->get_num_active_dummies() + 1, /*early_stop=*/true);
            expect_no_change(Getters(*solver), at_the_end, solver == &loaded ? "the loaded copy, a call for one "
                                                           "dummy more" : "a call for one dummy more");
        }
    });
}

/** @brief A path ends with the fit also where the columns of a group are correlated at 1 - 1e-8 and at 1 - 1e-9: no
 *  step follows, in a later call neither, nor in a loaded copy. The step runs on numbers that are less exact there,
 *  so the residuals are zero within 1e-3 of the response. Up to 1 - 1e-8 the order of entry is free of the units. */
TYPED_TEST(CTSolverFittedResponse, APathAtAnExtremeCorrelationEndsWithTheFit) {
    const TemporaryFile file;
    for_each_data_set(data_sets_at_extreme_correlation, [&file](const Size& size, const Recipe& recipe, const Data& d,
                                                                const std::string& name) {
        SCOPED_TRACE(::testing::Message() << name << ", own noise " << recipe.own << (recipe.real ? ", real" : ""));
        const double lambda2 = lambda2_of<TypeParam>(recipe);
        Path<TypeParam> path(d, size, lambda2);
        const std::vector<std::vector<int>> actions = path.solver->get_actions();
        const Fit fit = fit_of<TypeParam>(actions, d, size, recipe, lambda2);
        ASSERT_TRUE(fit.before_the_count) << "the count ends this path, so this data set tests nothing";
        EXPECT_EQ(actions.size(), fit.step) << "steps behind the fit, where nothing is left to fit";
        EXPECT_TRUE(path.solver->get_dropped_indices().empty());
        EXPECT_LE(path.solver->get_residuals().norm(), 1e-3 * d.y.norm());

        const lg::ScopedWarningsOff quiet(true);
        path.solver->save(file.path());
        TypeParam loaded = TypeParam::load(file.path(), path.X_map, path.D_map);
        for (TypeParam* solver : {path.solver.get(), &loaded}) {
            solver->execute_step(/*T_stop=*/0, /*early_stop=*/false);
            EXPECT_EQ(solver->get_actions(), actions) << (solver == &loaded ? "the loaded copy" : "a later call");
        }
        if (recipe.own < own_noise_1e8) { return; }
        for (const Units& units : other_units) {
            EXPECT_EQ(Path<TypeParam>(d, size, lambda2, units).solver->get_actions(), actions) << "the units";
        }
    });
}

/** @brief Genuine steps stay. With a noise of 1e-9 and of 1e-10 of the signal the active columns fit the response
 *  only where the count says so, and the path goes on until then with one column per step. At lambda2 = 0 the
 *  smallest level that a full step would leave in these data sets is 10 to 15 times the bound of the rule at
 *  the noise 1e-10 and 102 to 153 times at 1e-9. An informed solver runs with its ridge and at lambda2 = 0. */
TYPED_TEST(CTSolverFittedResponse, APathWithLittleNoiseGoesOnUntilTheCountEndsIt) {
    for_each_data_set(data_sets_with_little_noise, [](const Size& size, const Recipe& recipe, const Data& d,
                                                      const std::string& name) {
        std::vector<double> ridges{0.0};
        if (is_informed<TypeParam>) { ridges.push_back(ridge); }
        for (const double lambda2 : ridges) {
            SCOPED_TRACE(name + ", lambda2 " + std::to_string(lambda2));
            const Path<TypeParam> path(d, size, lambda2);
            const std::vector<std::vector<int>>& actions = path.solver->get_actions();
            const Fit fit = fit_of<TypeParam>(actions, d, size, recipe, lambda2);
            ASSERT_FALSE(fit.before_the_count);
            EXPECT_EQ(fit.step, actions.size()) << "the path ends before the count says so, and steps are lost";
            EXPECT_EQ(path.solver->get_num_actives(), actions.size()) << "one column per step";
            EXPECT_GE(path.solver->get_num_actives(), static_cast<std::size_t>(size.n));
        }
    });
}

/** @brief Coefficients of modulus 1, 1e-3 and 1e-6 without noise. The path holds all three variables and ends with
 *  the step that fits the response. Before the smallest one joins, a full step leaves 9e5 times the bound of
 *  the rule, which is measured against the first level. Every coefficient is returned within 1e-3 of its size:
 *  a fit returns the smallest one within 3e-9, and a path without it misses it by 1. */
TYPED_TEST(CTSolverFittedResponse, APathWithCoefficientsOfVeryDifferentSizeEndsWithTheFit) {
    for_each_data_set(data_sets_with_falling_coefficients, [](const Size& size, const Recipe& recipe, const Data& d,
                                                              const std::string& name) {
        SCOPED_TRACE(name);
        const double lambda2 = lambda2_of<TypeParam>(recipe);
        const Path<TypeParam> path(d, size, lambda2);
        const std::vector<std::vector<int>>& actions = path.solver->get_actions();
        const Fit fit = fit_of<TypeParam>(actions, d, size, recipe, lambda2);
        ASSERT_GT(fit.step, 0u) << "the path ends before it holds the three variables";
        ASSERT_TRUE(fit.before_the_count) << "the count ends this path, so this data set tests nothing";
        EXPECT_EQ(actions.size(), fit.step) << "steps behind the fit, where nothing is left to fit";

        const ct::VectorXcd beta = path.solver->get_beta();
        for (std::size_t k = 0; k < d.support.size(); ++k) {
            const ct::Scalar given = d.coefficients[k];
            EXPECT_LE(std::abs(beta(static_cast<Eigen::Index>(d.support[k])) - given), 1e-3 * std::abs(given))
                << "the coefficient of modulus " << std::abs(given);
        }
    });
}

/** @brief The step that ends a path by the rule is the full step. With a tolerance of 1e-9 and a noise of 1e-8 of the
 *  signal the path ends when it holds the active variables, and its residuals are orthogonal to the active columns. */
TYPED_TEST(CTSolverFittedResponse, TheStepThatFitsIsTheFullStep) {
    for (const Size& size : sizes) {
        for (const bool grouped : {false, true}) {
            for (const std::uint64_t seed : {40001, 40002, 40003, 40004}) {
                SCOPED_TRACE(std::string(size.name) + (grouped ? ", grouped" : "") + ", seed " + std::to_string(seed));
                const Data d = data_of(size, with_noise("noise 1e-8", 1e-8, grouped), seed);
                const PathWithTolerance<TypeParam> path(d, size, /*lambda2=*/0.0, /*tol=*/1e-9);
                EXPECT_LT(path.solver->get_num_actives(), static_cast<std::size_t>(size.n)) << "the count ends it";
                EXPECT_LE(left_on_the_actives(*path.solver, d, size, 0.0), left_by_a_full_step);
            }
        }
    }
}

/** @brief The end of a path at a tolerance of 1e-3, on a noise of 0.08 of the signal. The path ends with the full step
 *  on the first active columns whose least-squares fit leaves at most 100 times the tolerance, and with no step
 *  before or behind it. There the fit leaves 0.38 to 0.58 of that bound, and in front of it 3.1 times or more. */
TYPED_TEST(CTSolverFittedResponse, AtALargeToleranceThePathEndsWithTheFirstFitInTheBound) {
    constexpr double tol = 1e-3;
    for (const Size& size : sizes) {
        for (const bool real : {false, true}) {
            for (const std::uint64_t seed : {1, 2, 3, 4}) {
                SCOPED_TRACE(std::string(size.name) + (real ? ", real" : "") + ", seed " + std::to_string(seed));
                Recipe recipe = with_noise("noise 0.08", 0.08, false);
                recipe.real = real;
                const Data d = data_of(size, recipe, seed);
                const PathWithTolerance<TypeParam> path(d, size, /*lambda2=*/0.0, tol);
                const std::vector<std::size_t> actives = path.solver->get_actives();
                EXPECT_LE(left_on_the_actives(*path.solver, d, size, 0.0), left_by_a_full_step);
                EXPECT_LE(level_behind_a_fit(d, actives, actives.size()), 100 * tol);
                for (std::size_t count = 1; count < actives.size(); ++count) {
                    EXPECT_GT(level_behind_a_fit(d, actives, count), 100 * tol) << "a step behind the fit";
                }
            }
        }
    }
}

/** @brief The rule reads the largest level of all inactive columns. The last dummy is zero here, so it has no
 *  correlation at any step, and with a noise of 1e-9 the path still goes on until the count ends it. */
TYPED_TEST(CTSolverFittedResponse, AColumnOfZerosHidesNoGenuineStep) {
    for (const Size& size : sizes) {
        for (const std::uint64_t seed : {60001, 60002, 60003, 60004}) {
            SCOPED_TRACE(std::string(size.name) + ", seed " + std::to_string(seed));
            Data d = data_of(size, with_noise("noise 1e-9", 1e-9, false), seed);
            d.D.col(size.L - 1).setZero();
            const PathWithTolerance<TypeParam> path(d, size, /*lambda2=*/0.0, ct::epsilon);
            EXPECT_EQ(path.solver->get_num_actives(), static_cast<std::size_t>(size.n));
        }
    }
}

/** @brief The tests of the two solvers with group rows. */
template <typename T>
class CTSolverFittedGroups : public ::testing::Test {};

using InformedSolvers = ::testing::Types<lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverFittedGroups, InformedSolvers, NameOfASolver);

/** @brief The group rows belong to the system that is fitted. Two active variables of a group whose coefficients sum
 *  to zero carry no group penalty, so with a noise of 1e-8 and a tolerance of 1e-9 the path with its ridge ends
 *  when it holds them, with the full step: no active column keeps a modified correlation. */
TYPED_TEST(CTSolverFittedGroups, AGroupWhoseCoefficientsSumToZeroIsFittedWithItsRidge) {
    for (const Size& size : sizes) {
        for (const std::uint64_t seed : {50001, 50002, 50003, 50004}) {
            SCOPED_TRACE(std::string(size.name) + ", seed " + std::to_string(seed));
            Data d = data_of(size, with_noise("noise alone is read", 1.0, false), seed);
            const Eigen::Index first = size.group * static_cast<Eigen::Index>(seed % 5);
            const Eigen::Index second = first + 2 * size.group;
            const ct::VectorXcd noise = d.y;
            d.y = d.X.col(first) - d.X.col(first + 1) + 0.5 * (d.X.col(second) - d.X.col(second + 1));
            d.y += (1e-8 * d.y.norm() / noise.norm()) * noise;
            const PathWithTolerance<TypeParam> path(d, size, ridge, /*tol=*/1e-9);
            EXPECT_LT(path.solver->get_num_actives(), static_cast<std::size_t>(size.n)) << "the count ends it";
            EXPECT_LE(left_on_the_actives(*path.solver, d, size, ridge), left_by_a_full_step);
        }
    }
}

/** @brief The same response without noise and at the default tolerance, where the columns of a group are correlated at
 *  1 - 1e-9: the path with its ridge ends when it holds the four variables. On each of these data sets a path that
 *  projects its running residual once takes 1 to 49 steps behind them. */
TYPED_TEST(CTSolverFittedGroups, AtAnExtremeCorrelationTheRidgeOfAGroupIsFittedAsWell) {
    const Recipe recipe = with_own_noise(extreme_without_noise, own_noise_1e9, false);
    const std::array<DataSet, 6> data_sets{{{wide, recipe, 26}, {wide, recipe, 31},
                                            {wide, with_own_noise(recipe, own_noise_1e9, true), 2},
                                            {wide, with_own_noise(recipe, own_noise_1e9, true), 24},
                                            {tall, recipe, 91}, {tall, recipe, 95}}};
    for (const DataSet& one : data_sets) {
        const Size& size = sizes[one.size];
        SCOPED_TRACE(std::string(size.name) + ", seed " + std::to_string(one.seed));
        Data d = data_of(size, one.recipe, one.seed);
        const Eigen::Index first = size.group * static_cast<Eigen::Index>(one.seed % 5);
        const Eigen::Index second = first + 2 * size.group;
        d.y = d.X.col(first) - d.X.col(first + 1) + 0.5 * (d.X.col(second) - d.X.col(second + 1));
        const Path<TypeParam> path(d, size, ridge);
        const std::vector<std::size_t>& actives = path.solver->get_actives();
        std::size_t last = 0;
        for (const Eigen::Index j : {first, first + 1, second, second + 1}) {
            const auto at = std::ranges::find(actives, static_cast<std::size_t>(j));
            ASSERT_NE(at, actives.end()) << "variable " << j << " is not held";
            last = std::max(last, static_cast<std::size_t>(at - actives.begin()));
        }
        EXPECT_EQ(actives.size(), last + 1) << "steps behind the fit, where nothing is left to fit";
    }
}

}  // namespace ctrex::test::ctsolvers::ad::fitted_response
