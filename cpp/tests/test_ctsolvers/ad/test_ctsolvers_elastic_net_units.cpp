// The units in which CT-ENET answers, by its native form and by row augmentation: the coefficients come back as
// they are on orthogonal columns of any norm, the intercept follows them, the knots and alpha are in the unit of the
// columns that the solver runs on, a refused column changes no factor, and a file keeps all of it. Every property is
// measured on more columns than rows and on more rows than columns.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include <cereal/archives/portable_binary.hpp>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ctrex::test::ctsolvers::ad::elastic_net_units {

namespace {

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
using ctrex::ctsolvers::ad::CTSolverOptions;
using ctrex::ctsolvers::ad::CTSolverScalingMode;
using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

/** @brief The sizes of a design: n rows, p variables and as many dummies. */
struct Domain {
    const char* name;
    Eigen::Index n, p;
};
constexpr Domain domains[] = {{"n >= p", 60, 20}, {"p > n", 30, 50}};

/** @brief The number of active variables, the first ones. */
constexpr Eigen::Index num_active = 4;

/** @brief A design matrix, a dummy matrix, a response and the coefficients that made it. */
struct Design {
    ct::MatrixXcd X, D;
    ct::VectorXcd y, beta;

    /** @brief Returns the columns of X and D side by side. */
    ct::MatrixXcd columns() const {
        ct::MatrixXcd Z(X.rows(), X.cols() + D.cols());
        Z << X, D;
        return Z;
    }
};

/** @brief Seeded complex Gaussian columns of variance 1. */
ct::MatrixXcd drawn(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    return M;
}

/** @brief Seeded numbers in [low, high). */
Eigen::VectorXd drawn_between(double low, double high, Eigen::Index count, std::uint64_t seed) {
    const ct::MatrixXcd z = drawn(count, 1, seed);
    // The squared modulus of a proper Gaussian number of variance 1 is exponential
    return low + (high - low) * (1.0 - (-z.col(0).cwiseAbs2()).array().exp());
}

/** @brief Seeded coefficients of the active variables with moduli in [1, 2) and any phase, 0 for the others. */
ct::VectorXcd drawn_coefficients(Eigen::Index p, std::uint64_t seed) {
    const Eigen::VectorXd moduli = drawn_between(1.0, 2.0, num_active, seed);
    const ct::MatrixXcd phases = drawn(num_active, 1, seed + 1);
    ct::VectorXcd beta = ct::VectorXcd::Zero(p);
    for (Eigen::Index j = 0; j < num_active; ++j) { beta(j) = std::polar(moduli(j), std::arg(phases(j, 0))); }
    return beta;
}

/** @brief Multiplies every column by a seeded number in [0.5, 3), so that no two norms agree. */
void give_every_column_a_norm(ct::MatrixXcd& M, std::uint64_t seed) {
    const Eigen::VectorXd factors = drawn_between(0.5, 3.0, M.cols(), seed);
    for (Eigen::Index j = 0; j < M.cols(); ++j) { M.col(j) *= factors(j); }
}

/** @brief A response without noise on active columns that are orthogonal to each other, to every other column and to
 *  the constant one. So centering changes none of these products, and an @p offset belongs to the intercept.
 *  @param largest_mean Above 0 every active column gets a mean of its own, of a modulus up to this number: the columns
 *  are then orthogonal once they are centered, and the intercept holds the coefficients. */
Design orthogonal_design(const Domain& domain, std::uint64_t seed, ct::Scalar offset, double largest_mean = 0.0) {
    const Eigen::Index n = domain.n, p = domain.p;
    ct::MatrixXcd start(n, num_active + 1);
    start << ct::MatrixXcd::Ones(n, 1), drawn(n, num_active, seed);
    const ct::MatrixXcd Q = Eigen::HouseholderQR<ct::MatrixXcd>(start).householderQ() *
                            ct::MatrixXcd::Identity(n, num_active + 1);
    const ct::MatrixXcd active = Q.rightCols(num_active);

    Design d{drawn(n, p, seed + 100000), drawn(n, p, seed + 200000), {}, drawn_coefficients(p, seed + 300000)};
    d.X -= active * (active.adjoint() * d.X).eval();
    d.D -= active * (active.adjoint() * d.D).eval();
    d.X.leftCols(num_active) = active;
    give_every_column_a_norm(d.X, seed + 400000);
    give_every_column_a_norm(d.D, seed + 500000);
    if (largest_mean > 0.0) {
        const Eigen::VectorXd moduli = drawn_between(0.5 * largest_mean, largest_mean, num_active, seed + 600000);
        const ct::MatrixXcd phases = drawn(num_active, 1, seed + 700000);
        for (Eigen::Index j = 0; j < num_active; ++j) {
            d.X.col(j).array() += std::polar(moduli(j), std::arg(phases(j, 0)));
        }
    }
    d.y = d.X * d.beta;
    d.y.array() += offset;
    return d;
}

/** @brief Drawn columns scaled to @p norm times a number in [0.5, 3), and a response with noise. */
Design noisy_design(const Domain& domain, std::uint64_t seed, double norm) {
    const Eigen::Index n = domain.n, p = domain.p;
    Design d{drawn(n, p, seed), drawn(n, p, seed + 100000), {}, drawn_coefficients(p, seed + 200000)};
    d.X.colwise().normalize();
    d.D.colwise().normalize();
    give_every_column_a_norm(d.X, seed + 300000);
    give_every_column_a_norm(d.D, seed + 400000);
    d.y = d.X * d.beta + 0.2 * drawn(n, 1, seed + 500000).col(0);
    d.X *= norm;
    d.D *= norm;
    return d;
}

/** @brief A path that refuses columns. The columns 0 and 3 have norm 100, 2 and 5 are their copies, and lambda2 =
 *  1e-10 is too small beside this norm to keep a copy. The columns 1, 4 and 6 have norms of 1e-5 to 3e-5, where the
 *  factor lies between 1.11 and 2. The levels place the refusals in front of and behind the norm of column 1. */
struct RefusalDesign : Design {
    static constexpr double lambda2 = 1e-10;
    inline static const std::vector<std::vector<int>> actions{{1}, {-3}, {2}, {4}, {-6}, {5}, {7}};
};

/** @brief Builds the design: a response without noise on five orthogonal columns, the other ones orthogonal to it. */
RefusalDesign refusal_design(const Domain& domain, std::uint64_t seed) {
    struct Active { Eigen::Index column; double norm, level; };
    constexpr Eigen::Index count = 5;
    constexpr Active actives[count] = {{0, 100.0, 100.0}, {1, 1e-5, 1e-5}, {3, 100.0, 8e-6}, {4, 2e-5, 6e-6},
                                       {6, 3e-5, 4e-6}};
    const Eigen::Index n = domain.n, p = domain.p;
    const ct::MatrixXcd Q = Eigen::HouseholderQR<ct::MatrixXcd>(drawn(n, count, seed)).householderQ() *
                            ct::MatrixXcd::Identity(n, count);
    const ct::MatrixXcd phases = drawn(count, 1, seed + 100000);

    RefusalDesign d{{1e-5 * drawn(n, p, seed + 200000), 1e-5 * drawn(n, p, seed + 300000), {}, ct::VectorXcd::Zero(p)}};
    d.X -= Q * (Q.adjoint() * d.X).eval();
    d.D -= Q * (Q.adjoint() * d.D).eval();
    for (Eigen::Index k = 0; k < count; ++k) {
        const Active& active = actives[k];
        // The correlation of the column with y is its squared norm times its coefficient
        d.X.col(active.column) = active.norm * Q.col(k);
        d.beta(active.column) = std::polar(active.level / (active.norm * active.norm), std::arg(phases(k, 0)));
    }
    d.X.col(2) = d.X.col(0);
    d.X.col(5) = d.X.col(3);
    d.y = d.X * d.beta;
    return d;
}

/** @brief A solver of type T on its own copy of a design. */
template <typename T>
struct OnACopy {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    MatMap X_map, D_map;
    VecMap y_map;
    T solver;

    OnACopy(const Design& d, const CTSolverOptions& options)
        : X(d.X), D(d.D), y(d.y), X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()),
          y_map(y.data(), y.size()), solver(X_map, D_map, y_map, options) {}

    // The maps point into the members
    OnACopy(const OnACopy&) = delete;
    OnACopy& operator=(const OnACopy&) = delete;
};

/** @brief The columns as given: no scaling, no centering. */
CTSolverOptions reader_options(double lambda2) {
    return CTSolverOptions{.normalize = false, .intercept = false, .lambda2 = lambda2};
}

/** @brief The largest error of a coefficient at the end of the path, relative to the largest true one. A variable
 *  without an effect and a dummy have the true coefficient 0. */
template <typename T>
double error_of_the_coefficients(const Design& d, const CTSolverOptions& options) {
    OnACopy<T> run(d, options);
    run.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    ct::VectorXcd error = run.solver.get_beta();
    error.head(d.beta.size()) -= d.beta;
    const double at_the_end = error.cwiseAbs().maxCoeff();
    // The last step of the path in one object is the same answer
    const ct::MatrixXcd path = run.solver.get_beta_path().dense();
    const double of_the_path = (path.rightCols(1) - run.solver.get_beta()).cwiseAbs().maxCoeff();
    return std::max(at_the_end, of_the_path) / d.beta.cwiseAbs().maxCoeff();
}

/** @brief The error of the intercept at the end of the path. Its truth is the offset of the response, because the
 *  coefficients belong to the columns as they are. */
template <typename T>
double error_of_the_intercept(const Design& d, const CTSolverOptions& options, ct::Scalar offset) {
    OnACopy<T> run(d, options);
    run.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    return std::abs(run.solver.get_intercept() - offset);
}

/** @brief How far CT-ENET is from the truth and from its form by row augmentation on a path that refuses columns. */
struct RefusalErrors {
    bool actions = true;         ///< both solvers refuse and take the columns as the design places them
    double coefficients = 0.0;   ///< the largest error of a coefficient, relative to the largest true one
    double path = 0.0;           ///< the coefficients of all steps, native off row augmentation
    double residuals = 0.0;      ///< get_residuals() off y - Z b with the naive b, in units of |y|
};

/** @brief Measures both solvers on a path that refuses columns. */
RefusalErrors errors_under_refusals(const RefusalDesign& d) {
    const lg::ScopedWarningsOff quiet(true);  // a refusal warns
    OnACopy<lars::CTSolverENET> native(d, reader_options(RefusalDesign::lambda2));
    OnACopy<lars::CTSolverENETAug> wrapper(d, reader_options(RefusalDesign::lambda2));
    native.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    wrapper.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    RefusalErrors errors;
    errors.actions = native.solver.get_actions() == RefusalDesign::actions &&
                     wrapper.solver.get_actions() == RefusalDesign::actions;
    if (!errors.actions) { return errors; }
    const ct::VectorXcd beta = native.solver.get_beta();
    ct::VectorXcd off = beta;
    off.head(d.beta.size()) -= d.beta;
    errors.coefficients = off.cwiseAbs().maxCoeff() / d.beta.cwiseAbs().maxCoeff();
    const ct::MatrixXcd path = wrapper.solver.get_beta_path().dense();
    errors.path = (native.solver.get_beta_path().dense() - path).norm() / path.norm();
    const ct::MatrixXcd Z = d.columns();
    const Eigen::ArrayXd factors = 1.0 + RefusalDesign::lambda2 / Z.colwise().squaredNorm().transpose().array();
    const ct::VectorXcd naive = beta.array() / factors.cast<ct::Scalar>();
    errors.residuals = (native.solver.get_residuals() - (d.y - Z * naive)).norm() / d.y.norm();
    return errors;
}

/** @brief The moduli |x_j^H (y - Z b) - lambda2 b_j| of all columns at the step @p step, with the naive coefficients
 *  b, which are those of get_beta() without the factor 1 + lambda2 / ||x_j||^2. */
template <typename T>
Eigen::VectorXd moduli_of_the_correlations(const Design& d, const T& solver, double lambda2, int step) {
    const ct::MatrixXcd Z = d.columns();
    const Eigen::VectorXd factors = 1.0 + lambda2 * Z.colwise().squaredNorm().transpose().array().inverse();
    const ct::VectorXcd naive = solver.get_beta(step).cwiseQuotient(factors.cast<ct::Scalar>());
    return (Z.adjoint() * (d.y - Z * naive) - lambda2 * naive).cwiseAbs();
}

/** @brief How far the knots of a reader and its alpha are from the level of the correlations. */
struct Distance {
    double active = 0.0;     ///< an active modulus off the knot, in units of the first knot
    double inactive = 0.0;   ///< an inactive modulus above the knot, in units of the first knot
    double alpha = 0.0;      ///< alpha off level / (level + lambda2) at the level that the path reached
    std::size_t knots = 0;   ///< the number of knots
};

/** @brief Measures the knot of every step, the level at its start, and alpha after the last one. */
template <typename T>
Distance distance_from_the_level(const Design& d, const T& solver, double lambda2) {
    const std::vector<double>& knots = solver.get_lambda();
    const auto path = solver.get_beta_path();
    Distance distance;
    distance.knots = knots.size();
    for (std::size_t k = 0; k < knots.size(); ++k) {
        const Eigen::VectorXd moduli = moduli_of_the_correlations(d, solver, lambda2, static_cast<int>(k));
        for (const std::size_t j : path.steps[k].idx) {
            const double off = std::abs(moduli(static_cast<Eigen::Index>(j)) - knots[k]);
            distance.active = std::max(distance.active, off / knots[0]);
        }
        distance.inactive = std::max(distance.inactive, (moduli.maxCoeff() - knots[k]) / knots[0]);
    }
    const double level = moduli_of_the_correlations(d, solver, lambda2, -1).maxCoeff();
    distance.alpha = std::abs(solver.get_alpha() - level / (level + lambda2));
    return distance;
}

/** @brief The name of a solver in the name of a test. */
struct NameOfASolver {
    template <typename T>
    static std::string GetName(int) {
        return std::is_same_v<T, lars::CTSolverENET> ? "CTENET" : "CTENETAug";
    }
};

}  // namespace

/** @brief The tests of the native CT-ENET and of its form by row augmentation. */
template <typename T>
class CTSolverElasticNetUnits : public ::testing::Test {};

using ElasticNets = ::testing::Types<lars::CTSolverENET, lars::CTSolverENETAug>;
TYPED_TEST_SUITE(CTSolverElasticNetUnits, ElasticNets, NameOfASolver);

/** @brief Without noise the true coefficients come back on orthogonal columns, whatever norm the columns have when
 *  the solver runs on them: 1 under L2, sqrt(n - 1) under ZSCORE, and any norm of its own for every column of a
 *  reader. */
TYPED_TEST(CTSolverElasticNetUnits, TheTrueCoefficientsComeBackOnOrthogonalColumns) {
    const ct::Scalar offset(3.0, -2.0);
    for (const Domain& domain : domains) {
        for (const double lambda2 : {0.1, 1.0, 10.0}) {
            SCOPED_TRACE(::testing::Message() << domain.name << ", lambda2 " << lambda2);
            const Design with_offset = orthogonal_design(domain, /*seed=*/11, offset);
            const Design without_offset = orthogonal_design(domain, /*seed=*/11, 0.0);
            const CTSolverOptions l2{.scaling_mode = CTSolverScalingMode::L2, .lambda2 = lambda2};
            const CTSolverOptions zscore{.scaling_mode = CTSolverScalingMode::ZSCORE, .lambda2 = lambda2};
            EXPECT_LT(error_of_the_coefficients<TypeParam>(with_offset, l2), 1e-11) << "L2";
            EXPECT_LT(error_of_the_coefficients<TypeParam>(with_offset, zscore), 1e-11) << "ZSCORE";
            EXPECT_LT(error_of_the_coefficients<TypeParam>(without_offset, reader_options(lambda2)), 1e-11)
                << "columns that the caller scaled";
        }
    }
}

/** @brief The intercept belongs to the corrected coefficients: on active columns with means of their own it is the
 *  offset of the response, under L2, under ZSCORE and for columns that are centered but not scaled. */
TYPED_TEST(CTSolverElasticNetUnits, TheInterceptFollowsTheCorrectedCoefficients) {
    const ct::Scalar offset(3.0, -2.0);
    for (const Domain& domain : domains) {
        const Design d = orthogonal_design(domain, /*seed=*/61, offset, /*largest_mean=*/2.0);
        for (const double lambda2 : {0.1, 1.0, 10.0}) {
            SCOPED_TRACE(::testing::Message() << domain.name << ", lambda2 " << lambda2);
            const CTSolverOptions l2{.scaling_mode = CTSolverScalingMode::L2, .lambda2 = lambda2};
            const CTSolverOptions zscore{.scaling_mode = CTSolverScalingMode::ZSCORE, .lambda2 = lambda2};
            const CTSolverOptions centered{.normalize = false, .intercept = true, .lambda2 = lambda2};
            for (const CTSolverOptions& options : {l2, zscore, centered}) {
                const char* scaling = !options.normalize ? "not scaled"
                                      : options.scaling_mode == CTSolverScalingMode::L2 ? "L2" : "ZSCORE";
                EXPECT_LT(error_of_the_intercept<TypeParam>(d, options, offset), 1e-10) << scaling;
                EXPECT_LT(error_of_the_coefficients<TypeParam>(d, options), 1e-11) << scaling;
            }
        }
    }
}

/** @brief The active columns share their modulus |x_j^H (y - Z b) - lambda2 b_j| at the start of every step, no other
 *  column lies above it, and it is the knot of the step for columns x_j of any norm. After the last step alpha is
 *  level / (level + lambda2) at the level that the path reached. */
TYPED_TEST(CTSolverElasticNetUnits, TheKnotsAndAlphaAreInTheUnitOfTheColumns) {
    for (const Domain& domain : domains) {
        for (const double norm : {1.0, std::sqrt(static_cast<double>(domain.n - 1))}) {
            const Design d = noisy_design(domain, /*seed=*/21, norm);
            for (const double lambda2 : {0.1, 1.0, 3.0}) {
                SCOPED_TRACE(::testing::Message() << domain.name << ", norm " << norm << ", lambda2 " << lambda2);
                OnACopy<TypeParam> run(d, reader_options(lambda2));
                EXPECT_EQ(run.solver.get_alpha(), 1.0) << "no level before the first step";
                for (const std::size_t T_stop : {std::size_t{1}, std::size_t{5}}) {
                    run.solver.execute_step(T_stop, /*early_stop=*/true);
                    const Distance distance = distance_from_the_level(d, run.solver, lambda2);
                    ASSERT_GE(distance.knots, T_stop) << "T_stop " << T_stop;
                    EXPECT_EQ(distance.knots, run.solver.get_num_steps()) << "T_stop " << T_stop;
                    EXPECT_LT(distance.active, 1e-11) << "T_stop " << T_stop;
                    EXPECT_LT(distance.inactive, 1e-11) << "T_stop " << T_stop;
                    EXPECT_LT(distance.alpha, 1e-11) << "T_stop " << T_stop;
                }
            }
        }
    }
}

/** @brief lambda2 is stated for columns of norm 1 in both scaling modes, so the same value is the same model. The
 *  steps, the coefficients, the intercept and alpha agree, and the knots are apart by the factor sqrt(n - 1). */
TYPED_TEST(CTSolverElasticNetUnits, TheSameLambda2IsTheSameModelInBothScalingModes) {
    for (const Domain& domain : domains) {
        SCOPED_TRACE(domain.name);
        const double squared_norm = static_cast<double>(domain.n - 1);
        const Design d = noisy_design(domain, /*seed=*/31, /*norm=*/1.0);
        OnACopy<TypeParam> l2(d, {.scaling_mode = CTSolverScalingMode::L2, .lambda2 = 0.5});
        OnACopy<TypeParam> zscore(d, {.scaling_mode = CTSolverScalingMode::ZSCORE, .lambda2 = 0.5});
        l2.solver.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        zscore.solver.execute_step(/*T_stop=*/5, /*early_stop=*/true);

        ASSERT_EQ(l2.solver.get_actions(), zscore.solver.get_actions());
        const ct::MatrixXcd path_l2 = l2.solver.get_beta_path().dense();
        const ct::MatrixXcd path_zscore = zscore.solver.get_beta_path().dense();
        EXPECT_LT((path_l2 - path_zscore).norm(), 1e-11 * path_l2.norm());
        EXPECT_LT(std::abs(l2.solver.get_intercept() - zscore.solver.get_intercept()), 1e-11);
        EXPECT_LT(l2.solver.get_alpha(), 1.0);
        EXPECT_NEAR(l2.solver.get_alpha(), zscore.solver.get_alpha(), 1e-11);
        const std::vector<double>& knots = l2.solver.get_lambda();
        for (std::size_t k = 0; k < knots.size(); ++k) {
            EXPECT_NEAR(zscore.solver.get_lambda()[k] / std::sqrt(squared_norm), knots[k], 1e-11 * knots[0]) << k;
        }
    }
}

/** @brief A finite lambda2 whose product with n - 1 is not finite is refused under ZSCORE and taken under L2. */
TYPED_TEST(CTSolverElasticNetUnits, ALambda2ThatOverflowsOnTheColumnsIsRefused) {
    const Design d = noisy_design(domains[0], /*seed=*/81, /*norm=*/1.0);
    const auto build = [&](CTSolverScalingMode mode) {
        const OnACopy<TypeParam> run(d, {.scaling_mode = mode, .lambda2 = 1e308});
    };
    EXPECT_NO_THROW(build(CTSolverScalingMode::L2));
    EXPECT_THROW(build(CTSolverScalingMode::ZSCORE), std::invalid_argument);
}

/** @brief A solver that is saved after a first dummy and loaded goes on with the knots, the coefficients and the alpha
 *  of a run in one piece, in the same units. */
TYPED_TEST(CTSolverElasticNetUnits, ALoadedSolverGoesOnInTheSameUnits) {
    constexpr double lambda2 = 1.0;
    for (const Domain& domain : domains) {
        SCOPED_TRACE(domain.name);
        const Design d = noisy_design(domain, /*seed=*/41, /*norm=*/2.0);
        OnACopy<TypeParam> whole(d, reader_options(lambda2)), first_part(d, reader_options(lambda2));
        whole.solver.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        first_part.solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        const std::string file = ::testing::TempDir() + "ctrex_elastic_net_units_" +
                                 NameOfASolver::GetName<TypeParam>(0) + ".bin";
        first_part.solver.save(file);
        TypeParam loaded = TypeParam::load(file, first_part.X_map, first_part.D_map);
        EXPECT_EQ(loaded.get_lambda(), first_part.solver.get_lambda());
        EXPECT_EQ(loaded.get_alpha(), first_part.solver.get_alpha());
        EXPECT_EQ(loaded.get_beta(), first_part.solver.get_beta());

        loaded.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        ASSERT_GT(loaded.get_num_steps(), first_part.solver.get_num_steps());
        const Distance distance = distance_from_the_level(d, loaded, lambda2);
        EXPECT_EQ(distance.knots, whole.solver.get_num_steps());
        EXPECT_LT(distance.active, 1e-11);
        EXPECT_LT(distance.inactive, 1e-11);
        EXPECT_LT(distance.alpha, 1e-11);
        const ct::MatrixXcd path = whole.solver.get_beta_path().dense();
        EXPECT_LT((loaded.get_beta_path().dense() - path).norm(), 1e-11 * path.norm());
    }
}

/** @brief A column that is refused as collinear leaves every factor with its column, in front of and behind the column
 *  that has joined: the true coefficients come back, every step is the one by row augmentation, and the residuals
 *  are those of the naive fit. The correlation of a column of norm 100 carries a rounding error of 1e-14, and the
 *  column 3 joins at a level of 8e-6, so the coefficients behind it are exact to about 1e-9. */
TEST(CTSolverElasticNetRefusal, ARefusedColumnLeavesEveryFactorWithItsColumn) {
    for (const Domain& domain : domains) {
        SCOPED_TRACE(domain.name);
        const RefusalErrors errors = errors_under_refusals(refusal_design(domain, /*seed=*/71));
        ASSERT_TRUE(errors.actions) << "the columns 2 and 5 are refused, and 0, 1, 3, 4 and 6 join in this order";
        EXPECT_LT(errors.coefficients, 1e-7);
        EXPECT_LT(errors.path, 1e-7);
        EXPECT_LT(errors.residuals, 1e-11);
    }
}

/** @brief The coefficients of a CT-ENET read from an archive need no X and D: the file holds the squared norm of every
 *  active column. */
TEST(CTSolverElasticNetArchive, TheCoefficientsNeedNoDesign) {
    const Design d = noisy_design(domains[0], /*seed=*/51, /*norm=*/2.0);
    OnACopy<lars::CTSolverENET> run(d, reader_options(/*lambda2=*/1.0));
    run.solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);
    std::stringstream stream;
    {
        cereal::PortableBinaryOutputArchive out(stream);
        out(run.solver);
    }
    lars::CTSolverENET unconnected;
    {
        cereal::PortableBinaryInputArchive in(stream);
        in(unconnected);
    }
    EXPECT_EQ(unconnected.get_beta(), run.solver.get_beta());
    EXPECT_EQ(unconnected.get_beta_path().dense(), run.solver.get_beta_path().dense());
}

}  // namespace ctrex::test::ctsolvers::ad::elastic_net_units
