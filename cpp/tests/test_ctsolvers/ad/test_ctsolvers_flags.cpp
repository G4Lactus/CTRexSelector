// The flags of a T-solver: intercept centers X, D and y and counts the intercept, normalize scales the columns,
// and precentered counts the intercept on data that the caller centered.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fpc = ctrex::utils::fp_classify;
namespace lg = ctrex::utils::logging;
namespace rnd = ctrex::utils::random;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;
using ctrex::ctsolvers::ad::CTSolverOptions;
using ctrex::ctsolvers::ad::CTSolverScalingMode;

namespace ctrex::test::ctsolvers::ad::flags {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

/** @brief Gaussian integers whose columns sum to exactly zero (parts in [-6, 6], the last row closes the sum):
 *  the complex mean of a column is an exact 0, so centering it changes no bit. */
ct::MatrixXcd exactly_centered_integers(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    auto draw = [&rng] { return static_cast<double>(rnd::uniform_index(rng, 13)) - 6.0; };
    ct::MatrixXcd M(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        ct::Scalar sum(0.0, 0.0);
        for (Eigen::Index i = 0; i + 1 < n; ++i) {
            const double re = draw();
            const double im = draw();
            M(i, j) = ct::Scalar(re, im);
            sum += M(i, j);
        }
        M(n - 1, j) = -sum;
    }
    return M;
}

/** @brief Complex Gaussian columns with a mean far from 0 and norms far from 1. */
ct::MatrixXcd shifted_columns(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        M.col(j) *= 2.0 + static_cast<double>(j);
        M.col(j).array() += ct::Scalar(1.5, -0.5 * static_cast<double>(j + 1));
    }
    return M;
}

/** @brief Group ids of the informed elastic nets: three neighbouring columns per group. */
Eigen::VectorXi groups_of_three(Eigen::Index p) {
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) { groups(j) = static_cast<int>(j / 3); }
    return groups;
}

/** @brief The solvers whose quadratic penalty (lambda2 > 0) lifts the row bound of the active set. */
template <typename T>
constexpr bool lifts_row_bound =
    std::is_same_v<T, lars::CTSolverENET> || std::is_same_v<T, lars::CTSolverENETAug> ||
    std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>;

/** @brief Builds a solver of type T with the given lambda2, and with groups of three for the informed ones. */
template <typename T>
std::unique_ptr<T> make_solver(MatMap& X, MatMap& D, VecMap& y, CTSolverOptions options, double lambda2 = 0.5) {
    options.lambda2 = lambda2;
    if constexpr (std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>) {
        return std::make_unique<T>(X, D, y, groups_of_three(X.cols()), options);
    } else {
        return std::make_unique<T>(X, D, y, options);
    }
}

/** @brief True when two matrices hold the same bits. */
bool same_bits(const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
}

/** @brief Expects two Cp sequences to agree entry by entry, a NaN matching a NaN. */
void expect_same_cp(const std::vector<double>& a, const std::vector<double>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (fpc::isnan(a[k])) {
            EXPECT_TRUE(fpc::isnan(b[k])) << "step " << k;
        } else {
            EXPECT_EQ(a[k], b[k]) << "step " << k;
        }
    }
}

/** @brief An exactly centered design with three active variables: n = 20 rows against p + L = 60 columns. */
struct CenteredData {
    static constexpr Eigen::Index n = 20;
    static constexpr Eigen::Index p = 30;
    static constexpr Eigen::Index L = 30;

    ct::MatrixXcd X0 = exactly_centered_integers(n, p, 11);
    ct::MatrixXcd D0 = exactly_centered_integers(n, L, 12);
    ct::VectorXcd y0;

    CenteredData() {
        ct::VectorXcd beta = ct::VectorXcd::Zero(p);
        beta(1) = ct::Scalar(3.0, 1.0);
        beta(4) = ct::Scalar(-2.0, 0.0);
        beta(9) = ct::Scalar(2.0, -1.0);
        y0 = X0 * beta + exactly_centered_integers(n, 1, 13).col(0);
    }
};

/** @brief The options of a solver that runs on centered data as given and counts their intercept. */
CTSolverOptions precentered_reader() {
    return CTSolverOptions{.normalize = false, .intercept = false, .precentered = true, .tie_seed = 7};
}

}  // namespace


template <typename T>
class CTSolverFlags : public ::testing::Test {};

using CenteringSolvers = ::testing::Types<lars::CTSolverLARS, lars::CTSolverENET, lars::CTSolverENETAug,
                                          lars::CTSolverIENET, lars::CTSolverIENETAug, omp::CTSolverOMP>;
TYPED_TEST_SUITE(CTSolverFlags, CenteringSolvers);

/** @brief A reader with precentered on data that the caller centered counts the intercept as intercept = true
 *  does on the same data: same path, degrees of freedom and Cp, and at most n - 1 actives unless lambda2
 *  lifts the bound. The data are exactly centered, so the centering of the writer changes no bit. */
TYPED_TEST(CTSolverFlags, PrecenteredCountsTheInterceptAsInterceptDoes) {
    const CenteredData data;
    constexpr Eigen::Index n = CenteredData::n, p = CenteredData::p, L = CenteredData::L;
    // The run takes every dummy and so goes into saturation, where a solver may report a collinear column
    const std::size_t T_stop = static_cast<std::size_t>(L);
    const lg::ScopedWarningsOff quiet(true);

    ct::MatrixXcd Xa = data.X0, Da = data.D0;
    ct::VectorXcd ya = data.y0;
    MatMap Xa_map(Xa.data(), n, p), Da_map(Da.data(), n, L);
    VecMap ya_map(ya.data(), n);
    auto fitted = make_solver<TypeParam>(Xa_map, Da_map, ya_map,
                                         CTSolverOptions{.normalize = false, .intercept = true, .tie_seed = 7});
    fitted->execute_step(T_stop, /*early_stop=*/true);

    ct::MatrixXcd Xb = data.X0, Db = data.D0;
    ct::VectorXcd yb = data.y0;
    MatMap Xb_map(Xb.data(), n, p), Db_map(Db.data(), n, L);
    VecMap yb_map(yb.data(), n);
    auto precentered = make_solver<TypeParam>(Xb_map, Db_map, yb_map, precentered_reader());
    EXPECT_TRUE(same_bits(Xb, data.X0) && same_bits(Db, data.D0)) << "precentered touches no data";
    precentered->execute_step(T_stop, /*early_stop=*/true);

    EXPECT_EQ(fitted->get_actions(), precentered->get_actions());
    EXPECT_EQ(fitted->get_dof(), precentered->get_dof());
    EXPECT_EQ(fitted->get_num_actives(), precentered->get_num_actives());
    expect_same_cp(fitted->get_cp(), precentered->get_cp());
    EXPECT_EQ(precentered->get_dof().front(), 1u);
    if constexpr (!lifts_row_bound<TypeParam>) {
        EXPECT_LE(precentered->get_num_actives(), static_cast<std::size_t>(n - 1));
    }

    // Without precentered the same reader counts no intercept
    ct::MatrixXcd Xc = data.X0, Dc = data.D0;
    ct::VectorXcd yc = data.y0;
    MatMap Xc_map(Xc.data(), n, p), Dc_map(Dc.data(), n, L);
    VecMap yc_map(yc.data(), n);
    auto plain = make_solver<TypeParam>(Xc_map, Dc_map, yc_map,
                                        CTSolverOptions{.normalize = false, .intercept = false, .tie_seed = 7});
    EXPECT_EQ(plain->get_dof().front(), 0u);
}


/** @brief CTENETAug with both flags off takes the data as given. With precentered it counts the intercept as the
 *  reader of its twin CTENET does. */
TEST(CTSolverFlagsOfTheTwins, APrecenteredCTENETAugCountsAsItsTwin) {
    const CenteredData data;
    constexpr Eigen::Index n = CenteredData::n, p = CenteredData::p, L = CenteredData::L;
    const std::size_t T_stop = static_cast<std::size_t>(L);

    ct::MatrixXcd Xa = data.X0, Da = data.D0;
    ct::VectorXcd ya = data.y0;
    MatMap Xa_map(Xa.data(), n, p), Da_map(Da.data(), n, L);
    VecMap ya_map(ya.data(), n);
    auto native = make_solver<lars::CTSolverENET>(Xa_map, Da_map, ya_map, precentered_reader());
    native->execute_step(T_stop, /*early_stop=*/true);

    ct::MatrixXcd Xb = data.X0, Db = data.D0;
    ct::VectorXcd yb = data.y0;
    MatMap Xb_map(Xb.data(), n, p), Db_map(Db.data(), n, L);
    VecMap yb_map(yb.data(), n);
    auto augmented = make_solver<lars::CTSolverENETAug>(Xb_map, Db_map, yb_map, precentered_reader());
    augmented->execute_step(T_stop, /*early_stop=*/true);

    EXPECT_EQ(augmented->get_dof().front(), 1u);
    EXPECT_EQ(native->get_actions(), augmented->get_actions());
    EXPECT_EQ(native->get_dof(), augmented->get_dof());
}


/** @brief At lambda2 = 0 a solver by row augmentation runs CT-LARS on its copy. It hands precentered to that
 *  solver, which then counts the intercept and stops at n - 1 actives. */
TEST(CTSolverFlagsOfTheTwins, AtLambdaTwoZeroPrecenteredReachesTheInnerSolver) {
    const CenteredData data;
    constexpr Eigen::Index n = CenteredData::n, p = CenteredData::p, L = CenteredData::L;
    const std::size_t T_stop = static_cast<std::size_t>(L);
    const lg::ScopedWarningsOff quiet(true);

    ct::MatrixXcd Xa = data.X0, Da = data.D0;
    ct::VectorXcd ya = data.y0;
    MatMap Xa_map(Xa.data(), n, p), Da_map(Da.data(), n, L);
    VecMap ya_map(ya.data(), n);
    auto lars_path = make_solver<lars::CTSolverLARS>(Xa_map, Da_map, ya_map, precentered_reader());
    lars_path->execute_step(T_stop, /*early_stop=*/true);
    ASSERT_EQ(lars_path->get_dof().front(), 1u);

    auto check = [&]<typename T>(const char* name) {
        SCOPED_TRACE(name);
        ct::MatrixXcd Xb = data.X0, Db = data.D0;
        ct::VectorXcd yb = data.y0;
        MatMap Xb_map(Xb.data(), n, p), Db_map(Db.data(), n, L);
        VecMap yb_map(yb.data(), n);
        auto augmented = make_solver<T>(Xb_map, Db_map, yb_map, precentered_reader(), /*lambda2=*/0.0);
        augmented->execute_step(T_stop, /*early_stop=*/true);
        EXPECT_EQ(augmented->get_actions(), lars_path->get_actions());
        EXPECT_EQ(augmented->get_dof(), lars_path->get_dof());
        EXPECT_LE(augmented->get_num_actives(), static_cast<std::size_t>(n - 1));
    };
    check.template operator()<lars::CTSolverENETAug>("CTENETAug");
    check.template operator()<lars::CTSolverIENETAug>("CTIENETAug");
}


/** @brief CT-IENET-Aug applies the two flags to its copies as its twin CT-IENET applies them in place: on data
 *  that are neither centered nor scaled the two take the same path under each combination of the flags. */
TEST(CTSolverFlagsOfTheTwins, CTIENETAugAppliesTheTwoFlagsAsItsTwin) {
    constexpr Eigen::Index n = 30, p = 6, L = 6;
    const ct::MatrixXcd X0 = shifted_columns(n, p, 41);
    const ct::MatrixXcd D0 = shifted_columns(n, L, 42);
    const ct::VectorXcd y0 = X0.col(0) * ct::Scalar(2.0, 1.0) - X0.col(3) + D0.col(1) * 0.1;
    const std::size_t T_stop = static_cast<std::size_t>(L);

    struct Flags { bool normalize; bool intercept; };
    std::vector<std::vector<std::vector<int>>> paths;
    for (const Flags f : {Flags{false, true}, Flags{true, false}, Flags{true, true}, Flags{false, false}}) {
        SCOPED_TRACE(std::string("normalize = ") + (f.normalize ? "true" : "false") + ", intercept = " +
                     (f.intercept ? "true" : "false"));
        const CTSolverOptions options{.normalize = f.normalize, .intercept = f.intercept, .tie_seed = 7};

        ct::MatrixXcd Xa = X0, Da = D0;
        ct::VectorXcd ya = y0;
        MatMap Xa_map(Xa.data(), n, p), Da_map(Da.data(), n, L);
        VecMap ya_map(ya.data(), n);
        auto native = make_solver<lars::CTSolverIENET>(Xa_map, Da_map, ya_map, options);
        native->execute_step(T_stop, /*early_stop=*/true);

        ct::MatrixXcd Xb = X0, Db = D0;
        ct::VectorXcd yb = y0;
        MatMap Xb_map(Xb.data(), n, p), Db_map(Db.data(), n, L);
        VecMap yb_map(yb.data(), n);
        auto augmented = make_solver<lars::CTSolverIENETAug>(Xb_map, Db_map, yb_map, options);
        EXPECT_TRUE(same_bits(Xb, X0) && same_bits(Db, D0)) << "the solver by row augmentation writes nothing";
        augmented->execute_step(T_stop, /*early_stop=*/true);

        EXPECT_EQ(native->get_actions(), augmented->get_actions());
        EXPECT_EQ(native->get_dof(), augmented->get_dof());
        EXPECT_EQ(augmented->get_dof().front(), f.intercept ? 1u : 0u);
        paths.push_back(augmented->get_actions());
    }
    // The flags matter on these data: a solver that ignored one of them would repeat a path
    EXPECT_NE(paths[0], paths[2]) << "normalize changes the path";
    EXPECT_NE(paths[1], paths[2]) << "intercept changes the path";
}


/** @brief intercept centers X and D and counts the intercept, normalize scales their columns, each without
 *  the other. A reader writes nothing, the response of the caller is never written, and restore() gives the
 *  design back. */
TEST(CTSolverFlagSplit, InterceptCentersAndNormalizeScales) {
    constexpr Eigen::Index n = 30, p = 6, L = 6;
    const ct::MatrixXcd X0 = shifted_columns(n, p, 21);
    const ct::MatrixXcd D0 = shifted_columns(n, L, 22);
    // A response with the intercept (4, -3)
    ct::VectorXcd y0 = X0.col(0) * ct::Scalar(2.0, 1.0) - X0.col(3) + D0.col(1) * 0.1;
    y0.array() += ct::Scalar(4.0, -3.0);

    struct Flags { bool normalize; bool intercept; };
    // CT-LARS and CT-OMP each decide in their own constructor whether the base preprocesses
    auto check = [&]<typename T>(const char* name, const Flags f) {
        SCOPED_TRACE(std::string(name) + ", normalize = " + (f.normalize ? "true" : "false") + ", intercept = " +
                     (f.intercept ? "true" : "false"));
        ct::MatrixXcd X = X0, D = D0;
        ct::VectorXcd y = y0;
        MatMap X_map(X.data(), n, p), D_map(D.data(), n, L);
        VecMap y_map(y.data(), n);
        const CTSolverOptions options{.normalize = f.normalize, .intercept = f.intercept,
                                      .scaling_mode = CTSolverScalingMode::L2};
        EXPECT_EQ(options.writes_design(), f.normalize || f.intercept);
        T solver(X_map, D_map, y_map, options);

        // Each column is the raw one, centered under intercept and then scaled to unit norm under normalize
        auto expect_columns = [&](const ct::MatrixXcd& now, const ct::MatrixXcd& raw, const char* which) {
            for (Eigen::Index j = 0; j < raw.cols(); ++j) {
                ct::VectorXcd expected = raw.col(j);
                if (f.intercept) { expected.array() -= expected.mean(); }
                if (f.normalize) { expected /= expected.norm(); }
                EXPECT_LE((now.col(j) - expected).norm(), 1e-13 * expected.norm()) << which << ", column " << j;
            }
        };
        expect_columns(X, X0, "X");
        expect_columns(D, D0, "D");
        if (!options.writes_design()) {
            EXPECT_TRUE(same_bits(X, X0) && same_bits(D, D0)) << "a reader writes nothing";
        }
        EXPECT_TRUE(same_bits(y, y0)) << "the response of the caller is never written";

        EXPECT_EQ(solver.get_dof().front(), f.intercept ? 1u : 0u);
        solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
        // The intercept on the scale of the raw data: mean(y) - sum_j mean(x_j) beta_j over X and D
        const ct::VectorXcd beta = solver.get_beta();
        ct::Scalar expected_intercept(0.0, 0.0);
        if (f.intercept) {
            expected_intercept = y0.mean();
            for (Eigen::Index j = 0; j < p; ++j) { expected_intercept -= X0.col(j).mean() * beta(j); }
            for (Eigen::Index j = 0; j < L; ++j) { expected_intercept -= D0.col(j).mean() * beta(p + j); }
            EXPECT_GT(std::abs(expected_intercept), 0.1) << "the data have an intercept";
        }
        EXPECT_LE(std::abs(solver.get_intercept() - expected_intercept), 1e-10);

        solver.restore();
        EXPECT_TRUE(X.isApprox(X0, 1e-12));
        EXPECT_TRUE(D.isApprox(D0, 1e-12));
    };
    for (const Flags f : {Flags{false, true}, Flags{true, false}, Flags{true, true}, Flags{false, false}}) {
        check.template operator()<lars::CTSolverLARS>("CTLARS", f);
        check.template operator()<omp::CTSolverOMP>("CTOMP", f);
    }
}


/** @brief By default a solver centers, scales to norm 1 and counts the intercept: its path on p + L > n columns
 *  ends at n - 1 actives, the rank of centered data. The response carries noise, so no smaller set fits it. */
TEST(CTSolverFlagSplit, ByDefaultASolverCentersScalesAndCountsTheIntercept) {
    const CTSolverOptions defaults;
    EXPECT_TRUE(defaults.normalize);
    EXPECT_TRUE(defaults.intercept);
    EXPECT_FALSE(defaults.precentered);
    EXPECT_EQ(defaults.scaling_mode, CTSolverScalingMode::L2);
    EXPECT_EQ(defaults.tie_seed, 0);
    EXPECT_TRUE(defaults.writes_design());

    constexpr Eigen::Index n = 12, p = 10, L = 10;
    ct::MatrixXcd X = shifted_columns(n, p, 31);
    ct::MatrixXcd D = shifted_columns(n, L, 32);
    ct::VectorXcd y = X.col(0) * ct::Scalar(2.0, 1.0) - X.col(3) + D.col(1) * 0.1 + shifted_columns(n, 1, 33).col(0);
    MatMap X_map(X.data(), n, p), D_map(D.data(), n, L);
    VecMap y_map(y.data(), n);

    lars::CTSolverLARS solver(X_map, D_map, y_map);
    for (Eigen::Index j = 0; j < p; ++j) {
        EXPECT_LE(std::abs(X.col(j).mean()), 1e-14) << "column " << j << " is centered";
        EXPECT_NEAR(X.col(j).norm(), 1.0, 1e-12) << "column " << j << " has norm 1";
    }
    EXPECT_EQ(solver.get_dof().front(), 1u);
    solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    EXPECT_EQ(solver.get_num_actives(), static_cast<std::size_t>(n - 1));
}


/** @brief precentered is part of the archive: a loaded solver goes on counting the intercept, and its Cp
 *  reads the same n. Checked for a solver of its own and for the two solvers by row augmentation. */
TEST(CTSolverFlagSplit, PrecenteredIsPartOfTheArchive) {
    const CenteredData data;
    constexpr Eigen::Index n = CenteredData::n, p = CenteredData::p, L = CenteredData::L;
    const std::size_t T_stop = 6;

    auto check = [&]<typename T>(const char* name) {
        SCOPED_TRACE(name);
        ct::MatrixXcd Xa = data.X0, Da = data.D0;
        ct::VectorXcd ya = data.y0;
        MatMap Xa_map(Xa.data(), n, p), Da_map(Da.data(), n, L);
        VecMap ya_map(ya.data(), n);
        auto cold = make_solver<T>(Xa_map, Da_map, ya_map, precentered_reader());
        cold->execute_step(T_stop, /*early_stop=*/true);

        ct::MatrixXcd Xb = data.X0, Db = data.D0;
        ct::VectorXcd yb = data.y0;
        MatMap Xb_map(Xb.data(), n, p), Db_map(Db.data(), n, L);
        VecMap yb_map(yb.data(), n);
        auto warm = make_solver<T>(Xb_map, Db_map, yb_map, precentered_reader());
        warm->execute_step(/*T_stop=*/2, /*early_stop=*/true);
        const std::string file = ::testing::TempDir() + "ctrex_flags_" + name + ".bin";
        warm->save(file);

        auto loaded = T::load(file, Xb_map, Db_map);
        loaded.execute_step(T_stop, /*early_stop=*/true);
        EXPECT_EQ(loaded.get_actions(), cold->get_actions());
        EXPECT_EQ(loaded.get_dof(), cold->get_dof());
        EXPECT_EQ(loaded.get_dof().back(), loaded.get_num_actives() + 1u);
        expect_same_cp(loaded.get_cp(), cold->get_cp());
    };
    check.template operator()<lars::CTSolverLARS>("CTLARS");
    check.template operator()<lars::CTSolverENETAug>("CTENETAug");
    check.template operator()<lars::CTSolverIENETAug>("CTIENETAug");
}

}  // namespace ctrex::test::ctsolvers::ad::flags
