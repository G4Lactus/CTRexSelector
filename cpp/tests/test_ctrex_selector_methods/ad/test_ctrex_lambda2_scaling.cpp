// lambda2 is stated once, for columns of norm 1, and means the same in every scaling mode. Whoever scales the columns
// converts it: the selectors under ZSCORE, and a solver that standardizes its columns itself under its ZSCORE mode.
// Columns that nobody scales (NONE, normalize = false) convert nothing. Every property is measured on more rows than
// columns and on more columns than rows.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_solver_dispatch.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace ct = ctrex::utils::types;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
namespace rnd = ctrex::utils::random;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
using ctrex::ctsolvers::ad::CTSolverOptions;
using ctrex::ctsolvers::ad::CTSolverScalingMode;
using tc::dn::ScalingMode;
using tc::disp::CTSolverType;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_lambda2_scaling {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

// ------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------

/** @brief The sizes of a design: n rows and p variables in groups of group_size. */
struct Domain {
    const char* name;
    Eigen::Index n, p;
};
constexpr Domain domains[] = {{"n >= p", 80, 40}, {"p > n", 30, 60}};
constexpr Eigen::Index group_size = 5;

/** @brief The values of lambda2 that a caller gives. */
constexpr double given_values[] = {0.3, 3.0};

/** @brief A design and a response. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
};

/** @brief Seeded groups of phase-rotated copies of one signal, each copy with noise of its own of the size @p own.
 *  The first variable of three groups is active, at a signal-to-noise ratio of 8. The columns differ in their norms. */
Data grouped_data(const Domain& domain, double own, std::uint64_t seed) {
    const Eigen::Index n = domain.n, p = domain.p, num_groups = p / group_size;
    ct::MatrixXcd signals(n, num_groups), noise(n, p);
    dummygen::generate_dummies(signals, static_cast<std::size_t>(n), static_cast<std::size_t>(num_groups),
                               1000 + 3 * seed);
    dummygen::generate_dummies(noise, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 1001 + 3 * seed);
    std::mt19937_64 gen(1002 + 3 * seed);
    rnd::UniformReal phase(0.0, 6.28);
    rnd::Normal normal;

    Data d{ct::MatrixXcd(n, p), ct::VectorXcd::Zero(n)};
    for (Eigen::Index j = 0; j < p; ++j) {
        d.X.col(j) = std::polar(1.0, phase(gen)) * signals.col(j / group_size) + own * noise.col(j);
    }
    for (const Eigen::Index active : {0, 10, 20}) { d.y += ct::Scalar(1.0, 1.0) * d.X.col(active); }
    const double noise_sd = std::sqrt(d.y.squaredNorm() / static_cast<double>(n) / 16.0);
    for (Eigen::Index i = 0; i < n; ++i) { d.y(i) += fx::draw_complex(normal, gen, noise_sd); }
    return d;
}

/** @brief The same data on columns of the norm @p norm. */
Data on_columns_of_norm(double norm, Data d) {
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) { d.X.col(j) *= norm / d.X.col(j).norm(); }
    return d;
}

// ------------------------------------------------------------------------------------------------
// Runs of a selector
// ------------------------------------------------------------------------------------------------

/** @brief The result of a selector on its own copy of the data. The restore of X is exact only up to rounding. */
template <class Selector, class Control>
auto result_of(const Data& d, Control control, ScalingMode mode) {
    const lg::ScopedWarningsOff quiet(true);
    Data copy = d;
    MatMap X(copy.X.data(), copy.X.rows(), copy.X.cols());
    const VecMap y(copy.y.data(), copy.y.size());
    control.K = 10;
    control.max_dummy_multiplier = 3;
    control.scaling_mode = mode;
    Selector selector(X, y, /*tFDR=*/0.2, control);
    selector.select();
    return selector.get_result();
}

/** @brief A run on data in a scaling mode with a lambda2 of the caller. */
using Select = tc::CTRexResult (*)(const Data&, ScalingMode, double);

template <CTSolverType solver, bool center = false>
tc::CTRexResult select_plain(const Data& d, ScalingMode mode, double lambda2) {
    auto control = fx::quiet_control<tc::CTRexControl>(/*seed=*/11);
    control.solver_type = solver;
    control.solver_params.lambda2 = lambda2;
    control.center = center;
    return result_of<tc::CTRexSelector>(d, control, mode);
}

template <CTSolverType solver>
tc::CTRexResult select_da(const Data& d, ScalingMode mode, double lambda2) {
    auto control = fx::quiet_control<da::CTRexDAControl>(/*seed=*/11);
    control.solver_type = solver;
    control.solver_params.lambda2 = lambda2;
    return result_of<da::CTRexDASelector>(d, control, mode);
}

/** @brief T-Rex+GVS on one track. A negative lambda2 leaves the choice to @p method. */
tg::CTRexGVSResult grouped_result(tg::GVSType track, const Data& d, ScalingMode mode, double lambda2,
                                  tg::GVSLambda2Method method = tg::GVSLambda2Method::AUTO, bool center = false) {
    auto control = fx::quiet_control<tg::CTRexGVSControl>(/*seed=*/11);
    control.gvs_type = track;
    control.lambda2 = lambda2;
    control.lambda2_method = method;
    control.center = center;
    return result_of<tg::CTRexGVSSelector>(d, control, mode);
}

template <tg::GVSType track, bool center = false>
tc::CTRexResult select_grouped(const Data& d, ScalingMode mode, double lambda2) {
    return grouped_result(track, d, mode, lambda2, tg::GVSLambda2Method::AUTO, center);
}

/** @brief The largest difference of two vote matrices, infinity for two shapes. */
double votes_apart(const tc::CTRexResult& a, const tc::CTRexResult& b) {
    if (a.Phi_mat.rows() != b.Phi_mat.rows() || a.Phi_mat.cols() != b.Phi_mat.cols()) {
        return std::numeric_limits<double>::infinity();
    }
    return (a.Phi_mat - b.Phi_mat).cwiseAbs().maxCoeff();
}

/** @brief Expects that two runs stopped at the same T with the same dummies, votes and selection, and that they
 *  selected something behind the first step. */
void expect_the_same_run(const tc::CTRexResult& a, const tc::CTRexResult& b) {
    EXPECT_GT(a.T_stop, 1u) << "a run that ends at its first step compares little";
    EXPECT_FALSE(a.selected_indices.empty()) << "an empty selection compares nothing";
    EXPECT_EQ(a.T_stop, b.T_stop);
    EXPECT_EQ(a.num_dummies, b.num_dummies);
    EXPECT_EQ(votes_apart(a, b), 0.0);
    EXPECT_EQ(a.selected_indices, b.selected_indices);
}

/** @brief A selector, the noise of a column beside the signal of its group, and the seed of the data. */
struct Scenario {
    Select select;
    double own;
    std::uint64_t seed;
};

/** @brief Expects one run under L2 and under ZSCORE for every lambda2 of the caller, in both domains. */
void expect_alike_under_l2_and_zscore(const Scenario& scenario) {
    for (const Domain& domain : domains) {
        const Data d = grouped_data(domain, scenario.own, scenario.seed);
        for (const double lambda2 : given_values) {
            SCOPED_TRACE(::testing::Message() << domain.name << ", lambda2 " << lambda2);
            expect_the_same_run(scenario.select(d, ScalingMode::L2, lambda2),
                                scenario.select(d, ScalingMode::ZSCORE, lambda2));
        }
    }
}

/** @brief Expects that a run under L2 is the run under NONE on columns that the caller scaled to norm 1. */
void expect_nothing_converted_under_none(const Scenario& scenario) {
    for (const Domain& domain : domains) {
        const Data d = grouped_data(domain, scenario.own, scenario.seed);
        for (const double lambda2 : given_values) {
            SCOPED_TRACE(::testing::Message() << domain.name << ", lambda2 " << lambda2);
            expect_the_same_run(scenario.select(d, ScalingMode::L2, lambda2),
                                scenario.select(on_columns_of_norm(1.0, d), ScalingMode::NONE, lambda2));
        }
    }
}

// At a noise of 0.7 two columns of a group have a coherence of about 0.67. No path of the IEN track comes near its
// exact fit on this data set, where rounding could decide what joins. T-Rex+DA deflates the votes inside a group, so
// it gets columns that are less coherent.
constexpr Scenario plain_enet{select_plain<CTSolverType::CTENET>, /*own=*/0.7, /*seed=*/2};
constexpr Scenario plain_enet_aug{select_plain<CTSolverType::CTENET_AUG>, /*own=*/0.7, /*seed=*/2};
constexpr Scenario da_enet{select_da<CTSolverType::CTENET>, /*own=*/1.5, /*seed=*/30};
constexpr Scenario gvs_en{select_grouped<tg::GVSType::EN>, /*own=*/0.7, /*seed=*/2};
constexpr Scenario gvs_ien{select_grouped<tg::GVSType::IEN>, /*own=*/0.7, /*seed=*/24};

// ------------------------------------------------------------------------------------------------
// Runs of a solver
// ------------------------------------------------------------------------------------------------

/** @brief A solver of type T on its own copy of the data, with one dummy per variable. */
template <class T>
struct SolverRun {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    MatMap X_map, D_map;
    VecMap y_map;
    T solver;

    SolverRun(const Data& d, const ct::MatrixXcd& dummies, const CTSolverOptions& options)
        : X(d.X), D(dummies), y(d.y), X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()),
          y_map(y.data(), y.size()), solver(built(options)) {}

    // The maps point into the members
    SolverRun(const SolverRun&) = delete;
    SolverRun& operator=(const SolverRun&) = delete;

private:
    /** @brief Returns the solver, the informed ones with the groups of the variables. */
    T built(const CTSolverOptions& options) {
        if constexpr (std::is_same_v<T, lars::CTSolverIENET> || std::is_same_v<T, lars::CTSolverIENETAug>) {
            Eigen::VectorXi groups(X.cols());
            for (Eigen::Index j = 0; j < groups.size(); ++j) { groups(j) = static_cast<int>(j / group_size); }
            return T(X_map, D_map, y_map, groups, options);
        } else {
            return T(X_map, D_map, y_map, options);
        }
    }
};

/** @brief The number of dummies at which a path stops, before its end. */
constexpr std::size_t stop_at = 5;

/** @brief One seeded dummy per variable. */
ct::MatrixXcd dummies_for(const Data& d, std::uint64_t seed) {
    ct::MatrixXcd D(d.X.rows(), d.X.cols());
    dummygen::generate_dummies(D, static_cast<std::size_t>(D.rows()), static_cast<std::size_t>(D.cols()),
                               900000 + seed);
    return D;
}

/** @brief The options of a solver that standardizes its columns itself. */
CTSolverOptions writer_options(CTSolverScalingMode mode, bool intercept, double lambda2) {
    return CTSolverOptions{.normalize = true, .intercept = intercept, .scaling_mode = mode, .lambda2 = lambda2};
}

/** @brief The options of a solver on columns that the caller scaled. */
CTSolverOptions reader_options(double lambda2, CTSolverScalingMode mode = CTSolverScalingMode::L2) {
    return CTSolverOptions{.normalize = false, .intercept = false, .scaling_mode = mode, .lambda2 = lambda2};
}

/** @brief How far two paths are apart. */
struct Distance {
    bool same_order = false;   ///< the columns entered in one order
    double coefficients = std::numeric_limits<double>::infinity();   ///< of all steps, relative to their size
    double rss = std::numeric_limits<double>::infinity();            ///< of any step, relative to the first one
};

/** @brief Compares two paths. The coefficients of @p b are multiplied by @p unit first, the norm of the columns of b
 *  in units of those of a. */
template <class T>
Distance distance(const T& a, const T& b, double unit = 1.0) {
    Distance apart;
    apart.same_order = a.get_actions() == b.get_actions() && a.get_actives() == b.get_actives();
    if (!apart.same_order) { return apart; }
    const ct::MatrixXcd path = a.get_beta_path().dense();
    apart.coefficients = (path - unit * b.get_beta_path().dense()).norm() / path.norm();
    // The coefficients of the last step, by the function that returns them alone
    const ct::VectorXcd last = a.get_beta();
    apart.coefficients = std::max(apart.coefficients, (last - unit * b.get_beta()).norm() / last.norm());
    const std::vector<double>&rss_a = a.get_rss(), &rss_b = b.get_rss();
    if (rss_a.size() != rss_b.size() || rss_a.empty()) { return apart; }
    apart.rss = 0.0;
    for (std::size_t k = 0; k < rss_a.size(); ++k) {
        apart.rss = std::max(apart.rss, std::abs(rss_a[k] - rss_b[k]) / rss_a[0]);
    }
    return apart;
}

/** @brief The largest distance that rounding explains. */
constexpr double rounding = 1e-10;

/** @brief Expects one order of entry, and coefficients and residual sums of squares that differ by rounding alone. */
void expect_the_same_path(const Distance& apart) {
    ASSERT_TRUE(apart.same_order) << "the columns entered in another order";
    EXPECT_LT(apart.coefficients, rounding);
    EXPECT_LT(apart.rss, rounding);
}

/** @brief The name of a solver in the name of a test. */
struct NameOfASolver {
    template <typename T>
    static std::string GetName(int) {
        if (std::is_same_v<T, lars::CTSolverENET>) { return "CTENET"; }
        if (std::is_same_v<T, lars::CTSolverENETAug>) { return "CTENETAug"; }
        return std::is_same_v<T, lars::CTSolverIENET> ? "CTIENET" : "CTIENETAug";
    }
};

}  // namespace

// ------------------------------------------------------------------------------------------------
// The selectors
// ------------------------------------------------------------------------------------------------

/** @brief Every selector gives one run under L2 and under ZSCORE for one lambda2 of the caller: the T of the stop, the
 *  dummies, the votes at every T and the selection. */
TEST(Lambda2OfASelector, ThePlainSelectorWithCTENETSelectsAlikeUnderL2AndZScore) {
    expect_alike_under_l2_and_zscore(plain_enet);
}
TEST(Lambda2OfASelector, ThePlainSelectorWithCTENETAugSelectsAlikeUnderL2AndZScore) {
    expect_alike_under_l2_and_zscore(plain_enet_aug);
}
TEST(Lambda2OfASelector, TRexDASelectsAlikeUnderL2AndZScore) { expect_alike_under_l2_and_zscore(da_enet); }
TEST(Lambda2OfASelector, TRexGVSOnTheENTrackSelectsAlikeUnderL2AndZScore) { expect_alike_under_l2_and_zscore(gvs_en); }
TEST(Lambda2OfASelector, TRexGVSOnTheIENTrackSelectsAlikeUnderL2AndZScore) {
    expect_alike_under_l2_and_zscore(gvs_ien);
}

/** @brief Under center the columns still have the squared norm n - 1 under ZSCORE, so the conversion is the same. */
TEST(Lambda2OfASelector, ACenteredDesignIsConvertedAlike) {
    const std::pair<const char*, Select> centered[] = {{"plain, CTENET", select_plain<CTSolverType::CTENET, true>},
                                                       {"T-Rex+GVS, EN", select_grouped<tg::GVSType::EN, true>}};
    for (const auto& [name, select] : centered) {
        SCOPED_TRACE(name);
        expect_alike_under_l2_and_zscore({select, /*own=*/0.7, /*seed=*/2});
    }
}

/** @brief L2 and NONE convert nothing: a run under L2 is the run under NONE on columns of norm 1, the columns for which
 *  lambda2 is stated. */
TEST(Lambda2OfASelector, L2AndNoneConvertNothing) {
    for (const auto& [name, scenario] :
         {std::pair{"plain, CTENET", plain_enet}, std::pair{"plain, CTENET_AUG", plain_enet_aug},
          std::pair{"T-Rex+DA", da_enet}, std::pair{"T-Rex+GVS, EN", gvs_en}, std::pair{"T-Rex+GVS, IEN", gvs_ien}}) {
        SCOPED_TRACE(name);
        expect_nothing_converted_under_none(scenario);
    }
}

/** @brief The result of T-Rex+GVS reports lambda2 as it is stated, for columns of norm 1, in every scaling mode: the
 *  value of the caller, 3 for the default, and one pick of the rule CV_1SE_CCD. */
TEST(Lambda2OfASelector, TRexGVSReportsLambda2ForColumnsOfNormOne) {
    for (const Domain& domain : domains) {
        const Data d = on_columns_of_norm(1.0, grouped_data(domain, /*own=*/0.7, /*seed=*/2));
        for (const auto track : {tg::GVSType::EN, tg::GVSType::IEN}) {
            const double pick =
                grouped_result(track, d, ScalingMode::L2, -1.0, tg::GVSLambda2Method::CV_1SE_CCD).lambda2_used;
            for (const auto& [name, mode] : {std::pair{"L2", ScalingMode::L2}, std::pair{"ZSCORE", ScalingMode::ZSCORE},
                                             std::pair{"NONE", ScalingMode::NONE}}) {
                SCOPED_TRACE(::testing::Message() << domain.name << (track == tg::GVSType::EN ? ", EN, " : ", IEN, ")
                                                  << name);
                for (const double lambda2 : given_values) {
                    EXPECT_EQ(grouped_result(track, d, mode, lambda2).lambda2_used, lambda2);
                }
                EXPECT_EQ(grouped_result(track, d, mode, -1.0).lambda2_used, 3.0) << "the default";
                EXPECT_NEAR(grouped_result(track, d, mode, -1.0, tg::GVSLambda2Method::CV_1SE_CCD).lambda2_used, pick,
                            rounding * pick)
                    << "the pick of the rule";
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The solvers
// ------------------------------------------------------------------------------------------------

/** @brief The tests of the four solvers that read a lambda2. */
template <typename T>
class Lambda2OfASolver : public ::testing::Test {};

using SolversWithLambda2 =
    ::testing::Types<lars::CTSolverENET, lars::CTSolverENETAug, lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(Lambda2OfASolver, SolversWithLambda2, NameOfASolver);

/** @brief A solver that standardizes its columns itself gives one path under L2 and under ZSCORE for one lambda2, with
 *  and without an intercept, and it returns the lambda2 that it was given. */
TYPED_TEST(Lambda2OfASolver, AnswersAlikeUnderL2AndZScore) {
    for (const Domain& domain : domains) {
        const Data d = grouped_data(domain, /*own=*/0.7, /*seed=*/2);
        const ct::MatrixXcd D = dummies_for(d, /*seed=*/2);
        for (const bool intercept : {false, true}) {
            for (const double lambda2 : given_values) {
                SCOPED_TRACE(::testing::Message() << domain.name << (intercept ? ", intercept" : ", no intercept")
                                                  << ", lambda2 " << lambda2);
                SolverRun<TypeParam> l2(d, D, writer_options(CTSolverScalingMode::L2, intercept, lambda2));
                SolverRun<TypeParam> zscore(d, D, writer_options(CTSolverScalingMode::ZSCORE, intercept, lambda2));
                l2.solver.execute_step(stop_at, /*early_stop=*/true);
                zscore.solver.execute_step(stop_at, /*early_stop=*/true);
                EXPECT_EQ(l2.solver.get_lambda2(), lambda2);
                EXPECT_EQ(zscore.solver.get_lambda2(), lambda2);
                expect_the_same_path(distance(l2.solver, zscore.solver));
            }
        }
    }
}

/** @brief A solver that is saved under ZSCORE and loaded goes on with the penalty of its first part: the whole path is
 *  the one of L2. */
TYPED_TEST(Lambda2OfASolver, ALoadedSolverGoesOnWithTheSamePenalty) {
    constexpr double lambda2 = 3.0;
    for (const Domain& domain : domains) {
        SCOPED_TRACE(domain.name);
        const Data d = grouped_data(domain, /*own=*/0.7, /*seed=*/2);
        const ct::MatrixXcd D = dummies_for(d, /*seed=*/2);
        SolverRun<TypeParam> l2(d, D, writer_options(CTSolverScalingMode::L2, /*intercept=*/true, lambda2));
        SolverRun<TypeParam> zscore(d, D, writer_options(CTSolverScalingMode::ZSCORE, /*intercept=*/true, lambda2));
        l2.solver.execute_step(stop_at, /*early_stop=*/true);
        zscore.solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        const std::string file =
            ::testing::TempDir() + "ctrex_lambda2_scaling_" + NameOfASolver::GetName<TypeParam>(0) + ".bin";
        zscore.solver.save(file);
        TypeParam loaded = TypeParam::load(file, zscore.X_map, zscore.D_map);
        EXPECT_EQ(loaded.get_lambda2(), lambda2);
        loaded.execute_step(stop_at, /*early_stop=*/true);
        ASSERT_GT(loaded.get_num_steps(), zscore.solver.get_num_steps());
        expect_the_same_path(distance(l2.solver, loaded));
    }
}

/** @brief A solver on columns that the caller scaled converts nothing, whatever scaling mode its options name. The
 *  penalty acts relative to the squared norm of a column: 4 c on columns of norm 2 is c on columns of norm 1. The
 *  reader on columns of norm 1 is the solver that scales by L2, so c is stated for these columns. */
TYPED_TEST(Lambda2OfASolver, AReaderConvertsNothing) {
    for (const Domain& domain : domains) {
        const Data raw = grouped_data(domain, /*own=*/0.7, /*seed=*/2);
        const Data unit = on_columns_of_norm(1.0, raw), twice = on_columns_of_norm(2.0, raw);
        const Data dummies{dummies_for(raw, /*seed=*/2), raw.y};
        const ct::MatrixXcd D_unit = on_columns_of_norm(1.0, dummies).X, D_twice = on_columns_of_norm(2.0, dummies).X;
        for (const double lambda2 : given_values) {
            SCOPED_TRACE(::testing::Message() << domain.name << ", lambda2 " << lambda2);
            SolverRun<TypeParam> reader(unit, D_unit, reader_options(lambda2));
            SolverRun<TypeParam> named_zscore(unit, D_unit, reader_options(lambda2, CTSolverScalingMode::ZSCORE));
            SolverRun<TypeParam> on_norm_two(twice, D_twice, reader_options(4.0 * lambda2));
            SolverRun<TypeParam> scaled_by_l2(
                twice, D_twice, writer_options(CTSolverScalingMode::L2, /*intercept=*/false, lambda2));
            for (auto* run : {&reader, &named_zscore, &on_norm_two, &scaled_by_l2}) {
                run->solver.execute_step(stop_at, /*early_stop=*/true);
            }
            EXPECT_EQ(named_zscore.solver.get_lambda2(), lambda2);
            EXPECT_EQ(on_norm_two.solver.get_lambda2(), 4.0 * lambda2);
            {
                SCOPED_TRACE("normalize = false beside ZSCORE");
                ASSERT_EQ(reader.solver.get_actions(), named_zscore.solver.get_actions());
                EXPECT_EQ(reader.solver.get_beta_path().dense(), named_zscore.solver.get_beta_path().dense());
            }
            {
                SCOPED_TRACE("columns of norm 2");
                expect_the_same_path(distance(reader.solver, on_norm_two.solver, /*unit=*/2.0));
            }
            {
                SCOPED_TRACE("scaled by L2");
                expect_the_same_path(distance(reader.solver, scaled_by_l2.solver, /*unit=*/2.0));
            }
        }
    }
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::ctrex_lambda2_scaling
