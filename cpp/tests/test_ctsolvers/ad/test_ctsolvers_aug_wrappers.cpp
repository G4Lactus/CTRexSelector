#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numbers>
#include <random>
#include <set>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace fx = ctrex::test::support;
using ctrex::ctsolvers::ad::CTSolverOptions;

namespace ctrex::test::ctsolvers::ad::aug_wrappers {

/**
 * @brief Fixture for the augmentation wrapper solvers: AR(1)-correlated
 * complex design, pre-standardized (the solvers run as readers), a
 * dummy block honoring the GVS layer contract L % p == 0, and a simple
 * contiguous group structure for the IEN wrapper.
 */
class AugWrapperTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 12;
    static constexpr Eigen::Index num_dummies_ = 24;  // 2 layers of p

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    ct::VectorXi groups_;

    void SetUp() override {
        std::mt19937_64 rng(20260815u);
        rnd::Normal gauss;
        const double rho = 0.7;
        const double innov = std::sqrt(1.0 - rho * rho);
        auto draw = [&]() {
            return fx::draw_complex(gauss, rng) / std::sqrt(2.0);
        };

        X_.resize(n_, p_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            X_(i, 0) = draw();
            for (Eigen::Index j = 1; j < p_; ++j) {
                X_(i, j) = rho * X_(i, j - 1) + innov * draw();
            }
        }
        D_.resize(n_, num_dummies_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            for (Eigen::Index j = 0; j < num_dummies_; ++j) {
                D_(i, j) = draw();
            }
        }

        ct::VectorXcd beta = ct::VectorXcd::Zero(p_);
        const double amps[4] = {2.0, -1.5, 1.0, -0.8};
        for (int k = 0; k < 4; ++k) {
            beta(k) = ct::Scalar(amps[k], 0.0) *
                      std::exp(ct::Scalar(0.0, std::numbers::pi * k / 3.0));
        }
        y_.resize(n_);
        ct::VectorXcd noise(n_);
        for (Eigen::Index i = 0; i < n_; ++i) { noise(i) = draw(); }
        y_ = X_ * beta + 0.5 * noise;

        scaler::ZScoreScaler().fit_transform_inplace(X_);
        scaler::ZScoreScaler().fit_transform_inplace(D_);
        scaler::center_y_inplace(y_);

        // Three contiguous groups of four predictors
        groups_.resize(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            groups_(j) = static_cast<int>(j / 4);
        }
    }

    Eigen::Map<ct::MatrixXcd> map_X() {
        return {X_.data(), X_.rows(), X_.cols()};
    }
    Eigen::Map<ct::MatrixXcd> map_D() {
        return {D_.data(), D_.rows(), D_.cols()};
    }
    Eigen::Map<ct::VectorXcd> map_y() { return {y_.data(), y_.size()}; }
};

TEST_F(AugWrapperTest, NativeAndAugmentedENAgreeToMachinePrecision) {
    for (double lambda2 : {0.25, 0.5, 1.0}) {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();

        lars::CTSolverENET native(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = lambda2});
        native.execute_step(/*T_stop=*/0, /*early_stop=*/false);

        auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
        lars::CTSolverENETAug aug(Xm2, Dm2, ym2, {.normalize = false, .intercept = false, .lambda2 = lambda2});
        aug.execute_step(/*T_stop=*/0, /*early_stop=*/false);

        EXPECT_EQ(native.get_actions(), aug.get_actions())
            << "lambda2 = " << lambda2;

        const ct::MatrixXcd bp_native = native.get_beta_path().dense();
        const ct::MatrixXcd bp_aug = aug.get_beta_path().dense();
        ASSERT_EQ(bp_native.rows(), bp_aug.rows());
        const Eigen::Index ncol = std::min(bp_native.cols(), bp_aug.cols());
        ASSERT_GE(ncol, 3);
        const double max_diff =
            (bp_native.leftCols(ncol) - bp_aug.leftCols(ncol))
                .cwiseAbs().maxCoeff();
        EXPECT_LT(max_diff, 1e-10)
            << "native vs augmented EN path diverges at lambda2 = "
            << lambda2;
    }
}

/** @brief With a penalty the elastic nets draw no copy: with an exact copy in the group of an active variable, four
 *  solvers follow the same path under every tie seed. */
TEST_F(AugWrapperTest, TheElasticNetsDrawNoExactCopy) {
    X_.col(1) = X_.col(0);
    X_.col(2) = std::polar(1.0, 0.7) * X_.col(0);
    y_ = X_.col(0) + X_.col(1) + X_.col(2) + 0.5 * y_;

    const auto run = [&](auto&& solver) {
        solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);
        return solver.get_actions();
    };
    const auto all = [&](long long seed) {
        const CTSolverOptions options{.normalize = false, .intercept = false, .tie_seed = seed, .lambda2 = 0.5};
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        return std::vector{run(lars::CTSolverENET(Xm, Dm, ym, options)),
                           run(lars::CTSolverENETAug(Xm, Dm, ym, options)),
                           run(lars::CTSolverIENET(Xm, Dm, ym, groups_, options)),
                           run(lars::CTSolverIENETAug(Xm, Dm, ym, groups_, options))};
    };
    const auto reference = all(0);
    for (long long seed = 1; seed <= 16; ++seed) { EXPECT_EQ(all(seed), reference) << "tie seed " << seed; }
}

/** @brief At lambda2 = 0 no row is appended, so both wrappers follow the path of CT-LARS on the data. */
TEST_F(AugWrapperTest, AtLambda2ZeroTheWrappersFollowCTLARS) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    lars::CTSolverLARS lars_path(Xm, Dm, ym, {.normalize = false, .intercept = false});
    lars_path.execute_step(/*T_stop=*/0, /*early_stop=*/false);
    const ct::MatrixXcd bp_lars = lars_path.get_beta_path().dense();

    {
        auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
        lars::CTSolverENETAug aug(Xm2, Dm2, ym2, {.normalize = false, .intercept = false, .lambda2 = 0.0});
        aug.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        EXPECT_EQ(aug.get_actions(), lars_path.get_actions());
        EXPECT_TRUE(aug.get_beta_path().dense().isApprox(bp_lars, 1e-12));
    }
    {
        auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
        lars::CTSolverIENETAug aug(Xm2, Dm2, ym2, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.0});
        aug.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        EXPECT_EQ(aug.get_actions(), lars_path.get_actions());
        EXPECT_TRUE(aug.get_beta_path().dense().isApprox(bp_lars, 1e-12));
    }
}

/** @brief The inner solver of both wrappers is CT-LARS: along the full path every action is an entry. */
TEST_F(AugWrapperTest, TheWrappersNeverDrop) {
    const auto only_entries = [](const ctrex::ctsolvers::ad::CTSolverBase& solver, const char* name) {
        for (const auto& step : solver.get_actions()) {
            for (int a : step) { EXPECT_GT(a, 0) << name << ": a variable left the active set"; }
        }
        EXPECT_GT(solver.get_num_steps(), 0u) << name;
    };
    {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        lars::CTSolverENETAug aug(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = 0.5});
        aug.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        only_entries(aug, "CTENETAug");
    }
    {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        lars::CTSolverIENETAug aug(Xm, Dm, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
        aug.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        only_entries(aug, "CTIENETAug");
    }
}

TEST_F(AugWrapperTest, IENGroupValidationThrows) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();

    // Wrong length
    ct::VectorXi bad_len(p_ - 1);
    bad_len.setZero();
    EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym, bad_len, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);

    // Negative id
    ct::VectorXi bad_neg = groups_;
    bad_neg(0) = -1;
    EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym, bad_neg, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);

    // Non-contiguous ids
    ct::VectorXi bad_gap = groups_;
    bad_gap(0) = 7;
    EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym, bad_gap, {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);

    // Layer contract L % p != 0
    ct::MatrixXcd D_bad = D_.leftCols(num_dummies_ - 1);
    Eigen::Map<ct::MatrixXcd> Dm_bad(D_bad.data(), D_bad.rows(),
                                        D_bad.cols());
    EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm_bad, ym, groups_,
                                        {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);
}

TEST_F(AugWrapperTest, ANaNLambda2AndAMisshapenDesignAreRefused) {
    namespace fpc = ctrex::utils::fp_classify;
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    for (const double bad : {fpc::quiet_nan(), -0.5}) {
        EXPECT_THROW(lars::CTSolverENETAug(Xm, Dm, ym,
            {.normalize = false, .intercept = false, .lambda2 = bad}), std::invalid_argument)
            << "lambda2 = " << bad;
        EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym, groups_,
                                            {.normalize = false, .intercept = false, .lambda2 = bad}),
                     std::invalid_argument) << "lambda2 = " << bad;
    }

    // y with one entry too few, D with one row too few
    ct::VectorXcd y_short = y_.head(n_ - 1);
    Eigen::Map<ct::VectorXcd> ym_short(y_short.data(), y_short.size());
    EXPECT_THROW(lars::CTSolverENETAug(Xm, Dm, ym_short,
        {.normalize = false, .intercept = false, .lambda2 = 0.5}), std::invalid_argument);
    EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym_short, groups_,
                                        {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);
    ct::MatrixXcd D_short = D_.topRows(n_ - 1);
    Eigen::Map<ct::MatrixXcd> Dm_short(D_short.data(), D_short.rows(), D_short.cols());
    EXPECT_THROW(lars::CTSolverENETAug(Xm, Dm_short, ym,
        {.normalize = false, .intercept = false, .lambda2 = 0.5}), std::invalid_argument);
    EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm_short, ym, groups_,
                                        {.normalize = false, .intercept = false, .lambda2 = 0.5}),
                 std::invalid_argument);
}

TEST_F(AugWrapperTest, RestoreOnAWrapperChangesNothing) {
    // The wrappers standardize their own copies, never the caller's X and D, so
    // restore() has nothing to write back: no change and no read of empty
    // statistics (an Eigen assertion in Debug, a null read in Release).
    const ct::MatrixXcd X0 = X_, D0 = D_;
    auto same_bits = [](const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
        return std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
    };
    for (double lambda2 : {0.0, 0.5}) {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        lars::CTSolverENETAug enet_aug(Xm, Dm, ym, {.lambda2 = lambda2});
        enet_aug.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        enet_aug.restore();
        EXPECT_TRUE(same_bits(X_, X0)) << "CTENETAug, lambda2 = " << lambda2;
        EXPECT_TRUE(same_bits(D_, D0)) << "CTENETAug, lambda2 = " << lambda2;

        lars::CTSolverIENETAug ienet_aug(Xm, Dm, ym, groups_, {.lambda2 = lambda2});
        ienet_aug.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        ienet_aug.restore();
        EXPECT_TRUE(same_bits(X_, X0)) << "CTIENETAug, lambda2 = " << lambda2;
        EXPECT_TRUE(same_bits(D_, D0)) << "CTIENETAug, lambda2 = " << lambda2;
    }
}

namespace {

/**
 * @brief Problem with two bitwise identical dummies: n = 40 rows, p = 10, L = 10,
 * CN(0, 1) entries (std::mt19937_64(3), portable normals), D.col(1) = D.col(0),
 * y = 3 d_0 + 0.1 CN(0, 1) noise; X and D centered and unit-L2 scaled by the
 * caller, y centered (the solvers are readers). With T_stop = 1 both dummies tie
 * at the first step and prune_tied_dummies() draws the survivor from the tie engine.
 */
struct TiedDummyProblem {
    static constexpr Eigen::Index n = 40, p = 10, L = 10;
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    ct::VectorXi groups;

    TiedDummyProblem() : X(n, p), D(n, L), y(n), groups(p) {
        std::mt19937_64 rng(3u);
        rnd::Normal gauss;
        auto draw = [&]() { return fx::draw_complex(gauss, rng) / std::sqrt(2.0); };
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = 0; j < p; ++j) { X(i, j) = draw(); }
            for (Eigen::Index j = 0; j < L; ++j) { D(i, j) = draw(); }
        }
        D.col(1) = D.col(0);
        y = 3.0 * D.col(0);
        for (Eigen::Index i = 0; i < n; ++i) { y(i) += 0.1 * draw(); }
        auto center_scale = [](ct::MatrixXcd& M) {
            for (Eigen::Index j = 0; j < M.cols(); ++j) {
                M.col(j).array() -= M.col(j).mean();
                M.col(j) /= M.col(j).norm();
            }
        };
        center_scale(X);
        center_scale(D);
        y.array() -= y.mean();
        for (Eigen::Index j = 0; j < p; ++j) { groups(j) = static_cast<int>(j / 5); }
    }
};

/** @brief Runs the first step with T_stop = 1 and returns the tied dummy that survives, p or p + 1. */
std::size_t surviving_dummy(ctrex::ctsolvers::ad::CTSolverBase& solver) {
    const auto p = static_cast<std::size_t>(TiedDummyProblem::p);
    solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
    const auto& act = solver.get_actives();
    const bool d0 = std::find(act.begin(), act.end(), p) != act.end();
    const bool d1 = std::find(act.begin(), act.end(), p + 1) != act.end();
    EXPECT_NE(d0, d1) << "exactly one of the tied dummies survives";
    return d0 ? p : p + 1;
}

} // namespace

TEST(TieSeedDispatch, AugmentedWrappersForwardThroughBasePointer) {
    // set_tie_seed() through a CTSolverBase pointer and the tie seed of the options must reach the inner
    // solver's engine and give the pruned dummy tie the outcome of the call on the concrete type; across
    // seeds both dummies survive at times.
    using ctrex::ctsolvers::ad::CTSolverBase;
    TiedDummyProblem pb;
    const auto p = static_cast<std::size_t>(TiedDummyProblem::p);
    Eigen::Map<ct::MatrixXcd> Xm(pb.X.data(), pb.X.rows(), pb.X.cols());
    Eigen::Map<ct::MatrixXcd> Dm(pb.D.data(), pb.D.rows(), pb.D.cols());
    Eigen::Map<ct::VectorXcd> ym(pb.y.data(), pb.y.size());
    const CTSolverOptions reader{.normalize = false, .intercept = false, .lambda2 = 0.5};

    std::vector<std::size_t> seen_enet, seen_ienet;
    for (std::uint32_t seed = 0; seed < 16; ++seed) {
        CTSolverOptions seeded = reader;
        seeded.tie_seed = static_cast<long long>(seed);

        lars::CTSolverENETAug concrete(Xm, Dm, ym, reader);
        concrete.set_tie_seed(seed);
        const std::size_t k = surviving_dummy(concrete);
        std::unique_ptr<CTSolverBase> base = std::make_unique<lars::CTSolverENETAug>(Xm, Dm, ym, reader);
        base->set_tie_seed(seed);
        EXPECT_EQ(surviving_dummy(*base), k) << "CTENETAug through the base pointer, seed " << seed;
        lars::CTSolverENETAug constructed(Xm, Dm, ym, seeded);
        EXPECT_EQ(surviving_dummy(constructed), k) << "CTENETAug through the options, seed " << seed;
        seen_enet.push_back(k);

        lars::CTSolverIENETAug concrete_g(Xm, Dm, ym, pb.groups, reader);
        concrete_g.set_tie_seed(seed);
        const std::size_t kg = surviving_dummy(concrete_g);
        std::unique_ptr<CTSolverBase> base_g =
            std::make_unique<lars::CTSolverIENETAug>(Xm, Dm, ym, pb.groups, reader);
        base_g->set_tie_seed(seed);
        EXPECT_EQ(surviving_dummy(*base_g), kg) << "CTIENETAug through the base pointer, seed " << seed;
        lars::CTSolverIENETAug constructed_g(Xm, Dm, ym, pb.groups, seeded);
        EXPECT_EQ(surviving_dummy(constructed_g), kg) << "CTIENETAug through the options, seed " << seed;
        seen_ienet.push_back(kg);
    }
    for (const auto* seen : {&seen_enet, &seen_ienet}) {
        EXPECT_NE(std::find(seen->begin(), seen->end(), p), seen->end()) << "the seed must decide the tie";
        EXPECT_NE(std::find(seen->begin(), seen->end(), p + 1), seen->end()) << "the seed must decide the tie";
    }
}

/** @brief The tie seed of the options is 0 by default, so two solvers built alike hold the same tie engine. A
 *  seed below 0 seeds each engine from std::random_device. */
TEST(TieSeedDispatch, TheDefaultTieSeedIsFixed) {
    TiedDummyProblem pb;
    Eigen::Map<ct::MatrixXcd> Xm(pb.X.data(), pb.X.rows(), pb.X.cols());
    Eigen::Map<ct::MatrixXcd> Dm(pb.D.data(), pb.D.rows(), pb.D.cols());
    Eigen::Map<ct::VectorXcd> ym(pb.y.data(), pb.y.size());

    const CTSolverOptions reader{.normalize = false, .intercept = false};
    EXPECT_EQ(reader.tie_seed, 0);
    lars::CTSolverLARS a(Xm, Dm, ym, reader);
    lars::CTSolverLARS b(Xm, Dm, ym, reader);
    EXPECT_TRUE(a.get_rng() == b.get_rng());

    CTSolverOptions entropy = reader;
    entropy.tie_seed = -1;
    lars::CTSolverLARS c(Xm, Dm, ym, entropy);
    lars::CTSolverLARS d(Xm, Dm, ym, entropy);
    EXPECT_FALSE(c.get_rng() == d.get_rng());  // equal with probability 2^-32
}

/** @brief A tie seed of the options below 2^32 gives the engine of set_tie_seed() with that number, also from
 *  2^31 on. */
TEST(TieSeedDispatch, ATieSeedOfTheOptionsGivesTheEngineOfTheSetter) {
    TiedDummyProblem pb;
    Eigen::Map<ct::MatrixXcd> Xm(pb.X.data(), pb.X.rows(), pb.X.cols());
    Eigen::Map<ct::MatrixXcd> Dm(pb.D.data(), pb.D.rows(), pb.D.cols());
    Eigen::Map<ct::VectorXcd> ym(pb.y.data(), pb.y.size());

    const CTSolverOptions reader{.normalize = false, .intercept = false};
    for (const std::uint32_t seed : {7u, 2147483648u, 3000000000u}) {
        CTSolverOptions seeded = reader;
        seeded.tie_seed = static_cast<long long>(seed);
        lars::CTSolverLARS by_options(Xm, Dm, ym, seeded);
        lars::CTSolverLARS by_setter(Xm, Dm, ym, reader);
        by_setter.set_tie_seed(seed);
        EXPECT_TRUE(by_options.get_rng() == by_setter.get_rng()) << "seed " << seed;
        EXPECT_TRUE(by_options.get_rng() == std::mt19937(seed)) << "seed " << seed;
    }
}

/** @brief The inner solver of a wrapper breaks the ties, and it takes the tie seed of the options: with the
 *  default every build decides the two tied dummies alike, with a seed below 0 both survive at times. */
TEST(TieSeedDispatch, TheInnerSolverOfAWrapperTakesTheTieSeedOfTheOptions) {
    TiedDummyProblem pb;
    Eigen::Map<ct::MatrixXcd> Xm(pb.X.data(), pb.X.rows(), pb.X.cols());
    Eigen::Map<ct::MatrixXcd> Dm(pb.D.data(), pb.D.rows(), pb.D.cols());
    Eigen::Map<ct::VectorXcd> ym(pb.y.data(), pb.y.size());
    const CTSolverOptions fixed{.normalize = false, .intercept = false, .lambda2 = 0.5};
    CTSolverOptions entropy = fixed;
    entropy.tie_seed = -1;

    std::set<std::size_t> enet_fixed, enet_entropy, ienet_fixed, ienet_entropy;
    for (int build = 0; build < 32; ++build) {
        lars::CTSolverENETAug by_default(Xm, Dm, ym, fixed);
        enet_fixed.insert(surviving_dummy(by_default));
        lars::CTSolverENETAug by_entropy(Xm, Dm, ym, entropy);
        enet_entropy.insert(surviving_dummy(by_entropy));

        lars::CTSolverIENETAug by_default_g(Xm, Dm, ym, pb.groups, fixed);
        ienet_fixed.insert(surviving_dummy(by_default_g));
        lars::CTSolverIENETAug by_entropy_g(Xm, Dm, ym, pb.groups, entropy);
        ienet_entropy.insert(surviving_dummy(by_entropy_g));
    }
    EXPECT_EQ(enet_fixed.size(), 1u);
    EXPECT_EQ(ienet_fixed.size(), 1u);
    // One survivor in all 32 builds has probability 2^-31
    EXPECT_EQ(enet_entropy.size(), 2u);
    EXPECT_EQ(ienet_entropy.size(), 2u);
}

TEST(ToleranceDispatch, AugmentedWrappersForwardThroughBasePointer) {
    // A tolerance above every correlation modulus / 100 stops a path before its
    // first step; it must reach the inner solver through a CTSolverBase
    // pointer and on the concrete type. A refused tolerance changes nothing.
    using ctrex::ctsolvers::ad::CTSolverBase;
    TiedDummyProblem pb;
    Eigen::Map<ct::MatrixXcd> Xm(pb.X.data(), pb.X.rows(), pb.X.cols());
    Eigen::Map<ct::MatrixXcd> Dm(pb.D.data(), pb.D.rows(), pb.D.cols());
    Eigen::Map<ct::VectorXcd> ym(pb.y.data(), pb.y.size());
    const double stop_all = 1e6;

    for (double lambda2 : {0.0, 0.5}) {
        std::vector<std::unique_ptr<CTSolverBase>> solvers;
        solvers.push_back(std::make_unique<lars::CTSolverENETAug>(
            Xm, Dm, ym, CTSolverOptions{.normalize = false, .intercept = false, .lambda2 = lambda2}));
        solvers.push_back(
            std::make_unique<lars::CTSolverIENETAug>(Xm, Dm, ym, pb.groups,
                CTSolverOptions{.normalize = false, .intercept = false, .lambda2 = lambda2}));
        for (auto& solver : solvers) {
            solver->set_tolerance(stop_all);
            EXPECT_THROW(solver->set_tolerance(-1.0), std::invalid_argument);
            solver->execute_step(/*T_stop=*/1, /*early_stop=*/true);
            EXPECT_EQ(solver->get_num_steps(), 0u)
                << solver->solver_type_to_string() << ", lambda2 = " << lambda2
                << ": the inner solver did not take the tolerance";
        }

        lars::CTSolverENETAug concrete(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = lambda2});
        concrete.set_tolerance(stop_all);
        concrete.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        EXPECT_EQ(concrete.get_num_steps(), 0u) << "CTENETAug on the concrete type, lambda2 = " << lambda2;
        lars::CTSolverIENETAug concrete_g(Xm, Dm, ym, pb.groups,
                                          {.normalize = false, .intercept = false, .lambda2 = lambda2});
        concrete_g.set_tolerance(stop_all);
        concrete_g.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        EXPECT_EQ(concrete_g.get_num_steps(), 0u) << "CTIENETAug on the concrete type, lambda2 = " << lambda2;
    }
}

TEST_F(AugWrapperTest, IENSmokeAndDiagnosticsSync) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    lars::CTSolverIENETAug aug(Xm, Dm, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
    aug.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    EXPECT_EQ(aug.get_num_active_dummies(), 2u);
    EXPECT_GT(aug.get_num_steps(), 0u);
    EXPECT_EQ(aug.get_rss().size(), aug.get_num_steps() + 1);
    EXPECT_EQ(aug.get_dof().size(), aug.get_num_steps() + 1);
    EXPECT_EQ(aug.get_actions().size(), aug.get_num_steps());

    // Active set reconstructable from the synced actions
    std::vector<std::size_t> active;
    for (const auto& step : aug.get_actions()) {
        for (int a : step) {
            if (a > 0) {
                active.push_back(static_cast<std::size_t>(a - 1));
            } else if (a < 0) {
                auto it = std::find(active.begin(), active.end(),
                                    static_cast<std::size_t>(-a - 1));
                if (it != active.end()) { active.erase(it); }
            }
        }
    }
    EXPECT_EQ(active, aug.get_actives());
}

TEST_F(AugWrapperTest, WrapperSerializationContinuesIdentically) {
    {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        lars::CTSolverENETAug cold(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = 0.5});
        cold.execute_step(/*T_stop=*/3, /*early_stop=*/true);

        auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
        lars::CTSolverENETAug warm(Xm2, Dm2, ym2, {.normalize = false, .intercept = false, .lambda2 = 0.5});
        warm.execute_step(/*T_stop=*/1, /*early_stop=*/true);

        const std::string path = ::testing::TempDir() + "ctenet_aug_checkpoint.bin";
        warm.save(path);

        auto Xm3 = map_X(); auto Dm3 = map_D();
        auto loaded = lars::CTSolverENETAug::load(path, Xm3, Dm3);
        loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);

        EXPECT_EQ(loaded.get_num_steps(), cold.get_num_steps());
        EXPECT_EQ(loaded.get_actives(), cold.get_actives());
        EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(
            cold.get_beta_path().dense(), 1e-12));
    }

    // IEN wrapper round trip
    {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        lars::CTSolverIENETAug cold(Xm, Dm, ym, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
        cold.execute_step(/*T_stop=*/3, /*early_stop=*/true);

        auto Xm2 = map_X(); auto Dm2 = map_D(); auto ym2 = map_y();
        lars::CTSolverIENETAug warm(Xm2, Dm2, ym2, groups_, {.normalize = false, .intercept = false, .lambda2 = 0.5});
        warm.execute_step(/*T_stop=*/1, /*early_stop=*/true);

        const std::string path =
            ::testing::TempDir() + "ctienet_aug_checkpoint.bin";
        warm.save(path);

        auto Xm3 = map_X(); auto Dm3 = map_D();
        auto loaded = lars::CTSolverIENETAug::load(path, Xm3, Dm3);
        loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);

        EXPECT_EQ(loaded.get_num_steps(), cold.get_num_steps());
        EXPECT_EQ(loaded.get_actives(), cold.get_actives());
        EXPECT_EQ(loaded.get_groups(), cold.get_groups());
        EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(
            cold.get_beta_path().dense(), 1e-12));
    }
}

} /* End of namespace ctrex::test::ctsolvers::ad::aug_wrappers */
