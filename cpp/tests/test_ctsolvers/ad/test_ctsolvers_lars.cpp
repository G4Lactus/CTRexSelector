#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"

namespace datagen = ctrex::utils::datageneration::datagen;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctsolvers::ad::lars {

// Inside the test namespace, which has the same name and would hide an alias outside it
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;

/**
 * @brief Fixture: standardized complex regression problem with appended
 * CN(0,1) dummies. Data is pre-standardized (z-scored columns, centered y) and the
 * solver runs as a reader, so the beta path lives in the SAME
 * coordinates as X/D/y — making path invariants directly checkable.
 */
class CTSolverLARSTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 30;
    static constexpr Eigen::Index num_dummies_ = 30;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    std::vector<std::size_t> support_;

    void SetUp() override {
        datagen::SyntheticDataConfig config;
        config.n_actives = 3;
        config.snr = 10.0;  // strong signal so support enters first
        auto data = datagen::generate_data(n_, p_, 42, config);

        X_ = data.X;
        y_ = data.y;
        support_ = data.support;

        D_.resize(n_, num_dummies_);
        dummygen::generate_dummies(D_, n_, num_dummies_, 4711);

        // Pre-standardize: center and scale X and D, center y
        scaler::ZScoreScaler().fit_transform_inplace(X_);
        scaler::ZScoreScaler().fit_transform_inplace(D_);
        scaler::center_y_inplace(y_);
    }

    lars::CTSolverLARS make_solver() {
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverLARS(Xm, Dm, ym, {.normalize = false, .intercept = false});
    }

    /** @brief Active unified indices after the first `steps` actions. */
    std::vector<std::size_t> actives_up_to(
        const std::vector<std::vector<int>>& actions, std::size_t steps) const {
        std::vector<std::size_t> active;
        for (std::size_t s = 0; s < steps && s < actions.size(); ++s) {
            for (int a : actions[s]) {
                if (a > 0) active.push_back(static_cast<std::size_t>(a - 1));
            }
        }
        return active;
    }
};

TEST_F(CTSolverLARSTest, TerminatesAfterTStopDummies) {
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    EXPECT_EQ(solver.get_num_active_dummies(), 1u);
    EXPECT_GT(solver.get_num_steps(), 0u);

    // The strong true support should be found before the first dummy enters
    const auto active_predictors = solver.get_active_predictor_indices();
    for (auto idx : support_) {
        EXPECT_TRUE(std::find(active_predictors.begin(), active_predictors.end(),
                              idx) != active_predictors.end())
            << "true support index " << idx << " missing from active set";
    }
}

TEST_F(CTSolverLARSTest, EquiCorrelationInvariantHolds) {
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    const auto beta_path = solver.get_beta_path().dense();
    const auto& actions = solver.get_actions();
    const auto& lambda = solver.get_lambda();

    ct::MatrixXcd Z(n_, p_ + num_dummies_);
    Z << X_, D_;

    ASSERT_GE(beta_path.cols(), 2);
    for (Eigen::Index k = 1; k < beta_path.cols(); ++k) {
        const ct::VectorXcd r = y_ - Z * beta_path.col(k);
        const ct::VectorXcd c = Z.adjoint() * r;

        const auto active =
            actives_up_to(actions, static_cast<std::size_t>(k));
        ASSERT_FALSE(active.empty());

        // All active correlation moduli are equal...
        const double c_active0 = std::abs(c(static_cast<Eigen::Index>(active[0])));
        for (auto j : active) {
            EXPECT_NEAR(std::abs(c(static_cast<Eigen::Index>(j))), c_active0,
                        1e-8 * std::max(1.0, c_active0))
                << "step " << k << ", active var " << j;
        }
        // ... and dominate every inactive modulus
        for (Eigen::Index j = 0; j < c.size(); ++j) {
            if (std::find(active.begin(), active.end(),
                          static_cast<std::size_t>(j)) == active.end()) {
                EXPECT_LE(std::abs(c(j)), c_active0 + 1e-6)
                    << "step " << k << ", inactive var " << j;
            }
        }
    }

    // lambda_ records the max correlation modulus entering each step,
    // and is non-increasing along the path
    for (std::size_t s = 1; s < lambda.size(); ++s) {
        EXPECT_LE(lambda[s], lambda[s - 1] + 1e-10);
    }
}

TEST_F(CTSolverLARSTest, RssDecreasesAndR2Increases) {
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    const auto& rss = solver.get_rss();
    const auto& r2 = solver.get_r2();
    ASSERT_GT(rss.size(), 2u);
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LT(rss[k], rss[k - 1]);
        EXPECT_GT(r2[k], r2[k - 1]);
    }
    EXPECT_NEAR(r2.front(), 0.0, 1e-12);
    EXPECT_LE(r2.back(), 1.0 + 1e-12);
}

TEST_F(CTSolverLARSTest, WarmStartMatchesColdStart) {
    // Warm: T_stop=1, then continue to T_stop=3
    auto warm = make_solver();
    warm.execute_step(1, true);
    const auto steps_after_first = warm.get_num_steps();
    warm.execute_step(3, true);
    EXPECT_GE(warm.get_num_steps(), steps_after_first);

    // Cold: directly T_stop=3
    auto cold = make_solver();
    cold.execute_step(3, true);

    EXPECT_EQ(warm.get_num_steps(), cold.get_num_steps());
    EXPECT_EQ(warm.get_actives(), cold.get_actives());
    EXPECT_TRUE(warm.get_beta_path().dense().isApprox(cold.get_beta_path().dense(), 1e-10));
    EXPECT_EQ(warm.get_num_active_dummies(), 3u);
}

TEST_F(CTSolverLARSTest, FullPathReachesLeastSquares) {
    // Without dummies-based stopping, on n > p_total data the path ends at
    // the least-squares fit of [X D]
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);

    ct::MatrixXcd Z(n_, p_ + num_dummies_);
    Z << X_, D_;
    const ct::VectorXcd beta_ls =
        (Z.adjoint() * Z).ldlt().solve(Z.adjoint() * y_);
    const double rss_ls = (y_ - Z * beta_ls).squaredNorm();

    EXPECT_NEAR(solver.get_rss().back(), rss_ls,
                1e-6 * std::max(1.0, rss_ls));
}

TEST_F(CTSolverLARSTest, SerializationRoundTripContinuesIdentically) {
    const std::string path = ::testing::TempDir() + "ctlars_checkpoint.bin";

    auto solver = make_solver();
    solver.execute_step(1, true);
    solver.save(path);

    // Continue the original
    solver.execute_step(3, true);

    // Load the checkpoint into fresh maps and continue equally
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTSolverLARS::load(path, Xm, Dm);
    loaded.execute_step(3, true);

    EXPECT_EQ(loaded.get_num_steps(), solver.get_num_steps());
    EXPECT_EQ(loaded.get_actives(), solver.get_actives());
    EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(solver.get_beta_path().dense(), 1e-12));
}

TEST_F(CTSolverLARSTest, GettersAreConsistent) {
    auto solver = make_solver();
    solver.execute_step(2, true);

    // Beta path last column equals get_beta()
    const auto path_dense = solver.get_beta_path().dense();
    EXPECT_TRUE(solver.get_beta().isApprox(path_dense.col(path_dense.cols() - 1)));

    // Actives split into predictors + dummies
    const auto predictors = solver.get_active_predictor_indices();
    const auto dummies = solver.get_active_dummy_indices();
    EXPECT_EQ(predictors.size() + dummies.size(), solver.get_num_actives());
    EXPECT_EQ(dummies.size(), solver.get_num_active_dummies());
    for (auto j : dummies) { EXPECT_GE(j, solver.get_dummy_start_index()); }

    // Path bookkeeping lengths agree (steps + 1 entries)
    EXPECT_EQ(solver.get_rss().size(), solver.get_num_steps() + 1);
    EXPECT_EQ(solver.get_r2().size(), solver.get_num_steps() + 1);
    EXPECT_EQ(solver.get_beta_path().steps.size(),
              solver.get_num_steps() + 1);
    EXPECT_EQ(solver.get_lambda().size(), solver.get_num_steps());

    // No intercept configured
    EXPECT_EQ(solver.get_intercept(), ct::Scalar(0.0, 0.0));
}

// ============================================================================
// Argument checks
// ============================================================================

namespace {

namespace fpc = ctrex::utils::fp_classify;

/** @brief CT-LARS probe exposing the numerical tolerance. */
class ToleranceProbe : public lars::CTSolverLARS {
public:
    using lars::CTSolverLARS::CTSolverLARS;

    /** @brief Returns the numerical tolerance in use. */
    double tolerance() const noexcept { return eps_; }
};

/** @brief Returns whether two complex matrices hold the same bits (NaN entries included). */
bool same_bits(const ct::MatrixXcd& A, const ct::MatrixXcd& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(ct::Scalar)) == 0;
}

} // namespace

TEST_F(CTSolverLARSTest, ToleranceAndKahanIntervalAreChecked) {
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
    ToleranceProbe solver(Xm, Dm, ym, {.normalize = false, .intercept = false});

    const double tol = solver.tolerance();
    const double inf = std::numeric_limits<double>::infinity();
    for (const double bad : {0.0, -1e-6, fpc::quiet_nan(), inf, -inf}) {
        EXPECT_THROW(solver.set_tolerance(bad), std::invalid_argument) << "tol = " << bad;
        EXPECT_EQ(solver.tolerance(), tol) << "a refused tolerance must change nothing (tol = " << bad << ")";
    }
    solver.set_tolerance(1e-9);
    EXPECT_EQ(solver.tolerance(), 1e-9);

    const std::size_t interval = solver.get_kahan_refresh_interval();
    EXPECT_THROW(solver.set_kahan_refresh_interval(0), std::invalid_argument);
    EXPECT_EQ(solver.get_kahan_refresh_interval(), interval) << "a refused interval must change nothing";
    solver.set_kahan_refresh_interval(7);
    EXPECT_EQ(solver.get_kahan_refresh_interval(), 7u);
}

TEST_F(CTSolverLARSTest, AnEmptyDesignAndANonFiniteEntryOfAWriterAreRefused) {
    namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

    // X without columns (n x 0) and without rows (0 x p): every solver type refuses
    {
        ct::MatrixXcd none(n_, 0), D = D_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(none.data(), n_, 0), Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());
        const ct::VectorXi no_groups(0);
        EXPECT_THROW(lars::CTSolverLARS(Xm, Dm, ym), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverENET(Xm, Dm, ym, {.lambda2 = 0.5}), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, no_groups, {.lambda2 = 0.5}), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverENETAug(Xm, Dm, ym, {.lambda2 = 0.5}), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym, no_groups, {.lambda2 = 0.5}), std::invalid_argument);
        EXPECT_THROW(omp::CTSolverOMP(Xm, Dm, ym), std::invalid_argument);

        ct::MatrixXcd X0(0, p_), D0(0, num_dummies_);
        ct::VectorXcd y0(0);
        Eigen::Map<ct::MatrixXcd> X0m(X0.data(), 0, p_), D0m(D0.data(), 0, num_dummies_);
        Eigen::Map<ct::VectorXcd> y0m(y0.data(), 0);
        EXPECT_THROW(lars::CTSolverLARS(X0m, D0m, y0m, {.normalize = false, .intercept = false}),
                     std::invalid_argument);
    }

    // A NaN in the imaginary part only of X(5, 2): every writer (the default flags)
    // refuses before it writes; a reader (both flags off) writes nothing and accepts
    {
        ct::MatrixXcd X = X_, D = D_;
        ct::VectorXcd y = y_;
        X(5, 2) = ct::Scalar(X(5, 2).real(), fpc::quiet_nan());
        const ct::MatrixXcd X0 = X, D0 = D;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());
        const ct::VectorXi groups = ct::VectorXi::Zero(p_);
        try {
            lars::CTSolverLARS solver(Xm, Dm, ym);
            ADD_FAILURE() << "CTLARS writer accepted a non-finite X";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("X(5, 2)"), std::string::npos) << e.what();
        }
        EXPECT_THROW(lars::CTSolverENET(Xm, Dm, ym, {.lambda2 = 0.5}), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, groups, {.lambda2 = 0.5}), std::invalid_argument);
        EXPECT_THROW(omp::CTSolverOMP(Xm, Dm, ym), std::invalid_argument);
        EXPECT_TRUE(same_bits(X, X0)) << "a refused writer wrote X";
        EXPECT_TRUE(same_bits(D, D0)) << "a refused writer wrote D";
        EXPECT_NO_THROW(lars::CTSolverLARS(Xm, Dm, ym, {.normalize = false, .intercept = false}));
    }

    // An infinite real part of D(0, 1): refused as well, X and D untouched
    {
        ct::MatrixXcd X = X_, D = D_;
        ct::VectorXcd y = y_;
        D(0, 1) = ct::Scalar(std::numeric_limits<double>::infinity(), D(0, 1).imag());
        const ct::MatrixXcd X0 = X, D0 = D;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());
        try {
            lars::CTSolverLARS solver(Xm, Dm, ym);
            ADD_FAILURE() << "CTLARS writer accepted a non-finite D";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("D(0, 1)"), std::string::npos) << e.what();
        }
        EXPECT_TRUE(same_bits(X, X0)) << "a refused writer wrote X";
        EXPECT_TRUE(same_bits(D, D0)) << "a refused writer wrote D";
    }
}

TEST_F(CTSolverLARSTest, RestoreIsIdempotentAndOnlyTheWriterWritesBack) {
    // Raw design: the fixture's standardized X and D, scaled by 2.5 and
    // shifted by (1 + i), so that standardizing them moves every entry.
    const ct::MatrixXcd X_raw = (2.5 * X_.array() + ct::Scalar(1.0, 1.0)).matrix();
    const ct::MatrixXcd D_raw = (2.5 * D_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd X = X_raw, D = D_raw;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
    Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());

    // The writer restores once; a second restore() changes nothing, bit for bit
    {
        lars::CTSolverLARS writer(Xm, Dm, ym);
        writer.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        ASSERT_FALSE(same_bits(X, X_raw)) << "the writer must have standardized X in place";
        writer.restore();
        EXPECT_TRUE(X.isApprox(X_raw, 1e-12));
        EXPECT_TRUE(D.isApprox(D_raw, 1e-12));
        const ct::MatrixXcd X_once = X, D_once = D;
        writer.restore();
        EXPECT_TRUE(same_bits(X, X_once)) << "a second restore() moved X";
        EXPECT_TRUE(same_bits(D, D_once)) << "a second restore() moved D";
    }

    // A moved-from writer and a loaded writer write nothing back; the moved-to writer restores once
    X = X_raw;
    D = D_raw;
    {
        lars::CTSolverLARS writer(Xm, Dm, ym);
        const std::string path = ::testing::TempDir() + "ctlars_restore_writer.bin";
        writer.save(path);
        lars::CTSolverLARS owner(std::move(writer));
        const ct::MatrixXcd X_standardized = X, D_standardized = D;

        writer.restore();
        EXPECT_TRUE(same_bits(X, X_standardized)) << "a moved-from writer wrote back";
        auto loaded = lars::CTSolverLARS::load(path, Xm, Dm);
        loaded.restore();
        EXPECT_TRUE(same_bits(X, X_standardized)) << "a loaded writer wrote back";
        EXPECT_TRUE(same_bits(D, D_standardized)) << "a loaded writer wrote back";

        owner.restore();
        EXPECT_TRUE(X.isApprox(X_raw, 1e-12));
        EXPECT_TRUE(D.isApprox(D_raw, 1e-12));
    }

    // A reader writes nothing back
    X = X_raw;
    D = D_raw;
    {
        lars::CTSolverLARS reader(Xm, Dm, ym, {.normalize = false, .intercept = false});
        reader.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        reader.restore();
        EXPECT_TRUE(same_bits(X, X_raw)) << "a reader wrote X";
        EXPECT_TRUE(same_bits(D, D_raw)) << "a reader wrote D";
    }
}

TEST_F(CTSolverLARSTest, ReconnectRefusesAnotherNumberOfRows) {
    // The saved response fixes n = 100: maps of n - 1 rows are refused by
    // reconnect() and by the static load, and the refusal changes nothing.
    auto reader = make_solver();
    reader.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    auto twin = make_solver();
    twin.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    ct::MatrixXcd X_short = X_.topRows(n_ - 1), D_short = D_.topRows(n_ - 1);
    Eigen::Map<ct::MatrixXcd> Xm_short(X_short.data(), X_short.rows(), X_short.cols());
    Eigen::Map<ct::MatrixXcd> Dm_short(D_short.data(), D_short.rows(), D_short.cols());
    EXPECT_THROW(reader.reconnect(Xm_short, Dm_short), std::invalid_argument);

    const std::string path = ::testing::TempDir() + "ctlars_reconnect_rows.bin";
    reader.save(path);
    EXPECT_THROW(lars::CTSolverLARS::load(path, Xm_short, Dm_short), std::invalid_argument);

    // The refused reconnect kept the views on the own data
    reader.execute_step(/*T_stop=*/4, /*early_stop=*/true);
    twin.execute_step(/*T_stop=*/4, /*early_stop=*/true);
    EXPECT_EQ(reader.get_actions(), twin.get_actions());
    EXPECT_TRUE(reader.get_beta_path().dense() == twin.get_beta_path().dense());
}

TEST_F(CTSolverLARSTest, ANegativeStepOtherThanMinusOneIsRefused) {
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_TRUE(solver.get_beta(-1) == solver.get_beta(static_cast<int>(solver.get_num_steps())));
    for (const int bad : {-2, -5, std::numeric_limits<int>::min()}) {
        EXPECT_THROW(solver.get_beta(bad), std::out_of_range) << "step = " << bad;
    }

    // CT-ENET's own get_beta() and a wrapper, which hands the step to its inner solver
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
    lars::CTSolverENET enet(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = 0.5});
    enet.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_NO_THROW(enet.get_beta(-1));
    EXPECT_THROW(enet.get_beta(-2), std::out_of_range);
    lars::CTSolverENETAug aug(Xm, Dm, ym, {.normalize = false, .intercept = false, .lambda2 = 0.5});
    aug.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_NO_THROW(aug.get_beta(-1));
    EXPECT_THROW(aug.get_beta(-2), std::out_of_range);
}

// ============================================================================
// Eigen's process-wide thread count — live only when Eigen manages its own
// products: with EIGEN_USE_BLAS (or without OpenMP) Eigen stubs
// setNbThreads()/nbThreads() to a no-op returning 1, so the tests are compiled
// out there and probe the count at runtime otherwise.
// ============================================================================

#ifndef EIGEN_USE_BLAS

namespace {

/** @brief Eigen thread count no solver path sets on its own (restored afterwards). */
constexpr int sentinel_threads = 2;

/** @brief Pins Eigen's thread count to the sentinel for its scope. */
struct EigenSentinelScope {
    int previous;
    EigenSentinelScope() : previous(Eigen::nbThreads()) { Eigen::setNbThreads(sentinel_threads); }
    ~EigenSentinelScope() { Eigen::setNbThreads(previous); }
};

/** @brief Returns whether Eigen's thread count is live in this build (it is stubbed without OpenMP). */
bool eigen_thread_count_is_live() {
    const int previous = Eigen::nbThreads();
    Eigen::setNbThreads(sentinel_threads);
    const bool live = (Eigen::nbThreads() == sentinel_threads);
    Eigen::setNbThreads(previous);
    return live;
}

/**
 * @brief CT-LARS probe recording Eigen's thread count at its first candidate
 * search, i.e. inside the step's guard. Inside an active team it then waits at
 * a barrier, so every member reads while all guards of the team are alive and
 * none has restored yet.
 */
class EigenThreadProbe : public lars::CTSolverLARS {
public:
    using lars::CTSolverLARS::CTSolverLARS;

    /** @brief Returns Eigen's thread count seen at the first candidate search (0 before it). */
    int observed_threads() const noexcept { return observed_; }

protected:
    std::pair<double, std::vector<std::size_t>> find_tied_max_correlations() const override {
        if (observed_ == 0) {
            observed_ = Eigen::nbThreads();
            if (omp_in_parallel() != 0) {
                #pragma omp barrier
            }
        }
        return lars::CTSolverLARS::find_tied_max_correlations();
    }

private:
    mutable int observed_{0};
};

} // namespace

TEST_F(CTSolverLARSTest, EigenGuardSetsOneThreadForAStepAndRestores) {
    if (!eigen_thread_count_is_live()) {
        GTEST_SKIP() << "Eigen's thread count is inert in this build (no OpenMP).";
    }
    EigenSentinelScope sentinel;

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
    EigenThreadProbe probe(Xm, Dm, ym, {.normalize = false, .intercept = false});
    probe.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    EXPECT_EQ(probe.observed_threads(), 1) << "outside a region the guard runs the step on one Eigen thread";
    EXPECT_EQ(Eigen::nbThreads(), sentinel_threads) << "the guard must restore the count after the step";
}

TEST_F(CTSolverLARSTest, EigenGuardIsInertInsideAParallelRegion) {
    if (!eigen_thread_count_is_live()) {
        GTEST_SKIP() << "Eigen's thread count is inert in this build (no OpenMP).";
    }
    EigenSentinelScope sentinel;

    // Each member of a two-thread team runs its own probe (a reader on the
    // shared standardized data) and its own writer of every solver type on a
    // private copy (a writer preprocesses inside the team).
    constexpr int team_size = 2;
    std::array<int, team_size> observed{};
    int team = 0;
    #pragma omp parallel num_threads(team_size)
    {
        const int tid = omp_get_thread_num();
        #pragma omp single
        { team = omp_get_num_threads(); }

        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
        EigenThreadProbe probe(Xm, Dm, ym, {.normalize = false, .intercept = false});
        probe.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        observed[static_cast<std::size_t>(tid)] = probe.observed_threads();

        ct::MatrixXcd Xc = X_, Dc = D_;
        ct::VectorXcd yc = y_;
        Eigen::Map<ct::MatrixXcd> Xw(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<ct::MatrixXcd> Dw(Dc.data(), Dc.rows(), Dc.cols());
        Eigen::Map<ct::VectorXcd> yw(yc.data(), yc.size());
        ct::VectorXi groups = ct::VectorXi::Zero(X_.cols());
        lars::CTSolverENET(Xw, Dw, yw, {.lambda2 = 0.5}).execute_step(1, true);
        lars::CTSolverIENET(Xw, Dw, yw, groups, {.lambda2 = 0.5}).execute_step(1, true);
        lars::CTSolverENETAug(Xw, Dw, yw, {.lambda2 = 0.5}).execute_step(1, true);
        lars::CTSolverIENETAug(Xw, Dw, yw, groups, {.lambda2 = 0.5}).execute_step(1, true);
        ctrex::ctsolvers::ad::linear_model::omp_based::CTSolverOMP(Xw, Dw, yw).execute_step(1, true);
    }
    if (team < team_size) {
        GTEST_SKIP() << "the OpenMP runtime gave a team of " << team << " thread(s).";
    }

    for (int tid = 0; tid < team_size; ++tid) {
        EXPECT_EQ(observed[static_cast<std::size_t>(tid)], sentinel_threads)
            << "thread " << tid << ": a guard inside a team must not write Eigen's thread count";
    }
    EXPECT_EQ(Eigen::nbThreads(), sentinel_threads)
        << "solver steps inside a team changed the calling thread's Eigen thread count";
}

#endif  // EIGEN_USE_BLAS

// ---------------------------------------------------------------------------
// Exact copies: which of them joins is drawn from the tie seed
// ---------------------------------------------------------------------------
struct TieProblem {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
};

/** @brief A response of column 0 and noise. The first @p copies columns after it are column 0 with other phases and
 *  lengths. @p real_valued leaves the signs as the only phases. */
TieProblem tie_problem(Eigen::Index n, Eigen::Index p, Eigen::Index copies, std::uint64_t seed, bool real_valued) {
    std::mt19937_64 gen(seed);
    rnd::Normal normal;
    const auto drawn = [&](Eigen::Index cols) {
        ct::MatrixXcd M(n, cols);
        for (ct::Scalar& entry : M.reshaped()) {
            entry = real_valued ? ct::Scalar(normal(gen), 0.0) : fx::draw_complex(normal, gen);
        }
        return M;
    };
    TieProblem problem{drawn(p), drawn(5), drawn(1).col(0)};
    for (Eigen::Index c = 1; c <= copies; ++c) {
        const double length = 0.5 + 0.01 * static_cast<double>(seed);
        const double angle = static_cast<double>(seed) + static_cast<double>(c);
        problem.X.col(c) = (real_valued ? ct::Scalar(-length, 0.0) : std::polar(length, angle)) * problem.X.col(0);
    }
    problem.y += 3.0 * problem.X.col(0);
    return problem;
}

lars::CTSolverLARS run_ctlars(TieProblem& problem, long long tie_seed,
                              ctrex::ctsolvers::ad::CTSolverScalingMode scaling =
                                  ctrex::ctsolvers::ad::CTSolverScalingMode::L2) {
    Eigen::Map<ct::MatrixXcd> Xm(problem.X.data(), problem.X.rows(), problem.X.cols());
    Eigen::Map<ct::MatrixXcd> Dm(problem.D.data(), problem.D.rows(), problem.D.cols());
    Eigen::Map<ct::VectorXcd> ym(problem.y.data(), problem.y.size());
    lars::CTSolverLARS solver(Xm, Dm, ym, {.scaling_mode = scaling, .tie_seed = tie_seed});
    solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
    return solver;
}

/** @brief Each of three exact copies joins under some tie seed, and the others never become active. This holds for
 *  copies that were rounded to single precision as well, whose correlations differ by more than the tie tolerance. */
TEST(CTSolverLARSTies, EveryExactCopyOfTheJoiningColumnCanBeDrawn) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{150, 10}, {40, 60}}) {
        for (const bool real_valued : {false, true}) {
            for (std::uint64_t set = 1; set <= 40; ++set) {
                std::set<int> picks;
                for (long long seed = 1; seed <= 64; ++seed) {
                    TieProblem problem = tie_problem(n, p, /*copies=*/2, set, real_valued);
                    if (set % 2 == 0) {
                        problem.X = problem.X.cast<std::complex<float>>().cast<ct::Scalar>().eval();
                    }
                    const auto solver = run_ctlars(problem, seed);
                    picks.insert(solver.get_actions().at(0).begin(), solver.get_actions().at(0).end());
                    EXPECT_EQ((solver.get_beta().head(3).array().abs() > 0.0).count(), 1);
                }
                EXPECT_EQ(picks, (std::set<int>{1, 2, 3}))
                    << "n = " << n << ", p = " << p << ", real " << real_valued << ", data set " << set;
            }
        }
    }
}

/** @brief Two columns of coherence 0.5 with the same share in y are tied and no copies. Under ZSCORE the columns have
 *  the squared norm n - 1, so the coherence is not the modulus of their inner product. */
TEST(CTSolverLARSTies, TiedColumnsThatAreNoCopiesAreNotDrawn) {
    constexpr Eigen::Index n = 16;
    TieProblem problem = tie_problem(n, /*p=*/2, /*copies=*/0, /*seed=*/1, /*real_valued=*/false);
    ct::MatrixXcd waves(n, 3);
    for (Eigen::Index j = 0; j < 3; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            waves(i, j) = std::polar(1.0, 2.0 * std::numbers::pi * static_cast<double>((j + 1) * i) / n);
        }
    }
    problem.X = waves.leftCols(2).colwise() + waves.col(2);
    problem.y = waves.col(0) + waves.col(1);
    const auto solver = run_ctlars(problem, /*tie_seed=*/1, ctrex::ctsolvers::ad::CTSolverScalingMode::ZSCORE);
    EXPECT_TRUE(solver.get_rng() == std::mt19937(1u));
}

TEST(CTSolverLARSTies, WithoutAnExactCopyNothingIsDrawn) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{150, 10}, {40, 60}}) {
        for (std::uint64_t set = 1; set <= 20; ++set) {
            TieProblem first = tie_problem(n, p, /*copies=*/0, set, /*real_valued=*/false);
            TieProblem second = first;
            const auto one = run_ctlars(first, /*tie_seed=*/1);
            const auto other = run_ctlars(second, /*tie_seed=*/2);
            EXPECT_TRUE(one.get_rng() == std::mt19937(1u)) << "n = " << n << ", data set " << set;
            EXPECT_EQ(one.get_actions(), other.get_actions());
            EXPECT_TRUE(one.get_beta_path().dense() == other.get_beta_path().dense());
        }
    }
}

} /* End of namespace ctrex::test::ctsolvers::ad::lars */
