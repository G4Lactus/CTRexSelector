#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <ctsolvers/ctsolvers.hpp>

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace datagen = ctrex::cutils::datageneration::datagen;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ctsolvers {

/**
 * @brief Fixture: standardized complex regression problem with appended
 * CN(0,1) dummies. Data is pre-standardized (scale_x + centered y) and the
 * solver runs with normalize = false, so the beta path lives in the SAME
 * coordinates as X/D/y — making path invariants directly checkable.
 */
class CTLARSTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 30;
    static constexpr Eigen::Index num_dummies_ = 30;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;
    std::vector<std::size_t> support_;

    void SetUp() override {
        datagen::SyntheticCCGConfig config;
        config.beta_cardinality = 3;
        config.snr_linear = 10.0;  // strong signal so support enters first
        auto data = datagen::generate_ccg_data(n_, p_, 42, config);

        X_ = data.X;
        y_ = data.y;
        support_ = data.support;

        D_.resize(n_, num_dummies_);
        dg::generate_dummies(D_, n_, num_dummies_, 4711);

        // Pre-standardize: complex scale_x on X and D, center y
        scaler::scale_X_in_place(X_);
        scaler::scale_X_in_place(D_);
        scaler::center_y_in_place(y_);
    }

    lars::CTSolverLARS make_solver() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverLARS(Xm, Dm, ym, /*normalize=*/false,
                                   /*intercept=*/false, /*verbose=*/false);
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

TEST_F(CTLARSTest, TerminatesAfterTStopDummies) {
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

TEST_F(CTLARSTest, EquiCorrelationInvariantHolds) {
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

TEST_F(CTLARSTest, RssDecreasesAndR2Increases) {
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

TEST_F(CTLARSTest, WarmStartMatchesColdStart) {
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

TEST_F(CTLARSTest, FullPathReachesLeastSquares) {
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

TEST_F(CTLARSTest, SerializationRoundTripContinuesIdentically) {
    const std::string path = ::testing::TempDir() + "ctlars_checkpoint.bin";

    auto solver = make_solver();
    solver.execute_step(1, true);
    solver.save(path);

    // Continue the original
    solver.execute_step(3, true);

    // Load the checkpoint into fresh maps and continue equally
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTSolverLARS::load(path, Xm, Dm);
    loaded.execute_step(3, true);

    EXPECT_EQ(loaded.get_num_steps(), solver.get_num_steps());
    EXPECT_EQ(loaded.get_actives(), solver.get_actives());
    EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(solver.get_beta_path().dense(), 1e-12));
}

TEST_F(CTLARSTest, GettersAreConsistent) {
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

namespace fpc = ctrex::cutils::fp_classify;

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

TEST_F(CTLARSTest, ToleranceAndKahanIntervalAreChecked) {
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    ToleranceProbe solver(Xm, Dm, ym, /*normalize=*/false, /*intercept=*/false, /*verbose=*/false);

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

TEST_F(CTLARSTest, AnEmptyDesignAndANonFiniteEntryOfAWriterAreRefused) {
    namespace omp_ns = ctrex::ctsolvers::ad::linear_model::omp_based;

    // X without columns (n x 0) and without rows (0 x p): every solver type refuses
    {
        ct::MatrixXcd none(n_, 0), D = D_;
        ct::VectorXcd y = y_;
        Eigen::Map<Eigen::MatrixXcd> Xm(none.data(), n_, 0), Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        const Eigen::VectorXi no_groups(0);
        EXPECT_THROW(lars::CTSolverLARS(Xm, Dm, ym), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverLASSO(Xm, Dm, ym), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverENET(Xm, Dm, ym, 0.5), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, 0.5, no_groups), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverENETAug(Xm, Dm, ym, 0.5), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverIENETAug(Xm, Dm, ym, 0.5, no_groups), std::invalid_argument);
        EXPECT_THROW(omp_ns::CTSolverOMP(Xm, Dm, ym), std::invalid_argument);

        ct::MatrixXcd X0(0, p_), D0(0, num_dummies_);
        ct::VectorXcd y0(0);
        Eigen::Map<Eigen::MatrixXcd> X0m(X0.data(), 0, p_), D0m(D0.data(), 0, num_dummies_);
        Eigen::Map<Eigen::VectorXcd> y0m(y0.data(), 0);
        EXPECT_THROW(lars::CTSolverLARS(X0m, D0m, y0m, /*normalize=*/false, false, false),
                     std::invalid_argument);
    }

    // A NaN in the imaginary part only of X(5, 2): every writer (normalize = true)
    // refuses before it writes; a reader (normalize = false) writes nothing and accepts
    {
        ct::MatrixXcd X = X_, D = D_;
        ct::VectorXcd y = y_;
        X(5, 2) = ct::Scalar(X(5, 2).real(), fpc::quiet_nan());
        const ct::MatrixXcd X0 = X, D0 = D;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        const Eigen::VectorXi groups = Eigen::VectorXi::Zero(p_);
        try {
            lars::CTSolverLARS solver(Xm, Dm, ym, /*normalize=*/true);
            ADD_FAILURE() << "CTLARS writer accepted a non-finite X";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("X(5, 2)"), std::string::npos) << e.what();
        }
        EXPECT_THROW(lars::CTSolverLASSO(Xm, Dm, ym, true), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverENET(Xm, Dm, ym, 0.5, true), std::invalid_argument);
        EXPECT_THROW(lars::CTSolverIENET(Xm, Dm, ym, 0.5, groups, true), std::invalid_argument);
        EXPECT_THROW(omp_ns::CTSolverOMP(Xm, Dm, ym, true), std::invalid_argument);
        EXPECT_TRUE(same_bits(X, X0)) << "a refused writer wrote X";
        EXPECT_TRUE(same_bits(D, D0)) << "a refused writer wrote D";
        EXPECT_NO_THROW(lars::CTSolverLARS(Xm, Dm, ym, /*normalize=*/false, false, false));
    }

    // An infinite real part of D(0, 1): refused as well, X and D untouched
    {
        ct::MatrixXcd X = X_, D = D_;
        ct::VectorXcd y = y_;
        D(0, 1) = ct::Scalar(std::numeric_limits<double>::infinity(), D(0, 1).imag());
        const ct::MatrixXcd X0 = X, D0 = D;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        try {
            lars::CTSolverLARS solver(Xm, Dm, ym, /*normalize=*/true);
            ADD_FAILURE() << "CTLARS writer accepted a non-finite D";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("D(0, 1)"), std::string::npos) << e.what();
        }
        EXPECT_TRUE(same_bits(X, X0)) << "a refused writer wrote X";
        EXPECT_TRUE(same_bits(D, D0)) << "a refused writer wrote D";
    }
}

TEST_F(CTLARSTest, RestoreIsIdempotentAndOnlyTheWriterWritesBack) {
    // Raw design: the fixture's standardized X and D, scaled by 2.5 and
    // shifted by (1 + i), so that standardizing them moves every entry.
    const ct::MatrixXcd X_raw = (2.5 * X_.array() + ct::Scalar(1.0, 1.0)).matrix();
    const ct::MatrixXcd D_raw = (2.5 * D_.array() + ct::Scalar(1.0, 1.0)).matrix();
    ct::MatrixXcd X = X_raw, D = D_raw;
    ct::VectorXcd y = y_;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols()), Dm(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());

    // The writer restores once; a second restore() changes nothing, bit for bit
    {
        lars::CTSolverLARS writer(Xm, Dm, ym, /*normalize=*/true);
        writer.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        ASSERT_FALSE(same_bits(X, X_raw)) << "the writer must have standardized X in place";
        writer.restore(Xm, Dm, ym);
        EXPECT_TRUE(X.isApprox(X_raw, 1e-12));
        EXPECT_TRUE(D.isApprox(D_raw, 1e-12));
        const ct::MatrixXcd X_once = X, D_once = D;
        writer.restore(Xm, Dm, ym);
        EXPECT_TRUE(same_bits(X, X_once)) << "a second restore() moved X";
        EXPECT_TRUE(same_bits(D, D_once)) << "a second restore() moved D";
    }

    // Another matrix is refused before anything is written
    X = X_raw;
    D = D_raw;
    {
        lars::CTSolverLARS writer(Xm, Dm, ym, /*normalize=*/true);
        ct::MatrixXcd X_other = X;
        Eigen::Map<Eigen::MatrixXcd> Xm_other(X_other.data(), X_other.rows(), X_other.cols());
        const ct::MatrixXcd X_standardized = X;
        EXPECT_THROW(writer.restore(Xm_other, Dm, ym), std::invalid_argument);
        EXPECT_TRUE(same_bits(X_other, X_standardized)) << "a refused restore() wrote";
        writer.restore(Xm, Dm, ym);
        EXPECT_TRUE(X.isApprox(X_raw, 1e-12)) << "the refusal must keep the restore() of the right matrix";
    }

    // A moved-from writer and a loaded writer write nothing back; the moved-to writer restores once
    X = X_raw;
    D = D_raw;
    {
        lars::CTSolverLARS writer(Xm, Dm, ym, /*normalize=*/true);
        const std::string path = ::testing::TempDir() + "ctlars_restore_writer.bin";
        writer.save(path);
        lars::CTSolverLARS owner(std::move(writer));
        const ct::MatrixXcd X_standardized = X, D_standardized = D;

        writer.restore(Xm, Dm, ym);
        EXPECT_TRUE(same_bits(X, X_standardized)) << "a moved-from writer wrote back";
        auto loaded = lars::CTSolverLARS::load(path, Xm, Dm);
        loaded.restore(Xm, Dm, ym);
        EXPECT_TRUE(same_bits(X, X_standardized)) << "a loaded writer wrote back";
        EXPECT_TRUE(same_bits(D, D_standardized)) << "a loaded writer wrote back";

        owner.restore(Xm, Dm, ym);
        EXPECT_TRUE(X.isApprox(X_raw, 1e-12));
        EXPECT_TRUE(D.isApprox(D_raw, 1e-12));
    }

    // A reader writes nothing back
    X = X_raw;
    D = D_raw;
    {
        lars::CTSolverLARS reader(Xm, Dm, ym, /*normalize=*/false, /*intercept=*/false, /*verbose=*/false);
        reader.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        reader.restore(Xm, Dm, ym);
        EXPECT_TRUE(same_bits(X, X_raw)) << "a reader wrote X";
        EXPECT_TRUE(same_bits(D, D_raw)) << "a reader wrote D";
    }
}

TEST_F(CTLARSTest, ReconnectRefusesAnotherNumberOfRows) {
    // The saved response fixes n = 100: maps of n - 1 rows are refused by
    // reconnect() and by the static load, and the refusal changes nothing.
    auto reader = make_solver();
    reader.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    auto twin = make_solver();
    twin.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    ct::MatrixXcd X_short = X_.topRows(n_ - 1), D_short = D_.topRows(n_ - 1);
    Eigen::Map<Eigen::MatrixXcd> Xm_short(X_short.data(), X_short.rows(), X_short.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm_short(D_short.data(), D_short.rows(), D_short.cols());
    EXPECT_THROW(reader.reconnect(Xm_short, Dm_short), std::runtime_error);

    const std::string path = ::testing::TempDir() + "ctlars_reconnect_rows.bin";
    reader.save(path);
    EXPECT_THROW(lars::CTSolverLARS::load(path, Xm_short, Dm_short), std::runtime_error);

    // The refused reconnect kept the views on the own data
    reader.execute_step(/*T_stop=*/4, /*early_stop=*/true);
    twin.execute_step(/*T_stop=*/4, /*early_stop=*/true);
    EXPECT_EQ(reader.get_actions(), twin.get_actions());
    EXPECT_TRUE(reader.get_beta_path().dense() == twin.get_beta_path().dense());
}

TEST_F(CTLARSTest, ANegativeStepOtherThanMinusOneIsRefused) {
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_TRUE(solver.get_beta(-1) == solver.get_beta(static_cast<int>(solver.get_num_steps())));
    for (const int bad : {-2, -5, std::numeric_limits<int>::min()}) {
        EXPECT_THROW(solver.get_beta(bad), std::invalid_argument) << "step = " << bad;
    }

    // CT-ENET's own get_beta() and a wrapper, which hands the step to its inner solver
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    lars::CTSolverENET enet(Xm, Dm, ym, 0.5, /*normalize=*/false, /*intercept=*/false, /*verbose=*/false);
    enet.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_NO_THROW(enet.get_beta(-1));
    EXPECT_THROW(enet.get_beta(-2), std::invalid_argument);
    lars::CTSolverENETAug aug(Xm, Dm, ym, 0.5, /*normalize=*/false, /*intercept=*/false, /*verbose=*/false);
    aug.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_NO_THROW(aug.get_beta(-1));
    EXPECT_THROW(aug.get_beta(-2), std::invalid_argument);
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

TEST_F(CTLARSTest, EigenGuardSetsOneThreadForAStepAndRestores) {
    if (!eigen_thread_count_is_live()) {
        GTEST_SKIP() << "Eigen's thread count is inert in this build (no OpenMP).";
    }
    EigenSentinelScope sentinel;

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
    EigenThreadProbe probe(Xm, Dm, ym, /*normalize=*/false, /*intercept=*/false, /*verbose=*/false);
    probe.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    EXPECT_EQ(probe.observed_threads(), 1) << "outside a region the guard runs the step on one Eigen thread";
    EXPECT_EQ(Eigen::nbThreads(), sentinel_threads) << "the guard must restore the count after the step";
}

TEST_F(CTLARSTest, EigenGuardIsInertInsideAParallelRegion) {
    if (!eigen_thread_count_is_live()) {
        GTEST_SKIP() << "Eigen's thread count is inert in this build (no OpenMP).";
    }
    EigenSentinelScope sentinel;

    // Each member of a two-thread team runs its own probe (a reader on the
    // shared standardized data) and its own writer of every solver type on a
    // private copy (normalize = true preprocesses inside the team).
    constexpr int team_size = 2;
    std::array<int, team_size> observed{};
    int team = 0;
    #pragma omp parallel num_threads(team_size)
    {
        const int tid = omp_get_thread_num();
        #pragma omp single
        { team = omp_get_num_threads(); }

        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        EigenThreadProbe probe(Xm, Dm, ym, /*normalize=*/false, /*intercept=*/false, /*verbose=*/false);
        probe.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        observed[static_cast<std::size_t>(tid)] = probe.observed_threads();

        ct::MatrixXcd Xc = X_, Dc = D_;
        ct::VectorXcd yc = y_;
        Eigen::Map<Eigen::MatrixXcd> Xw(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<Eigen::MatrixXcd> Dw(Dc.data(), Dc.rows(), Dc.cols());
        Eigen::Map<Eigen::VectorXcd> yw(yc.data(), yc.size());
        Eigen::VectorXi groups = Eigen::VectorXi::Zero(X_.cols());
        lars::CTSolverLASSO(Xw, Dw, yw).execute_step(1, true);
        lars::CTSolverENET(Xw, Dw, yw, 0.5).execute_step(1, true);
        lars::CTSolverIENET(Xw, Dw, yw, 0.5, groups).execute_step(1, true);
        lars::CTSolverENETAug(Xw, Dw, yw, 0.5).execute_step(1, true);
        lars::CTSolverIENETAug(Xw, Dw, yw, 0.5, groups).execute_step(1, true);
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

} /* End of namespace ctrex::test::ctsolvers */
