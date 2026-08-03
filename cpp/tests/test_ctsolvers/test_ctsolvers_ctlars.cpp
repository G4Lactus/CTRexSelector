#include <gtest/gtest.h>

#include <complex>
#include <vector>

#include <ctrex_utils/datageneration/utils_datagen.hpp>
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctsolvers/ctsolvers.hpp>

namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace datagen = ctrex::ctrex_utils::datageneration::datagen;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace ct = ctrex::ctrex_utils::types;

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
        scaler::scaleXInPlace(X_);
        scaler::scaleXInPlace(D_);
        scaler::centerYInPlace(y_);
    }

    lars::CTLARS_Solver makeSolver() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTLARS_Solver(Xm, Dm, ym, /*normalize=*/false,
                                   /*intercept=*/false, /*verbose=*/false);
    }

    /** @brief Active unified indices after the first `steps` actions. */
    std::vector<std::size_t> activesUpTo(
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
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/1, /*early_stop=*/true);

    EXPECT_EQ(solver.getCountActiveDummies(), 1u);
    EXPECT_GT(solver.getNumSteps(), 0u);

    // The strong true support should be found before the first dummy enters
    const auto active_predictors = solver.getActivePredictorIndices();
    for (auto idx : support_) {
        EXPECT_TRUE(std::find(active_predictors.begin(), active_predictors.end(),
                              idx) != active_predictors.end())
            << "true support index " << idx << " missing from active set";
    }
}

TEST_F(CTLARSTest, EquiCorrelationInvariantHolds) {
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    const auto beta_path = solver.getBetaPathSparse().dense();
    const auto& actions = solver.getActions();
    const auto& lambda = solver.getLambda();

    ct::MatrixXcd Z(n_, p_ + num_dummies_);
    Z << X_, D_;

    ASSERT_GE(beta_path.cols(), 2);
    for (Eigen::Index k = 1; k < beta_path.cols(); ++k) {
        const ct::VectorXcd r = y_ - Z * beta_path.col(k);
        const ct::VectorXcd c = Z.adjoint() * r;

        const auto active =
            activesUpTo(actions, static_cast<std::size_t>(k));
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
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/2, /*early_stop=*/true);

    const auto& rss = solver.getRSS();
    const auto& r2 = solver.getR2();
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
    auto warm = makeSolver();
    warm.executeStep(1, true);
    const auto steps_after_first = warm.getNumSteps();
    warm.executeStep(3, true);
    EXPECT_GE(warm.getNumSteps(), steps_after_first);

    // Cold: directly T_stop=3
    auto cold = makeSolver();
    cold.executeStep(3, true);

    EXPECT_EQ(warm.getNumSteps(), cold.getNumSteps());
    EXPECT_EQ(warm.getActives(), cold.getActives());
    EXPECT_TRUE(warm.getBetaPathSparse().dense().isApprox(cold.getBetaPathSparse().dense(), 1e-10));
    EXPECT_EQ(warm.getCountActiveDummies(), 3u);
}

TEST_F(CTLARSTest, FullPathReachesLeastSquares) {
    // Without dummies-based stopping, on n > p_total data the path ends at
    // the least-squares fit of [X D]
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    ct::MatrixXcd Z(n_, p_ + num_dummies_);
    Z << X_, D_;
    const ct::VectorXcd beta_ls =
        (Z.adjoint() * Z).ldlt().solve(Z.adjoint() * y_);
    const double rss_ls = (y_ - Z * beta_ls).squaredNorm();

    EXPECT_NEAR(solver.getRSS().back(), rss_ls,
                1e-6 * std::max(1.0, rss_ls));
}

TEST_F(CTLARSTest, SerializationRoundTripContinuesIdentically) {
    const std::string path = ::testing::TempDir() + "ctlars_checkpoint.bin";

    auto solver = makeSolver();
    solver.executeStep(1, true);
    solver.save(path);

    // Continue the original
    solver.executeStep(3, true);

    // Load the checkpoint into fresh maps and continue equally
    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTLARS_Solver::load(path, Xm, Dm);
    loaded.executeStep(3, true);

    EXPECT_EQ(loaded.getNumSteps(), solver.getNumSteps());
    EXPECT_EQ(loaded.getActives(), solver.getActives());
    EXPECT_TRUE(loaded.getBetaPathSparse().dense().isApprox(solver.getBetaPathSparse().dense(), 1e-12));
}

TEST_F(CTLARSTest, GettersAreConsistent) {
    auto solver = makeSolver();
    solver.executeStep(2, true);

    // Beta path last column equals getBeta()
    const auto path_dense = solver.getBetaPathSparse().dense();
    EXPECT_TRUE(solver.getBeta().isApprox(path_dense.col(path_dense.cols() - 1)));

    // Actives split into predictors + dummies
    const auto predictors = solver.getActivePredictorIndices();
    const auto dummies = solver.getActiveDummyIndices();
    EXPECT_EQ(predictors.size() + dummies.size(), solver.getNumActives());
    EXPECT_EQ(dummies.size(), solver.getCountActiveDummies());
    for (auto j : dummies) { EXPECT_GE(j, solver.getDummyStartIndex()); }

    // Path bookkeeping lengths agree (steps + 1 entries)
    EXPECT_EQ(solver.getRSS().size(), solver.getNumSteps() + 1);
    EXPECT_EQ(solver.getR2().size(), solver.getNumSteps() + 1);
    EXPECT_EQ(solver.getBetaPathSparse().steps.size(),
              solver.getNumSteps() + 1);
    EXPECT_EQ(solver.getLambda().size(), solver.getNumSteps());

    // No intercept configured
    EXPECT_EQ(solver.getIntercept(), ct::Scalar(0.0, 0.0));
}

} /* End of namespace ctrex::test::ctsolvers */
