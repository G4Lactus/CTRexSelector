#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctsolvers/ctsolvers.hpp>

namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ctsolvers {

/**
 * @brief Real-degeneration LASSO-KKT oracle for CT-LASSO (no external
 * reference required).
 *
 * On real-valued (zero-imaginary) inputs the complex modulus-minimum drop
 * rule reduces EXACTLY to the real zero-crossing rule, so CT-LASSO must
 * trace a genuine real LASSO path. The LASSO path is characterized by its
 * KKT conditions at every breakpoint:
 *   (a) every variable with a nonzero coefficient sits at the maximal
 *       absolute correlation (equicorrelation set),
 *   (b) sign(beta_j) == sign(c_j) for every nonzero coefficient — the
 *       property that plain LARS violates after a would-be zero crossing
 *       and that ONLY the drop machinery enforces,
 *   (c) all other variables have |c_j| <= Cmax (automatic for the max,
 *       checked implicitly through (a)).
 *
 * The fixture uses an AR(1)-correlated design with mixed-sign coefficients
 * so the path genuinely exercises drops (asserted), and appended dummy
 * columns so the T-Rex early-stopping machinery is in play.
 *
 * REFERENCE-FAITHFUL EXEMPTION (Fabian, 2026-08-15): the real-valued
 * reference TLASSO immediately re-adds a just-dropped variable at the same
 * breakpoint (its correlation is still exactly at the equicorrelation
 * level, and the solver adds a variable every step); the re-entered
 * coefficient can then move against its correlation sign — a non-lasso
 * branch (the z = 0 crossing is filtered by z > eps). Our port reproduces
 * this BIT-IDENTICALLY (verified against the reference solver), and the
 * decision is to stay reference-faithful rather than fix the semantics.
 * The sign-alignment check therefore exempts variables after such an
 * immediate re-entry (drop at step s, re-add at step s+1); everything
 * else stays strict, so the check still gates the normal drop machinery.
 */
class RealDegenerationTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 15;
    static constexpr Eigen::Index num_dummies_ = 15;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;

    /**
     * @brief AR(1)-correlated Gaussian design (rho = 0.7) with mixed-sign
     * coefficients on the first five predictors; real or complex field.
     */
    void buildData(bool real_valued, unsigned seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> gauss(0.0, 1.0);
        const double rho = 0.7;
        const double innov = std::sqrt(1.0 - rho * rho);

        auto draw = [&]() {
            return real_valued
                ? ct::Scalar(gauss(rng), 0.0)
                : ct::Scalar(gauss(rng), gauss(rng)) / std::sqrt(2.0);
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

        // Mixed-sign (real) / phase-rotated (complex) coefficients on the
        // first five predictors; the sign flips on a correlated design are
        // what force LASSO drops along the path.
        ct::VectorXcd beta = ct::VectorXcd::Zero(p_);
        const double amps[5] = {2.0, -1.5, 1.0, -1.0, 0.8};
        for (int k = 0; k < 5; ++k) {
            beta(k) = real_valued
                ? ct::Scalar(amps[k], 0.0)
                : ct::Scalar(amps[k], 0.0) *
                      std::exp(ct::Scalar(0.0, M_PI * k / 3.0));
        }

        y_.resize(n_);
        ct::VectorXcd noise(n_);
        for (Eigen::Index i = 0; i < n_; ++i) { noise(i) = draw(); }
        y_ = X_ * beta + 0.5 * noise;

        scaler::scaleXInPlace(X_);
        scaler::scaleXInPlace(D_);
        scaler::centerYInPlace(y_);
    }

    lars::CTLASSO_Solver makeSolver() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTLASSO_Solver(Xm, Dm, ym, /*normalize=*/false,
                                    /*intercept=*/false, /*verbose=*/false);
    }

    ct::MatrixXcd fullDesign() const {
        ct::MatrixXcd Z(n_, p_ + num_dummies_);
        Z << X_, D_;
        return Z;
    }
};

TEST_F(RealDegenerationTest, RealPathSatisfiesLassoKKT) {
    buildData(/*real_valued=*/true, /*seed=*/20260815u);
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/0, /*early_stop=*/false);

    // The fixture must genuinely exercise the drop machinery
    ASSERT_GE(solver.getNumRemovals(), 1u)
        << "fixture produced no drops; the KKT sign check would not "
           "discriminate LASSO from LARS";

    // Reference-faithful exemption: variables re-added at the step right
    // after their drop ride a non-lasso branch (see the fixture doc); the
    // sign check skips them from the re-entry step onward.
    const auto& actions = solver.getActions();
    std::vector<bool> exempt(
        static_cast<std::size_t>(p_ + num_dummies_), false);
    for (std::size_t s = 0; s + 1 < actions.size(); ++s) {
        for (int a : actions[s]) {
            if (a >= 0) { continue; }
            const int dropped = -a;
            const auto& next = actions[s + 1];
            if (std::find(next.begin(), next.end(), dropped) != next.end()) {
                exempt[static_cast<std::size_t>(dropped - 1)] = true;
            }
        }
    }

    const ct::MatrixXcd Z = fullDesign();
    const Eigen::MatrixXcd path = solver.getBetaPathSparse().dense();
    ASSERT_GE(path.cols(), 3);

    const double corr_tol = 1e-8;
    const double beta_tol = 1e-10;

    for (Eigen::Index k = 1; k < path.cols(); ++k) {
        const ct::VectorXcd beta_k = path.col(k);
        const ct::VectorXcd c = Z.adjoint() * (y_ - Z * beta_k);

        // Real degeneration: the whole path must stay real
        EXPECT_LE(beta_k.imag().cwiseAbs().maxCoeff(), 1e-12)
            << "step " << k;

        const double Cmax = c.cwiseAbs().maxCoeff();
        // Toward the end of the path the residual becomes orthogonal to the
        // design (terminal least-squares region): all correlations vanish
        // and their signs are numerical noise, so the KKT conditions carry
        // no information there.
        if (Cmax <= 1e-10) { continue; }
        for (Eigen::Index j = 0; j < beta_k.size(); ++j) {
            if (std::abs(beta_k(j)) <= beta_tol) { continue; }
            // (a) equicorrelation: nonzero coefficients sit at Cmax
            EXPECT_NEAR(std::abs(c(j)), Cmax, corr_tol * std::max(1.0, Cmax))
                << "step " << k << " variable " << j;
            // (b) LASSO sign alignment (real): sign(beta_j) == sign(c_j),
            // meaningful only while the correlation is above noise level
            // and for variables outside the immediate-re-entry exemption
            if (std::abs(c(j)) <= 1e-10) { continue; }
            if (exempt[static_cast<std::size_t>(j)]) { continue; }
            EXPECT_GT(beta_k(j).real() * c(j).real(), 0.0)
                << "step " << k << " variable " << j
                << ": sign(beta) != sign(c) — LASSO KKT violated";
        }
    }
}

TEST_F(RealDegenerationTest, RealDropStepZeroesTheCoefficientExactly) {
    buildData(/*real_valued=*/true, /*seed=*/20260815u);
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/0, /*early_stop=*/false);
    ASSERT_GE(solver.getNumRemovals(), 1u);

    // Walk the actions; at every step with a drop action, the recorded
    // snapshot must have the dropped coefficient exactly at zero.
    const Eigen::MatrixXcd path = solver.getBetaPathSparse().dense();
    const auto& actions = solver.getActions();
    ASSERT_EQ(static_cast<Eigen::Index>(actions.size()) + 1, path.cols());

    std::size_t drops_seen = 0;
    for (std::size_t s = 0; s < actions.size(); ++s) {
        for (int a : actions[s]) {
            if (a >= 0) { continue; }
            const auto j = static_cast<Eigen::Index>(-a - 1);
            const Eigen::Index col = static_cast<Eigen::Index>(s) + 1;
            EXPECT_EQ(path(j, col), ct::Scalar(0.0, 0.0))
                << "step " << s << " dropped variable " << j;
            ++drops_seen;
        }
    }
    EXPECT_EQ(drops_seen, solver.getNumRemovals());
}

TEST_F(RealDegenerationTest, ComplexPathInvariantsWithDrops) {
    buildData(/*real_valued=*/false, /*seed=*/777u);
    auto solver = makeSolver();
    solver.executeStep(/*T_stop=*/0, /*early_stop=*/false);
    ASSERT_GE(solver.getNumRemovals(), 1u)
        << "complex fixture produced no drops";

    // Action-stream consistency: reconstructing the active set from the
    // signed actions reproduces getActives(); the negative-action count
    // equals getNumRemovals().
    std::vector<std::size_t> active;
    std::size_t neg = 0;
    for (const auto& step : solver.getActions()) {
        for (int a : step) {
            if (a > 0) {
                active.push_back(static_cast<std::size_t>(a - 1));
            } else if (a < 0) {
                const auto j = static_cast<std::size_t>(-a - 1);
                auto it = std::find(active.begin(), active.end(), j);
                if (it != active.end()) {
                    active.erase(it);
                    ++neg;
                }
                // (negative actions may also be collinearity rejections of
                // never-active columns; those do not appear in `active`)
            }
        }
    }
    EXPECT_EQ(neg, solver.getNumRemovals());
    EXPECT_EQ(active, solver.getActives());

    // RSS is weakly decreasing along the path
    const auto& rss = solver.getRSS();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }

    // Cycling ratio reported and finite
    EXPECT_GT(solver.getCyclingRatio(), 0.0);
    EXPECT_LT(solver.getCyclingRatio(), 1.0);
}

TEST_F(RealDegenerationTest, WarmStartAndSerializationAcrossDrops) {
    buildData(/*real_valued=*/false, /*seed=*/777u);

    // Cold full run
    auto cold = makeSolver();
    cold.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    // Warm: stop at 1 dummy, checkpoint, reload, continue to 3
    auto warm = makeSolver();
    warm.executeStep(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path =
        ::testing::TempDir() + "ctlasso_checkpoint.bin";
    warm.save(path);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTLASSO_Solver::load(path, Xm, Dm);
    loaded.executeStep(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.getNumSteps(), cold.getNumSteps());
    EXPECT_EQ(loaded.getActives(), cold.getActives());
    EXPECT_EQ(loaded.getNumRemovals(), cold.getNumRemovals());
    EXPECT_TRUE(loaded.getBetaPathSparse().dense().isApprox(
        cold.getBetaPathSparse().dense(), 1e-12));
}

} /* End of namespace ctrex::test::ctsolvers */
