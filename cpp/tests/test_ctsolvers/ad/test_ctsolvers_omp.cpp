#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"

namespace scaler = ctrex::ml_methods::scaler_methods;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctsolvers::ad::omp {

// Inside the test namespace, which has the same name and would hide an alias outside it
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;

/**
 * @brief CT-OMP fixture: correlated complex design, pre-standardized
 * (the solver is a reader), CN dummies. Includes an in-test brute-force OMP
 * oracle (argmax |x^H r| + dense LS refit) used for both the complex and
 * the real-degenerate parity checks — no cross-repo coupling.
 */
class CTSolverOMPTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 15;
    static constexpr Eigen::Index num_dummies_ = 15;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;

    void build_data(bool real_valued, unsigned seed) {
        std::mt19937_64 rng(seed);
        rnd::Normal gauss;
        const double rho = 0.5;
        const double innov = std::sqrt(1.0 - rho * rho);
        auto draw = [&]() {
            return real_valued
                ? ct::Scalar(gauss(rng), 0.0)
                : fx::draw_complex(gauss, rng) / std::sqrt(2.0);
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
        const double amps[4] = {2.0, -1.5, 1.0, 0.8};
        for (int k = 0; k < 4; ++k) {
            beta(k) = real_valued
                ? ct::Scalar(amps[k], 0.0)
                : ct::Scalar(amps[k], 0.0) *
                      std::exp(ct::Scalar(0.0, std::numbers::pi * k / 3.0));
        }
        y_.resize(n_);
        ct::VectorXcd noise(n_);
        for (Eigen::Index i = 0; i < n_; ++i) { noise(i) = draw(); }
        y_ = X_ * beta + 0.5 * noise;

        scaler::ZScoreScaler().fit_transform_inplace(X_);
        scaler::ZScoreScaler().fit_transform_inplace(D_);
        scaler::center_y_inplace(y_);
    }

    omp::CTSolverOMP make_solver() {
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
        return omp::CTSolverOMP(Xm, Dm, ym, {.normalize = false, .intercept = false});
    }

    ct::MatrixXcd full_design() const {
        ct::MatrixXcd Z(n_, p_ + num_dummies_);
        Z << X_, D_;
        return Z;
    }

    /** @brief Unit vectors as columns, but for a pair with the inner product 0.6 (up to a phase): the first one
     *  has |x^H y| = 1, the second one 0.992, and every other column is orthogonal to y. The pair is the first
     *  two predictors, or a predictor and the first dummy. The band is 0.229 * alpha wide. */
    void build_tie(bool dummy_on_top, bool dummy_below) {
        const ct::MatrixXcd unit = ct::MatrixXcd::Identity(n_, n_);
        X_ = unit.leftCols(p_);
        D_ = unit.middleCols(p_, num_dummies_);
        const ct::VectorXcd top = unit.col(40);
        const ct::VectorXcd below = std::polar(1.0, 0.7) * (0.6 * unit.col(40) + 0.8 * unit.col(41));
        (dummy_on_top ? D_.col(0) : X_.col(0)) = top;
        (dummy_below ? D_.col(0) : X_.col(dummy_on_top ? 0 : 1)) = below;
        y_ = unit.col(40) + 0.49 * unit.col(41) + 2.0 * unit.col(42);
    }

    /** @brief The first picks of 32 runs with the tie seeds 1 to 32, as 1-based actions. */
    std::set<int> first_picks(double alpha, double floor) {
        std::set<int> picks;
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<ct::VectorXcd> ym(y_.data(), y_.size());
        for (int seed = 1; seed <= 32; ++seed) {
            omp::CTSolverOMP solver(Xm, Dm, ym, {.normalize = false, .intercept = false, .tie_seed = seed,
                                                    .exch_tie_alpha = alpha, .exch_tie_floor = floor});
            solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
            picks.insert(solver.get_actions()[0][0]);
        }
        return picks;
    }

    /**
     * @brief Brute-force OMP oracle: argmax |x_j^H r|, dense LS refit,
     * exact residual; returns the selection order.
     */
    std::vector<Eigen::Index> brute_force_omp(std::size_t steps) const {
        const ct::MatrixXcd Z = full_design();
        ct::VectorXcd r = y_;
        std::vector<Eigen::Index> order;
        for (std::size_t s = 0; s < steps; ++s) {
            Eigen::Index best = -1;
            double best_corr = -1.0;
            for (Eigen::Index j = 0; j < Z.cols(); ++j) {
                if (std::find(order.begin(), order.end(), j) != order.end()) {
                    continue;
                }
                const double c = std::abs(Z.col(j).dot(r));
                if (c > best_corr) { best_corr = c; best = j; }
            }
            order.push_back(best);

            ct::MatrixXcd Za(n_, static_cast<Eigen::Index>(order.size()));
            for (std::size_t k = 0; k < order.size(); ++k) {
                Za.col(static_cast<Eigen::Index>(k)) = Z.col(order[k]);
            }
            const ct::VectorXcd beta =
                (Za.adjoint() * Za).ldlt().solve(Za.adjoint() * y_);
            r = y_ - Za * beta;
        }
        return order;
    }
};

TEST_F(CTSolverOMPTest, MatchesBruteForceOracleComplex) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    ASSERT_GT(solver.get_num_steps(), 4u);
    const auto& actions = solver.get_actions();

    // Selection order must match the brute-force oracle step by step
    const auto oracle = brute_force_omp(solver.get_num_steps());
    std::size_t oi = 0;
    for (const auto& step : actions) {
        for (int a : step) {
            ASSERT_GT(a, 0) << "no drops in OMP";
            ASSERT_LT(oi, oracle.size());
            EXPECT_EQ(static_cast<Eigen::Index>(a - 1), oracle[oi])
                << "selection order diverges at pick " << oi;
            ++oi;
        }
    }
}

TEST_F(CTSolverOMPTest, RealDegenerationStaysReal) {
    build_data(/*real_valued=*/true, /*seed=*/20260815u);
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);

    const ct::MatrixXcd path = solver.get_beta_path().dense();
    EXPECT_LE(path.imag().cwiseAbs().maxCoeff(), 1e-12)
        << "real inputs must yield a real path";

    const auto oracle = brute_force_omp(solver.get_num_steps());
    std::size_t oi = 0;
    for (const auto& step : solver.get_actions()) {
        for (int a : step) {
            EXPECT_EQ(static_cast<Eigen::Index>(a - 1), oracle[oi]) << oi;
            ++oi;
        }
    }
}

TEST_F(CTSolverOMPTest, PathInvariants) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    auto solver = make_solver();
    solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(solver.get_num_active_dummies(), 3u);

    // RSS monotone non-increasing (LS refit on a growing support)
    const auto& rss = solver.get_rss();
    for (std::size_t k = 1; k < rss.size(); ++k) {
        EXPECT_LE(rss[k], rss[k - 1] + 1e-10) << "step " << k;
    }

    // Defining OMP property: residual orthogonal to the active span
    const ct::MatrixXcd Z = full_design();
    const ct::VectorXcd r = solver.get_residuals();
    for (std::size_t j : solver.get_actives()) {
        EXPECT_LT(std::abs(Z.col(static_cast<Eigen::Index>(j)).dot(r)), 1e-9)
            << "active variable " << j << " not orthogonal to residual";
    }

    // DoF == active-set size per step; alignment
    EXPECT_EQ(solver.get_dof().back(), solver.get_actives().size());
    EXPECT_EQ(solver.get_actions().size(), solver.get_num_steps());
}

TEST_F(CTSolverOMPTest, ExactPhaseTieIsRandomizedAcrossSeeds) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    // Column 1 = phase rotation of column 0 plus a small perturbation that is
    // orthogonal to BOTH column 0 and the constant vector. The gap of the two
    // correlations with y = x_0 is of the order delta^2 = 1e-6, below the band
    // of the order delta and above the tolerance of an exact copy, which is the
    // case of AnExactCopyIsDrawnWithAndWithoutTheTieBand.
    {
        const ct::VectorXcd u1 =
            ct::VectorXcd::Constant(n_, ct::Scalar(1.0, 0.0)) /
            std::sqrt(static_cast<double>(n_));
        ct::VectorXcd u2 = X_.col(0) - u1 * u1.dot(X_.col(0));
        u2 /= u2.norm();
        ct::VectorXcd z = X_.col(2);
        z -= u1 * u1.dot(z);
        z -= u2 * u2.dot(z);
        z /= z.norm();
        X_.col(1) = X_.col(0) * std::exp(ct::Scalar(0.0, 0.7)) + 1e-3 * z;
    }
    // y aligned with the pair so it is the top pick
    y_ = X_.col(0);
    scaler::ZScoreScaler().fit_transform_inplace(X_);
    scaler::center_y_inplace(y_);

    std::vector<int> first_pick;
    for (uint32_t seed = 1; seed <= 12; ++seed) {
        auto solver = make_solver();
        solver.set_exchangeable_tie(/*alpha=*/0.25);
        solver.set_tie_seed(seed);
        solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
        first_pick.push_back(solver.get_actions()[0][0]);
    }

    // Both members of the exchangeable pair appear across seeds
    const bool saw0 = std::find(first_pick.begin(), first_pick.end(), 1) !=
                      first_pick.end();
    const bool saw1 = std::find(first_pick.begin(), first_pick.end(), 2) !=
                      first_pick.end();
    EXPECT_TRUE(saw0 && saw1)
        << "exchangeable phase-tied pair must be randomized across seeds";

    // With alpha = 0 the pick is deterministic
    auto det1 = make_solver();
    det1.set_tie_seed(1u);
    det1.execute_step(1, true);
    auto det2 = make_solver();
    det2.set_tie_seed(99u);
    det2.execute_step(1, true);
    EXPECT_EQ(det1.get_actions()[0][0], det2.get_actions()[0][0])
        << "alpha = 0 must be deterministic";
}

/** @brief An exact copy of the top pick, with another phase and length, is tied with it whatever the last bits of
 *  the two correlations and the width of the band are, on more rows than columns and on more columns than rows.
 *  The other copy is refused in the same step. Every third data set is rounded to single precision. */
TEST_F(CTSolverOMPTest, AnExactCopyIsDrawnWithAndWithoutTheTieBand) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{150, 10}, {40, 60}}) {
        for (std::uint64_t set = 1; set <= 60; ++set) {
            std::mt19937_64 gen(set);
            rnd::Normal normal;
            const auto fill = [&](ct::MatrixXcd& M) {
                for (ct::Scalar& entry : M.reshaped()) { entry = fx::draw_complex(normal, gen); }
            };
            ct::MatrixXcd X(n, p), D(n, 5), noise(n, 1);
            fill(X);
            fill(D);
            fill(noise);
            X.col(1) = std::polar(0.5 + 0.01 * static_cast<double>(set), static_cast<double>(set)) * X.col(0);
            if (set % 3 == 0) { X = X.cast<std::complex<float>>().cast<ct::Scalar>().eval(); }
            ct::VectorXcd y = 3.0 * X.col(0) + noise.col(0);

            std::set<int> picks;
            for (int seed = 1; seed <= 32; ++seed) {
                ct::MatrixXcd X_run = X, D_run = D;
                ct::VectorXcd y_run = y;
                Eigen::Map<ct::MatrixXcd> Xm(X_run.data(), n, p), Dm(D_run.data(), n, D.cols());
                Eigen::Map<ct::VectorXcd> ym(y_run.data(), n);
                const double alpha = set % 2 == 0 ? 0.25 : 0.0;
                omp::CTSolverOMP solver(Xm, Dm, ym, {.tie_seed = seed, .exch_tie_alpha = alpha});
                solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
                const std::vector<int> first = solver.get_actions()[0];
                picks.insert(first.at(0));
                EXPECT_EQ(first, (first[0] == 1 ? std::vector<int>{1, -2} : std::vector<int>{2, -1}));
                EXPECT_EQ(solver.get_dropped_indices().size(), 1u) << "the other copy is refused and named";
            }
            EXPECT_EQ(picks, (std::set<int>{1, 2})) << "n = " << n << ", p = " << p << ", data set " << set;
        }
    }
}

/** @brief The same problem with its rows in the reverse order and all numbers times 3 differs by rounding alone. The
 *  tie band must not let that rounding decide whether an exact copy of the top pick counts, so both draw the same. */
TEST_F(CTSolverOMPTest, RoundingChangesNoDrawOfTheTieBandBesideAnExactCopy) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{150, 10}, {40, 60}}) {
        for (std::uint64_t set = 1; set <= 30; ++set) {
            std::mt19937_64 gen(set);
            rnd::Normal normal;
            const auto draw = [&](Eigen::Index columns) {
                ct::MatrixXcd M(n, columns);
                for (ct::Scalar& entry : M.reshaped()) { entry = fx::draw_complex(normal, gen); }
                return M;
            };
            ct::MatrixXcd X = draw(p);
            const ct::MatrixXcd D = draw(5);
            X.col(1) = std::polar(1.0, static_cast<double>(set)) * X.col(0);
            X.col(2) = X.col(0) + 0.3 * X.col(2);  // within the band, no copy
            const ct::VectorXcd y = 3.0 * X.col(0) + draw(1).col(0);

            const auto actions = [&](ct::MatrixXcd X_run, ct::MatrixXcd D_run, ct::VectorXcd y_run, int seed) {
                Eigen::Map<ct::MatrixXcd> Xm(X_run.data(), n, p), Dm(D_run.data(), n, D_run.cols());
                Eigen::Map<ct::VectorXcd> ym(y_run.data(), n);
                omp::CTSolverOMP solver(Xm, Dm, ym, {.tie_seed = seed, .exch_tie_alpha = 0.25});
                solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
                return solver.get_actions();
            };
            for (int seed = 1; seed <= 8; ++seed) {
                EXPECT_EQ(actions(X, D, y, seed),
                          actions(3.0 * X.colwise().reverse(), 3.0 * D.colwise().reverse(), 3.0 * y.reverse(), seed))
                    << "n = " << n << ", p = " << p << ", data set " << set << ", tie seed " << seed;
            }
        }
    }
}

/** @brief The runner-up lies 0.008 below the top pick, and the two correlate by 0.6. The tie band takes it where
 *  that correlation reaches the floor and the band is wider than the gap. */
TEST_F(CTSolverOMPTest, TheTieBandTakesACandidateFromTheFloorOn) {
    build_tie(/*dummy_on_top=*/false, /*dummy_below=*/false);
    const std::set<int> top{1}, both{1, 2};
    EXPECT_EQ(first_picks(/*alpha=*/0.25, /*floor=*/0.5), both);
    EXPECT_EQ(first_picks(/*alpha=*/0.25, /*floor=*/0.59), both);
    EXPECT_EQ(first_picks(/*alpha=*/0.25, /*floor=*/0.61), top);
    EXPECT_EQ(first_picks(/*alpha=*/0.02, /*floor=*/0.5), top) << "the gap is wider than this band";
    EXPECT_EQ(first_picks(/*alpha=*/0.0, /*floor=*/0.5), top) << "without a band there is no tie";
}

/** @brief A dummy takes no part in a tie of the band: on top it is picked, below the top it is not. */
TEST_F(CTSolverOMPTest, TheTieBandLeavesDummiesOut) {
    const int first_dummy = static_cast<int>(p_) + 1;
    build_tie(/*dummy_on_top=*/true, /*dummy_below=*/false);
    EXPECT_EQ(first_picks(/*alpha=*/0.25, /*floor=*/0.5), (std::set<int>{first_dummy}));
    build_tie(/*dummy_on_top=*/false, /*dummy_below=*/true);
    EXPECT_EQ(first_picks(/*alpha=*/0.25, /*floor=*/0.5), (std::set<int>{1}));
}

TEST_F(CTSolverOMPTest, SerializationAndWarmStartContinueIdentically) {
    build_data(/*real_valued=*/false, /*seed=*/777u);

    auto cold = make_solver();
    cold.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    auto warm = make_solver();
    warm.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    const std::string path = ::testing::TempDir() + "ctomp_checkpoint.bin";
    warm.save(path);

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = omp::CTSolverOMP::load(path, Xm, Dm);
    loaded.execute_step(/*T_stop=*/3, /*early_stop=*/true);

    EXPECT_EQ(loaded.get_num_steps(), cold.get_num_steps());
    EXPECT_EQ(loaded.get_actives(), cold.get_actives());
    EXPECT_TRUE(loaded.get_beta_path().dense().isApprox(
        cold.get_beta_path().dense(), 1e-12));
}

/** @brief A solver with a tie band goes on after load() as a solver that was never saved, bit for bit. With the band
 *  off, or with the default floor, the steps after the load are other ones. */
TEST_F(CTSolverOMPTest, ALoadedSolverKeepsTheTieBand) {
    build_data(/*real_valued=*/false, /*seed=*/777u);
    constexpr double alpha = 1.0, floor = 0.2;
    const std::string path =
        ::testing::TempDir() + "ctomp_tie_band_" + std::to_string(std::random_device{}()) + ".bin";
    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<ct::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());

    int other_without_band = 0, other_with_default_floor = 0;
    for (uint32_t seed = 1; seed <= 20; ++seed) {
        SCOPED_TRACE("tie seed " + std::to_string(seed));
        const auto run_to_the_first_dummy = [&] {
            auto solver = make_solver();
            solver.set_exchangeable_tie(alpha, floor);
            solver.set_tie_seed(seed);
            solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
            return solver;
        };
        auto never_saved = run_to_the_first_dummy();
        never_saved.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        run_to_the_first_dummy().save(path);

        auto loaded = omp::CTSolverOMP::load(path, Xm, Dm);
        loaded.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        EXPECT_EQ(loaded.get_actions(), never_saved.get_actions());
        EXPECT_TRUE(loaded.get_beta_path().dense() == never_saved.get_beta_path().dense());
        EXPECT_EQ(loaded.get_rss(), never_saved.get_rss());

        auto without_band = omp::CTSolverOMP::load(path, Xm, Dm);
        without_band.set_exchangeable_tie(0.0);
        without_band.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        if (without_band.get_actions() != never_saved.get_actions()) { ++other_without_band; }

        auto with_default_floor = omp::CTSolverOMP::load(path, Xm, Dm);
        with_default_floor.set_exchangeable_tie(alpha);
        with_default_floor.execute_step(/*T_stop=*/5, /*early_stop=*/true);
        if (with_default_floor.get_actions() != never_saved.get_actions()) { ++other_with_default_floor; }
    }
    std::remove(path.c_str());
    EXPECT_GE(other_without_band, 10);
    EXPECT_GE(other_with_default_floor, 10);
}

} /* End of namespace ctrex::test::ctsolvers::ad::omp */
