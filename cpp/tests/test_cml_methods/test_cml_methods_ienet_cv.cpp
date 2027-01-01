#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cutils/types/ctrex_types.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../support/complex_draws.hpp"

namespace ms = ctrex::ml_methods::model_selection;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ml_methods {

namespace {

// Fill an (n x p) complex matrix with independent CN(0,1)-ish entries.
ct::MatrixXcd random_complex(Eigen::Index n, Eigen::Index p, unsigned seed) {
    std::mt19937 gen(seed);
    rnd::Normal nd;
    ct::MatrixXcd M(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            M(i, j) = fx::draw_complex(nd, gen);
        }
    }
    return M;
}

// Grouped complex design: g groups of size gs, within-group correlated
// columns (shared base + noise), plus a sparse phase-coded signal.
struct GroupedData {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Eigen::VectorXi groups;
};

GroupedData make_grouped_data(Eigen::Index n, Eigen::Index n_groups,
                            Eigen::Index group_size, unsigned seed) {
    const Eigen::Index p = n_groups * group_size;
    const ct::MatrixXcd base = random_complex(n, n_groups, seed);
    const ct::MatrixXcd noise = random_complex(n, p, seed + 1);

    GroupedData d;
    d.X.resize(n, p);
    d.groups.resize(p);
    for (Eigen::Index g = 0; g < n_groups; ++g) {
        for (Eigen::Index k = 0; k < group_size; ++k) {
            const Eigen::Index j = g * group_size + k;
            d.X.col(j) = base.col(g) + 0.4 * noise.col(j);
            d.groups(j) = static_cast<int>(g);
        }
    }
    // Signal: first column of the first three groups, phase-coded.
    const double pi = 3.14159265358979323846;
    d.y = ct::VectorXcd::Zero(n);
    for (int s = 0; s < 3 && s < n_groups; ++s) {
        const ct::Scalar coef =
            2.0 * std::exp(ct::Scalar(0.0, pi * s / 3.0));
        d.y += d.X.col(static_cast<Eigen::Index>(s) * group_size) * coef;
    }
    d.y += 0.3 * random_complex(n, 1, seed + 2).col(0);
    return d;
}

// Rebuild the tuner-internal solver scale (centered X, unit-L2 columns;
// centered but NOT unit-SD y) for external KKT verification.
void to_solver_scale(const ct::MatrixXcd& X, const ct::VectorXcd& y,
                   ct::MatrixXcd& Xs, ct::VectorXcd& yc) {
    Xs = X;
    for (Eigen::Index j = 0; j < Xs.cols(); ++j) {
        Xs.col(j).array() -= Xs.col(j).mean();
        const double nrm = Xs.col(j).norm();
        if (nrm > 1e-10) { Xs.col(j) /= nrm; }
    }
    yc = y.array() - y.mean();
}

// The complex KKT conditions of the informed elastic net at every lambda1 of the path, on the solver scale:
// c_j = x_j^H r - lambda2 (W beta)_j is lambda1 beta_j / |beta_j| on the active coordinates and at most
// lambda1 in modulus on the others.
void expect_kkt(const GroupedData& d, double lambda2, const ct::MatrixXcd& Xs, const ct::VectorXcd& yc,
                const ms::InformedElasticNet& en) {
    const int M = d.groups.maxCoeff() + 1;
    Eigen::VectorXd psz = Eigen::VectorXd::Zero(M);
    for (Eigen::Index j = 0; j < d.groups.size(); ++j) {
        psz(d.groups(j)) += 1.0;
    }

    for (Eigen::Index l = 0; l < en.get_lambda1s().size(); ++l) {
        const double l1 = en.get_lambda1s()(l);
        const ct::VectorXcd beta = en.get_coef_std().col(l);
        const ct::VectorXcd r = yc - Xs * beta;

        ct::VectorXcd sigma = ct::VectorXcd::Zero(M);
        for (Eigen::Index j = 0; j < beta.size(); ++j) {
            sigma(d.groups(j)) += beta(j);
        }

        for (Eigen::Index j = 0; j < beta.size(); ++j) {
            const ct::Scalar wbeta_j =
                sigma(d.groups(j)) / psz(d.groups(j));
            const ct::Scalar c_j = Xs.col(j).dot(r) - lambda2 * wbeta_j;
            if (std::abs(beta(j)) > 1e-9) {
                // c_j = lambda1 * beta_j/|beta_j| (+ the diagonal part of
                // the penalty already inside wbeta_j).
                const ct::Scalar phase = beta(j) / std::abs(beta(j));
                EXPECT_LT(std::abs(c_j - l1 * phase), 1e-6 * (1.0 + l1))
                    << "active KKT violated at (l=" << l << ", j=" << j
                    << ")";
            } else {
                EXPECT_LE(std::abs(c_j), l1 * (1.0 + 1e-9) + 1e-7)
                    << "inactive KKT violated at (l=" << l << ", j=" << j
                    << ")";
            }
        }
    }
}

// The text of the std::invalid_argument that a fit throws, or "(accepted)".
template <class Fit>
std::string refusal_of(Fit&& fit) {
    try {
        fit();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(accepted)";
}

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr double inf_value = std::numeric_limits<double>::infinity();

}  // namespace

// ---------------------------------------------------------------------------
// InformedElasticNet (CCD path solver)
// ---------------------------------------------------------------------------

TEST(InformedElasticNetTest, ComplexKKTFixedPoint) {
    // The CD fixed point must satisfy the complex IEN KKT conditions with
    // the modified correlation c_j = x_j^H r - lambda2 (W beta)_j on the
    // solver scale: active coordinates phase-aligned at |c_j| = lambda1,
    // inactive within the lambda1 ball.
    const auto d = make_grouped_data(48, 4, 4, 91);
    const double lambda2 = 0.7;

    ct::MatrixXcd Xs;
    ct::VectorXcd yc;
    to_solver_scale(d.X, d.y, Xs, yc);

    // Anchor the grid at the true c_max of the solver scale.
    const double c_max = (Xs.adjoint() * yc).cwiseAbs().maxCoeff();
    ct::VectorXd grid(3);
    grid << 0.6 * c_max, 0.3 * c_max, 0.1 * c_max;

    ms::InformedElasticNet en;
    en.fit(d.X, d.y, lambda2, d.groups, grid, /*max_iter=*/200000,
           /*tol=*/1e-10);
    ASSERT_TRUE(en.get_converged());

    expect_kkt(d, lambda2, Xs, yc, en);
}

// Without an intercept the fit solves the problem on the columns as they are, scaled to norm 1, and on y as it
// is. The columns and y carry a mean here, so the two fits differ. The default is the fit with an intercept.
TEST(InformedElasticNetTest, WithoutAnInterceptNothingIsCentered) {
    for (auto d : {make_grouped_data(48, 4, 4, 92), make_grouped_data(14, 6, 4, 93)}) {
        SCOPED_TRACE("n = " + std::to_string(d.X.rows()));
        d.X.array() += ct::Scalar(0.8, -0.3);
        d.y.array() += ct::Scalar(1.0, 0.5);
        const ct::MatrixXcd Xs = d.X * d.X.colwise().norm().cwiseInverse().asDiagonal();
        const double c_max = (Xs.adjoint() * d.y).cwiseAbs().maxCoeff();
        ct::VectorXd grid(3);
        grid << 0.6 * c_max, 0.3 * c_max, 0.1 * c_max;

        ms::InformedElasticNet without, with, by_default;
        without.fit(d.X, d.y, 0.7, d.groups, grid, 200000, 1e-10, 0.0, 1.0, -1, /*intercept=*/false);
        with.fit(d.X, d.y, 0.7, d.groups, grid, 200000, 1e-10, 0.0, 1.0, -1, /*intercept=*/true);
        by_default.fit(d.X, d.y, 0.7, d.groups, grid, 200000, 1e-10);
        ASSERT_TRUE(without.get_converged());
        expect_kkt(d, 0.7, Xs, d.y, without);
        EXPECT_EQ(without.get_intercepts().cwiseAbs().maxCoeff(), 0.0);
        EXPECT_TRUE(without.predict(d.X).isApprox(d.X * without.get_coef(), 1e-12));
        EXPECT_FALSE(without.get_coef().isApprox(with.get_coef(), 1e-3));
        EXPECT_TRUE(by_default.get_coef().cwiseEqual(with.get_coef()).all());
        EXPECT_GT(with.get_intercepts().cwiseAbs().minCoeff(), 0.0);
    }
}

TEST(InformedElasticNetTest, RealDegenerateStaysReal) {
    // Real-valued input (zero imaginary parts) must produce an essentially
    // real coefficient path, and one that solves the real problem: the phase
    // beta_j / |beta_j| of the KKT conditions is then the sign of beta_j.
    auto d = make_grouped_data(40, 3, 4, 17);
    d.X = d.X.real().cast<ct::Scalar>();
    d.y = d.y.real().cast<ct::Scalar>();

    ct::MatrixXcd Xs;
    ct::VectorXcd yc;
    to_solver_scale(d.X, d.y, Xs, yc);
    const double c_max = (Xs.adjoint() * yc).cwiseAbs().maxCoeff();
    ct::VectorXd grid(4);
    grid << 0.8 * c_max, 0.4 * c_max, 0.2 * c_max, 0.1 * c_max;

    ms::InformedElasticNet en;
    en.fit(d.X, d.y, 0.5, d.groups, grid, /*max_iter=*/200000,
           /*tol=*/1e-10);
    ASSERT_TRUE(en.get_converged());
    expect_kkt(d, 0.5, Xs, yc, en);
    EXPECT_LT(en.get_coef_std().imag().cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_GT(en.get_coef_std().real().cwiseAbs().maxCoeff(), 0.0)
        << "path must be nontrivial for the realness check to mean much";
}

TEST(InformedElasticNetTest, WarmStartLeavesFixedPointUnchanged) {
    // Warm-starting from a neighboring lambda2 must converge to the same
    // (unique, strictly convex for lambda2 > 0 on the group support) fixed
    // point as a cold start.
    const auto d = make_grouped_data(40, 3, 4, 55);
    ct::MatrixXcd Xs;
    ct::VectorXcd yc;
    to_solver_scale(d.X, d.y, Xs, yc);
    const double c_max = (Xs.adjoint() * yc).cwiseAbs().maxCoeff();
    ct::VectorXd grid(4);
    grid << 0.7 * c_max, 0.35 * c_max, 0.15 * c_max, 0.08 * c_max;

    ms::InformedElasticNet a;
    a.fit(d.X, d.y, 0.4, d.groups, grid);
    const ct::MatrixXcd warm = a.get_coef_std();

    ms::InformedElasticNet cold, warmed;
    cold.fit(d.X, d.y, 0.9, d.groups, grid);
    warmed.set_warm_start(&warm);
    warmed.fit(d.X, d.y, 0.9, d.groups, grid);

    EXPECT_LT((cold.get_coef_std() - warmed.get_coef_std()).cwiseAbs().maxCoeff(),
              1e-5);
    EXPECT_LE(warmed.get_num_sweeps(), cold.get_num_sweeps())
        << "warm start must not increase the sweep count";

    // Started from its own solution the fit has nothing left to do
    const ct::MatrixXcd solution = cold.get_coef_std();
    ms::InformedElasticNet restarted;
    restarted.set_warm_start(&solution);
    restarted.fit(d.X, d.y, 0.9, d.groups, grid);
    EXPECT_LE(2 * restarted.get_num_sweeps(), cold.get_num_sweeps())
        << "a warm start from the solution must save sweeps";
}

/** @brief A warm start belongs to one fit, also when that fit throws: a matrix of a wrong size is refused once and
 *  the next fit runs, and a warm start whose fit was refused for another input does not reach the next fit. */
TEST(InformedElasticNetTest, AFitThatThrowsClearsItsWarmStart) {
    const auto d = make_grouped_data(40, 3, 4, 55);
    const ct::VectorXd grid = ct::VectorXd::LinSpaced(4, 2.0, 0.5);
    const auto refusal_of = [](auto&& fit) -> std::string {
        try {
            fit();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(no std::invalid_argument)";
    };

    ms::InformedElasticNet cold;
    cold.fit(d.X, d.y, 0.9, d.groups, grid);
    const ct::MatrixXcd solution = cold.get_coef_std();
    const ct::MatrixXcd wrong = ct::MatrixXcd::Zero(d.X.cols() + 1, 2);
    const std::string text = "InformedElasticNet: the warm-start matrix must be p x k with k >= 1, on the "
                             "standardized scale of the solver.";
    ms::InformedElasticNet en;
    en.set_warm_start(&wrong);
    EXPECT_EQ(refusal_of([&] { en.fit(d.X, d.y, 0.9, d.groups, grid); }), text);
    EXPECT_EQ(refusal_of([&] { en.fit(d.X, d.y, 0.9, d.groups, grid); }), "(no std::invalid_argument)");

    // A refused id, then a cold start: the sweeps of the first fit, where the solution would save most of them
    Eigen::VectorXi bad_groups = d.groups;
    bad_groups(5) = -1;
    en.set_warm_start(&solution);
    EXPECT_EQ(refusal_of([&] { en.fit(d.X, d.y, 0.9, bad_groups, grid); }),
              "InformedElasticNet: the group ids must run from 0 to M - 1 without gaps. Got: id = -1, M = 3");
    en.fit(d.X, d.y, 0.9, d.groups, grid);
    EXPECT_EQ(en.get_num_sweeps(), cold.get_num_sweeps());
    EXPECT_TRUE((en.get_coef_std().array() == solution.array()).all());
}

// predict() refuses a design with another number of columns than the fit, with both counts, also before a fit.
TEST(InformedElasticNetTest, PredictRefusesAnotherNumberOfColumns) {
    const auto d = make_grouped_data(40, 3, 4, 56);
    const ct::VectorXd grid = ct::VectorXd::LinSpaced(4, 2.0, 0.5);
    const auto refusal_of = [](const ms::InformedElasticNet& en, const ct::MatrixXcd& X_new) -> std::string {
        try {
            en.predict(X_new);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(no std::invalid_argument)";
    };
    const std::string text =
        "InformedElasticNet: predict(): X_new must have one column per coefficient of the fit. Got: ";

    ms::InformedElasticNet en;
    EXPECT_EQ(refusal_of(en, d.X), text + "12 columns and 0 coefficients.");
    en.fit(d.X, d.y, 0.9, d.groups, grid);
    EXPECT_EQ(refusal_of(en, d.X.leftCols(11)), text + "11 columns and 12 coefficients.");
    EXPECT_EQ(refusal_of(en, random_complex(5, 13, 57)), text + "13 columns and 12 coefficients.");
    const ct::MatrixXcd predictions = en.predict(d.X.topRows(7));
    EXPECT_EQ(predictions.rows(), 7);
    EXPECT_EQ(predictions.cols(), en.get_coef().cols());
}

TEST(InformedElasticNetTest, TruncationRulesAndValidation) {
    const auto d = make_grouped_data(30, 3, 3, 77);
    ct::MatrixXcd Xs;
    ct::VectorXcd yc;
    to_solver_scale(d.X, d.y, Xs, yc);
    const double c_max = (Xs.adjoint() * yc).cwiseAbs().maxCoeff();

    // dfmax = 1: the path must stop right after the support first exceeds
    // one variable, and constant-extend beyond.
    ct::VectorXd grid = ct::VectorXd::LinSpaced(12, 0.05, 0.95) * c_max;
    ms::InformedElasticNet en;
    en.fit(d.X, d.y, 0.3, d.groups, grid, 100000, 1e-7,
           /*fdev=*/0.0, /*devmax=*/1.0, /*dfmax=*/1);
    EXPECT_LT(en.get_num_computed(), grid.size());
    EXPECT_TRUE(en.is_stopped_on_dfmax());
    const Eigen::Index nc = en.get_num_computed();
    for (Eigen::Index l = nc; l < grid.size(); ++l) {
        EXPECT_TRUE(
            en.get_coef_std().col(l).isApprox(en.get_coef_std().col(nc - 1), 0.0))
            << "truncated column " << l << " must constant-extend";
    }

    // The two deviance rules: the path ends at the first point behind the first one whose deviance ratio
    // exceeds devmax, or gains less than fdev of itself. The full path says which point that is.
    ms::InformedElasticNet full;
    full.fit(d.X, d.y, 0.3, d.groups, grid);
    ASSERT_EQ(full.get_num_computed(), grid.size());
    ct::VectorXd ratios(grid.size());
    for (Eigen::Index l = 0; l < grid.size(); ++l) {
        ratios(l) = 1.0 - (yc - Xs * full.get_coef_std().col(l)).squaredNorm() / yc.squaredNorm();
    }
    const double devmax = 0.8, fdev = 0.05;
    Eigen::Index above_devmax = 1, small_gain = 1;
    while (above_devmax < grid.size() - 1 && ratios(above_devmax) <= devmax) { ++above_devmax; }
    while (small_gain < grid.size() - 1 &&
           ratios(small_gain) - ratios(small_gain - 1) >= fdev * ratios(small_gain)) { ++small_gain; }
    ASSERT_GT(above_devmax, 1);
    ASSERT_LT(above_devmax, grid.size() - 1);
    ASSERT_GT(small_gain, 1);
    ASSERT_LT(small_gain, grid.size() - 1);
    ASSERT_NE(above_devmax, small_gain);

    ms::InformedElasticNet on_devmax, on_fdev;
    on_devmax.fit(d.X, d.y, 0.3, d.groups, grid, 100000, 1e-7, /*fdev=*/0.0, devmax);
    on_fdev.fit(d.X, d.y, 0.3, d.groups, grid, 100000, 1e-7, fdev, /*devmax=*/1.0);
    EXPECT_EQ(on_devmax.get_num_computed(), above_devmax + 1);
    EXPECT_EQ(on_fdev.get_num_computed(), small_gain + 1);
    EXPECT_FALSE(on_devmax.is_stopped_on_dfmax());
    EXPECT_FALSE(on_fdev.is_stopped_on_dfmax());

    // Validation throws.
    ms::InformedElasticNet bad;
    ct::VectorXd ok_grid(1);
    ok_grid << 0.5 * c_max;
    Eigen::VectorXi bad_groups = d.groups;
    bad_groups(0) = 99;  // non-contiguous
    EXPECT_THROW(bad.fit(d.X, d.y, 0.5, bad_groups, ok_grid),
                 std::invalid_argument);
    EXPECT_THROW(bad.fit(d.X, d.y, -1.0, d.groups, ok_grid),
                 std::invalid_argument);
    ct::VectorXd zero_grid(1);
    zero_grid << 0.0;  // lambda1 = 0 backbone is refused
    EXPECT_THROW(bad.fit(d.X, d.y, 0.5, d.groups, zero_grid),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------
// InformedElasticNetCV (2D CV wrapper)
// ---------------------------------------------------------------------------

TEST(InformedElasticNetCVTest, DeterministicProfiledSelection) {
    const auto d = make_grouped_data(60, 4, 4, 123);

    ms::InformedElasticNetCV cv_a, cv_b;
    cv_a.fit(d.X, d.y, d.groups, /*n_folds=*/5, /*n_lambda2=*/20,
             /*lambda2_ratio=*/1e4, /*n_lambda1=*/15,
             /*lambda1_min_ratio=*/-1.0, /*seed=*/7);
    cv_b.fit(d.X, d.y, d.groups, 5, 20, 1e4, 15, -1.0, 7);

    // Same seed => identical curves and picks (the level-1 warm-start
    // residual rebuild keeps the scan run-to-run deterministic).
    EXPECT_TRUE(cv_a.get_cv_mse().isApprox(cv_b.get_cv_mse(), 0.0));
    EXPECT_DOUBLE_EQ(cv_a.get_cv_min(), cv_b.get_cv_min());
    EXPECT_DOUBLE_EQ(cv_a.get_cv_1se(), cv_b.get_cv_1se());

    // Structural contracts: ascending lambda2 grid, 1SE at or above min,
    // profiled lambda1 on the shared path, ragged path lengths within K1.
    EXPECT_GE(cv_a.get_cv_1se(), cv_a.get_cv_min());
    EXPECT_GE(cv_a.get_index_1se(), cv_a.get_index_min());
    for (Eigen::Index k = 1; k < cv_a.get_lambdas().size(); ++k) {
        EXPECT_GT(cv_a.get_lambdas()(k), cv_a.get_lambdas()(k - 1));
    }
    for (Eigen::Index k = 0; k < cv_a.get_path_lengths().size(); ++k) {
        EXPECT_GE(cv_a.get_path_lengths()(k), 1);
        EXPECT_LE(cv_a.get_path_lengths()(k), cv_a.get_lambda1s().size());
    }

    // Diagnostics surface: n=60, 5 folds -> n_train_min=48, cap 38 > p=16,
    // so the run is LOW-DIMENSIONAL with the cap inert.
    const auto diag = cv_a.get_diagnostics();
    EXPECT_TRUE(diag.ran);
    EXPECT_TRUE(diag.low_dimensional);
    EXPECT_EQ(diag.support_cap, 38);
}

TEST(InformedElasticNetCVTest, ValidationThrows) {
    const auto d = make_grouped_data(30, 3, 3, 11);
    ms::InformedElasticNetCV cv;
    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, /*n_folds=*/1),
                 std::invalid_argument);
    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, 5, /*n_lambda2=*/0),
                 std::invalid_argument);
    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, 5, 10, /*lambda2_ratio=*/-1.0),
                 std::invalid_argument);
    EXPECT_THROW(cv.get_cv_min(), std::logic_error);  // not fitted
}

// A fit drops the earlier fit first: a refit that throws, before or after its
// checks, leaves no fit behind. A training fold below two rows is refused
// before the reference scan and the fold fits, with the text of InformedElasticNetCV.
TEST(InformedElasticNetCVTest, ARefitThatThrowsLeavesNoEarlierFit) {
    const auto d = make_grouped_data(30, 3, 3, 41);
    // y orthogonal to every centered column (Hermitian products): degenerate grid anchor after the checks
    ct::MatrixXcd X_orth(4, 2);
    X_orth.col(0) << 1.0, 1.0, -1.0, -1.0;
    X_orth.col(1) << 1.0, -1.0, -1.0, 1.0;
    X_orth *= ct::Scalar(0.6, 0.8);
    ct::VectorXcd y_orth(4);
    y_orth << 1.0, -1.0, 1.0, -1.0;
    y_orth *= ct::Scalar(0.0, 1.0);
    Eigen::VectorXi groups_orth(2);
    groups_orth << 0, 1;

    ms::InformedElasticNetCV ien;
    ien.fit(d.X, d.y, d.groups, 5, 10, 1e3, 30, -1.0, 9);
    const double kept = ien.get_cv_min();
    EXPECT_THROW(ien.fit(d.X, d.y, d.groups, /*n_folds=*/1), std::invalid_argument);
    EXPECT_THROW(ien.get_cv_min(), std::logic_error);
    EXPECT_EQ(ien.get_lambdas().size(), 0);

    ien.fit(d.X, d.y, d.groups, 5, 10, 1e3, 30, -1.0, 9);
    EXPECT_EQ(ien.get_cv_min(), kept);
    ien.fit(d.X, d.y, d.groups, 5, 10, 1e3, 30, -1.0, 9, /*max_iter=*/1);
    EXPECT_GT(ien.get_num_nonconverged(), 0);
    EXPECT_THROW(ien.fit(X_orth, y_orth, groups_orth, 2, 3), std::runtime_error);
    EXPECT_EQ(ien.get_num_nonconverged(), 0);
    EXPECT_THROW(ien.get_cv_min(), std::logic_error);
    EXPECT_THROW(ien.get_lambda1_at_1se(), std::logic_error);
    EXPECT_EQ(ien.get_lambdas().size(), 0);
    EXPECT_EQ(ien.get_lambda1s().size(), 0);
    EXPECT_EQ(ien.get_cv_mse_full().size(), 0);
    EXPECT_EQ(ien.get_path_lengths().size(), 0);
    EXPECT_EQ(ien.get_index_min(), 0);

    try {
        ien.fit(d.X.topRows(3), d.y.head(3), d.groups, 2);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()), "InformedElasticNetCV: fit(): the smallest training fold, n - ceil(n / "
                                         "n_folds) rows, must have >= 2 rows. Got: n = 3, n_folds = 2, so 1.");
    }
}

// Every getter of the object reads as on one that was never fitted.
void expect_the_state_before_a_fit(const ms::InformedElasticNetCV& cv, const std::string& when) {
    SCOPED_TRACE(when);
    const ms::InformedElasticNetCV fresh;
    EXPECT_EQ(cv.get_lambdas().size(), fresh.get_lambdas().size());
    EXPECT_EQ(cv.get_lambda1s().size(), fresh.get_lambda1s().size());
    EXPECT_EQ(cv.get_path_lengths().size(), fresh.get_path_lengths().size());
    EXPECT_EQ(cv.get_cv_mse().size(), fresh.get_cv_mse().size());
    EXPECT_EQ(cv.get_cv_sem().size(), fresh.get_cv_sem().size());
    EXPECT_EQ(cv.get_lambda1_profile().size(), fresh.get_lambda1_profile().size());
    EXPECT_EQ(cv.get_cv_mse_full().rows(), fresh.get_cv_mse_full().rows());
    EXPECT_EQ(cv.get_cv_mse_full().cols(), fresh.get_cv_mse_full().cols());
    EXPECT_EQ(cv.get_index_min(), fresh.get_index_min());
    EXPECT_EQ(cv.get_index_1se(), fresh.get_index_1se());
    const auto record = cv.get_diagnostics(), none = fresh.get_diagnostics();
    EXPECT_FALSE(record.ran);
    EXPECT_EQ(record.seconds, none.seconds);
    EXPECT_EQ(record.num_profile_at_edge, none.num_profile_at_edge);
    EXPECT_EQ(cv.get_num_nonconverged(), 0);
    EXPECT_EQ(record.num_nonconverged, 0);
    EXPECT_EQ(record.support_cap, none.support_cap);
    EXPECT_EQ(record.low_dimensional, none.low_dimensional);
    EXPECT_EQ(record.dfmax_ratio, 0.0);
    EXPECT_EQ(record.grid_index, 0);
    EXPECT_EQ(record.grid_size, 0);
    EXPECT_FALSE(record.at_grid_edge || record.profile_at_edge || record.profile_at_support_cap);
    EXPECT_THROW(cv.get_cv_min(), std::logic_error);
    EXPECT_THROW(cv.get_cv_1se(), std::logic_error);
    EXPECT_THROW(cv.get_lambda1_at_min(), std::logic_error);
    EXPECT_THROW(cv.get_lambda1_at_1se(), std::logic_error);
}

// The group ids are read by the first fit of the reference scan, when both grids and the support cap are set.
TEST(InformedElasticNetCVTest, AThrowOfTheReferenceScanLeavesNothingBehind) {
    const auto d = make_grouped_data(30, 3, 3, 44);
    Eigen::VectorXi gap = d.groups, negative = d.groups;
    gap(0) = 99;
    negative(8) = -1;
    for (const Eigen::VectorXi& groups : {gap, negative}) {
        ms::InformedElasticNetCV cv;
        EXPECT_THROW(cv.fit(d.X, d.y, groups, 5, 6, 1e3, 6), std::invalid_argument);
        expect_the_state_before_a_fit(cv, "group ids with a gap or below 0");
    }
}

TEST(InformedElasticNetCVTest, ARefusedArgumentLeavesNothingBehind) {
    const auto d = make_grouped_data(30, 3, 3, 45);
    ms::InformedElasticNetCV cv;
    EXPECT_THROW(cv.fit(d.X, d.y.head(29), d.groups, 5, 6, 1e3, 6), std::invalid_argument);
    expect_the_state_before_a_fit(cv, "a response of 29 entries for 30 rows");
    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, 5, 6, 1e3, 6, -1.0, 0, /*max_iter=*/0), std::invalid_argument);
    expect_the_state_before_a_fit(cv, "no sweep");
}

TEST(InformedElasticNetCVTest, AThrowAfterACompletedFitDropsThatFitToo) {
    const auto d = make_grouped_data(30, 3, 3, 46);
    Eigen::VectorXi gap = d.groups;
    gap(0) = 99;
    const ct::VectorXcd constant = ct::VectorXcd::Constant(30, ct::Scalar(2.0, 1.0));
    ms::InformedElasticNetCV cv;
    const auto completes = [&] {
        cv.fit(d.X, d.y, d.groups, 5, 6, 1e3, 6);
        ASSERT_EQ(cv.get_lambdas().size(), 6);
        ASSERT_GT(cv.get_diagnostics().support_cap, 0);
    };
    completes();
    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, /*n_folds=*/1), std::invalid_argument);
    expect_the_state_before_a_fit(cv, "refused by the checks");
    completes();
    EXPECT_THROW(cv.fit(d.X, constant, d.groups, 5, 6, 1e3, 6), std::runtime_error);
    expect_the_state_before_a_fit(cv, "no anchor of the grids");
    completes();
    EXPECT_THROW(cv.fit(d.X, d.y, gap, 5, 6, 1e3, 6), std::invalid_argument);
    expect_the_state_before_a_fit(cv, "thrown by the reference scan");
    completes();
}

// The record says ran for a fit that completed, and for no other state: not before a fit, not after one that
// the checks refuse, that finds no anchor of its grids, or that throws in the reference scan.
TEST(InformedElasticNetCVTest, TheDiagnosticsSayRanAfterACompletedFitOnly) {
    const auto d = make_grouped_data(30, 3, 3, 43);
    Eigen::VectorXi gap = d.groups;
    gap(0) = 99;
    const ct::VectorXcd constant = ct::VectorXcd::Constant(30, ct::Scalar(2.0, 1.0));
    ms::InformedElasticNetCV cv;
    const auto completes = [&] { cv.fit(d.X, d.y, d.groups, 5, 6, 1e3, 6); };
    EXPECT_FALSE(cv.get_diagnostics().ran) << "before a fit";
    completes();
    EXPECT_TRUE(cv.get_diagnostics().ran);
    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, /*n_folds=*/1), std::invalid_argument);
    EXPECT_FALSE(cv.get_diagnostics().ran) << "refused by the checks";
    completes();
    EXPECT_THROW(cv.fit(d.X, constant, d.groups, 5, 6, 1e3, 6), std::runtime_error);
    EXPECT_FALSE(cv.get_diagnostics().ran) << "no anchor of the grids";
    completes();
    EXPECT_THROW(cv.fit(d.X, d.y, gap, 5, 6, 1e3, 6), std::invalid_argument);
    EXPECT_FALSE(cv.get_diagnostics().ran) << "thrown by the reference scan";
    completes();
    EXPECT_TRUE(cv.get_diagnostics().ran) << "a later fit stands on its own";
}

// The record belongs to one pick: its place on the lambda2 grid, and whether its lambda1 is the last fitted point of
// the path and the support cap ended that path. The data sets cover n > p and p > n.
TEST(InformedElasticNetCVTest, TheRecordDescribesThePickThatIsNamed) {
    const auto tall = make_grouped_data(60, 4, 4, 123), wide = make_grouped_data(24, 8, 4, 133);
    struct Case { const GroupedData& d; double ratio; bool at_edge; bool at_cap; };
    for (const Case& c : {Case{tall, 0.1, true, true}, Case{tall, 0.8, true, false}, Case{wide, 0.1, true, true},
                          Case{wide, 0.8, false, false}}) {
        SCOPED_TRACE("n = " + std::to_string(c.d.X.rows()) + ", ratio " + std::to_string(c.ratio));
        ms::InformedElasticNetCV cv;
        cv.fit(c.d.X, c.d.y, c.d.groups, 5, 20, 1e4, 15, -1.0, 7, 100000, 1e-7, c.ratio);
        ASSERT_NE(cv.get_index_1se(), cv.get_index_min());
        for (const bool one_se : {true, false}) {
            const auto record = cv.get_diagnostics(one_se);
            const Eigen::Index pick = one_se ? cv.get_index_1se() : cv.get_index_min();
            EXPECT_EQ(record.grid_index, pick);
            EXPECT_EQ(record.grid_size, 20);
            EXPECT_EQ(record.at_grid_edge, pick == 0 || pick == 19);
            EXPECT_EQ(record.profile_at_edge, c.at_edge);
            EXPECT_EQ(record.profile_at_support_cap, c.at_cap);
            EXPECT_EQ(record.dfmax_ratio, c.ratio);
        }
    }

    // The last value of a grid is an edge as well, but not where the deviance rules cut the grid short
    ms::Lambda2CVDiagnostics record;
    ms::record_grid_pick(record, 9, 10);
    EXPECT_TRUE(record.at_grid_edge);
    ms::record_grid_pick(record, 9, 10, /*upper_edge_benign=*/true);
    EXPECT_FALSE(record.at_grid_edge);
    EXPECT_TRUE(ms::boundary_pick_message(record, "CV_1SE_CCD", 1.0).empty());
}

// The CV runs at a tolerance of 1e-4 by default. Its curve then differs from that at 1e-7 in late digits, and the
// picks are the same grid points. The data sets cover n > p and p > n.
TEST(InformedElasticNetCVTest, TheTunerRunsAtItsOwnTolerance) {
    for (const auto& d : {make_grouped_data(60, 4, 4, 123), make_grouped_data(24, 8, 4, 133)}) {
        SCOPED_TRACE("n = " + std::to_string(d.X.rows()));
        ms::InformedElasticNetCV by_default, coarse, fine;
        by_default.fit(d.X, d.y, d.groups, 5, 20, 1e4, 15, -1.0, 7);
        coarse.fit(d.X, d.y, d.groups, 5, 20, 1e4, 15, -1.0, 7, 100000, 1e-4);
        fine.fit(d.X, d.y, d.groups, 5, 20, 1e4, 15, -1.0, 7, 100000, 1e-7);
        EXPECT_TRUE((by_default.get_cv_mse().array() == coarse.get_cv_mse().array()).all());
        EXPECT_FALSE((by_default.get_cv_mse().array() == fine.get_cv_mse().array()).all());
        EXPECT_TRUE(by_default.get_cv_mse().isApprox(fine.get_cv_mse(), 1e-2));
        EXPECT_EQ(by_default.get_index_1se(), fine.get_index_1se());
        EXPECT_EQ(by_default.get_index_min(), fine.get_index_min());
    }
}

TEST(InformedElasticNetCVTest, RefusesADesignWithoutColumnsAndANaNRatio) {
    const auto d = make_grouped_data(30, 3, 3, 12);
    ms::InformedElasticNetCV cv;
    const ct::MatrixXcd no_columns(30, 0);
    const Eigen::VectorXi no_groups(0);
    EXPECT_THROW(cv.fit(no_columns, d.y, no_groups, 5, 10), std::invalid_argument);

    EXPECT_THROW(cv.fit(d.X, d.y, d.groups, 5, 10, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}

// Both grids start at the largest correlation of a column of norm 1 with y: of the centered data with an intercept,
// and of the data as they are without one. The columns and y carry a mean here, so the two differ.
TEST(InformedElasticNetCVTest, TheGridsAreAnchoredOnTheDataOfTheFit) {
    for (auto d : {make_grouped_data(30, 3, 3, 17), make_grouped_data(14, 6, 4, 18)}) {
        SCOPED_TRACE("n = " + std::to_string(d.X.rows()));
        d.X.array() += ct::Scalar(0.8, -0.3);
        d.y.array() += ct::Scalar(1.0, 0.5);
        ct::MatrixXcd centered;
        ct::VectorXcd y_centered;
        to_solver_scale(d.X, d.y, centered, y_centered);
        const ct::MatrixXcd as_given = d.X * d.X.colwise().norm().cwiseInverse().asDiagonal();
        const double with = (centered.adjoint() * y_centered).cwiseAbs().maxCoeff();
        const double without = (as_given.adjoint() * d.y).cwiseAbs().maxCoeff();
        ASSERT_GT(std::abs(with - without), 0.01 * with);
        for (const auto& [intercept, largest] : {std::pair{true, with}, std::pair{false, without}}) {
            ms::InformedElasticNetCV cv;
            cv.fit(d.X, d.y, d.groups, 4, 5, 1e3, 6, 0.1, 3, 100000, 1e-4, 0.8, intercept);
            EXPECT_NEAR(cv.get_lambdas()(4), largest, 1e-9 * largest);
            EXPECT_NEAR(cv.get_lambdas()(0), 1e-3 * largest, 1e-12 * largest);
            EXPECT_NEAR(cv.get_lambda1s()(0), largest, 1e-9 * largest);
            EXPECT_NEAR(cv.get_lambda1s()(5), 0.1 * largest, 1e-10 * largest);
        }
    }
}

// No test of the classes holds a unit. X times 2^-60 moves no pick. With y times 2^-60 both grids and the fit at a
// given lambda2 are 2^-60 times the ones before. The pick is not, because the lambda2 of the criterion has no unit.
TEST(InformedElasticNetCVTest, TheUnitsOfXMoveNoPickAndTheGridsFollowThoseOfY) {
    const double tiny = 0x1p-60;
    for (const auto& d : {make_grouped_data(40, 3, 4, 19), make_grouped_data(14, 6, 4, 20)}) {
        const ct::MatrixXcd X_tiny = tiny * d.X;
        const ct::VectorXcd y_tiny = tiny * d.y;
        for (const bool intercept : {true, false}) {
            SCOPED_TRACE("n = " + std::to_string(d.X.rows()) + ", intercept " + std::to_string(intercept));
            const auto cv_of = [&](const ct::MatrixXcd& X, const ct::VectorXcd& y) {
                ms::InformedElasticNetCV cv;
                cv.fit(X, y, d.groups, 4, 15, 1e4, 10, -1.0, 5, 100000, 1e-4, 0.8, intercept);
                return cv;
            };
            const auto cv = cv_of(d.X, d.y), cv_X = cv_of(X_tiny, d.y), cv_y = cv_of(d.X, y_tiny);
            EXPECT_NEAR(cv_X.get_cv_1se(), cv.get_cv_1se(), 1e-9 * cv.get_cv_1se());
            EXPECT_NEAR(cv_X.get_cv_min(), cv.get_cv_min(), 1e-9 * cv.get_cv_min());
            EXPECT_TRUE((cv_y.get_lambdas() / tiny).isApprox(cv.get_lambdas(), 1e-9));
            EXPECT_TRUE((cv_y.get_lambda1s() / tiny).isApprox(cv.get_lambda1s(), 1e-9));

            ms::InformedElasticNet en, en_X, en_y;
            const ct::VectorXd grid = cv.get_lambda1s(), grid_tiny = tiny * grid;
            en.fit(d.X, d.y, 0.7, d.groups, grid, 100000, 1e-7, 0.0, 1.0, -1, intercept);
            en_X.fit(X_tiny, d.y, 0.7, d.groups, grid, 100000, 1e-7, 0.0, 1.0, -1, intercept);
            en_y.fit(d.X, y_tiny, 0.7, d.groups, grid_tiny, 100000, 1e-7, 0.0, 1.0, -1, intercept);
            EXPECT_GT(en.get_coef_std().cwiseAbs().maxCoeff(), 0.1);
            EXPECT_TRUE(en_X.get_coef_std().isApprox(en.get_coef_std(), 1e-12));
            EXPECT_TRUE((en_y.get_coef_std() / tiny).isApprox(en.get_coef_std(), 1e-12));
        }
    }
}

// With an intercept a constant column keeps the coefficient 0 in every unit, also beside active columns of its group
// and at lambda2 = 0, and also from a warm start that holds another value. A constant y anchors no grid.
TEST(InformedElasticNetCVTest, WhatIsConstantIsSeenInEveryUnit) {
    for (auto d : {make_grouped_data(40, 3, 4, 21), make_grouped_data(14, 6, 4, 22)}) {
        const Eigen::Index n = d.X.rows();
        const ct::VectorXd grid = ct::VectorXd::LinSpaced(4, 2.0, 0.2);
        const ct::MatrixXcd warm = ct::MatrixXcd::Constant(d.X.cols(), 1, ct::Scalar(1.0, 1.0));
        double pick = 0.0;
        for (const double unit : {1.0, 0x1p-60, 1e9}) {
            SCOPED_TRACE("n = " + std::to_string(n) + ", unit " + std::to_string(unit));
            d.X.col(1).setConstant(unit * ct::Scalar(0.1, 0.7));
            for (const double lambda2 : {0.0, 20.0}) {
                ms::InformedElasticNet en;
                en.set_warm_start(&warm);
                en.fit(d.X, d.y, lambda2, d.groups, grid);
                EXPECT_TRUE(en.get_converged());
                EXPECT_EQ(en.get_coef().row(1).cwiseAbs().maxCoeff(), 0.0);
                EXPECT_GT(std::abs(en.get_coef()(0, 3)), 0.05);
            }
            ms::InformedElasticNetCV cv;
            cv.fit(d.X, d.y, d.groups, 4, 10, 1e4, 8);
            if (pick == 0.0) { pick = cv.get_cv_1se(); }
            EXPECT_NEAR(cv.get_cv_1se(), pick, 1e-9 * pick) << "the constant column has no part in the pick";

            const ct::VectorXcd constant = ct::VectorXcd::Constant(n, unit * ct::Scalar(0.1, 0.7));
            EXPECT_THROW(cv.fit(d.X, constant, d.groups, 4, 10, 1e4, 8), std::runtime_error);
            EXPECT_NO_THROW(cv.fit(d.X, constant, d.groups, 4, 10, 1e4, 8, -1.0, 0, 100000, 1e-4, 0.8,
                                   /*intercept=*/false));
        }
        // A y of the scale 1 around the mean 1e9 is not constant: the intercept takes the mean, and the pick stays
        ms::InformedElasticNetCV cv, cv_far;
        cv.fit(d.X, d.y, d.groups, 4, 10, 1e4, 8);
        cv_far.fit(d.X, (d.y.array() + ct::Scalar(1e9, 0.0)).matrix(), d.groups, 4, 10, 1e4, 8);
        EXPECT_NEAR(cv_far.get_cv_1se(), cv.get_cv_1se(), 1e-5 * cv.get_cv_1se());

        const ct::VectorXcd y = 1e-100 * d.y;
        EXPECT_EQ(refusal_of([&] { cv.fit(d.X, y, d.groups, 4, 10, 1e4, 8, 1e-300); }).rfind(
                      "InformedElasticNetCV: fit(): the smallest value of a grid underflows to 0.", 0), 0u);
    }
}

// The intercept takes the mean of a column, also one of 1e9 deviations: the column keeps its coefficient, and the CV
// runs with the anchor and the pick of the column without that mean.
TEST(InformedElasticNetCVTest, AColumnWithALargeMeanKeepsItsCoefficient) {
    const ct::VectorXd grid = ct::VectorXd::LinSpaced(4, 2.0, 0.2);
    int active = 0;
    for (const double mean : {5e7, 6e7, 1e9}) {
        for (unsigned seed = 100; seed < 130; seed += 3) {
            for (const auto& d : {make_grouped_data(40, 3, 4, seed), make_grouped_data(14, 6, 4, seed)}) {
                SCOPED_TRACE("n = " + std::to_string(d.X.rows()) + ", mean " + std::to_string(mean) + ", seed " +
                             std::to_string(seed));
                ct::MatrixXcd far = d.X;
                far.col(0).array() += ct::Scalar(mean, 0.0);
                ms::InformedElasticNet en, en_far;
                en.fit(d.X, d.y, 0.7, d.groups, grid);
                en_far.fit(far, d.y, 0.7, d.groups, grid);
                if (std::abs(en.get_coef()(0, 3)) > 0.05) { ++active; }
                EXPECT_TRUE(en_far.get_coef().isApprox(en.get_coef(), 1e-5));

                ms::InformedElasticNetCV cv, cv_far;
                cv.fit(d.X, d.y, d.groups, 4, 6, 1e4, 6);
                ASSERT_NO_THROW(cv_far.fit(far, d.y, d.groups, 4, 6, 1e4, 6));
                EXPECT_TRUE(cv_far.get_lambdas().isApprox(cv.get_lambdas(), 1e-5));
                EXPECT_NEAR(cv_far.get_cv_1se(), cv.get_cv_1se(), 1e-5 * cv.get_cv_1se());
            }
        }
    }

    EXPECT_GT(active, 50) << "of 60 fits";

    // A mean of 1e8 in y beside one of 1e8 in the column: each is centered before they are multiplied
    const auto d = make_grouped_data(40, 3, 4, 100);
    ct::MatrixXcd far = d.X;
    far.col(0).array() += ct::Scalar(1e8, 0.0);
    ms::InformedElasticNetCV cv, cv_far;
    cv.fit(d.X, d.y, d.groups, 4, 6, 1e4, 6);
    cv_far.fit(far, (d.y.array() + ct::Scalar(1e8, 0.0)).matrix(), d.groups, 4, 6, 1e4, 6);
    EXPECT_TRUE(cv_far.get_lambdas().isApprox(cv.get_lambdas(), 1e-5));
}

// A y that is orthogonal to every column up to rounding anchors no grid. That needs n > p, because p > n random
// columns span every y.
TEST(InformedElasticNetCVTest, AResponseOrthogonalUpToRoundingIsRefused) {
    const auto d = make_grouped_data(40, 3, 3, 23);
    ct::MatrixXcd span(40, 10);
    span << ct::MatrixXcd::Ones(40, 1), d.X;
    const ct::MatrixXcd basis = Eigen::HouseholderQR<ct::MatrixXcd>(span).householderQ() *
                                ct::MatrixXcd::Identity(40, 10);
    ct::VectorXcd y = random_complex(40, 1, 24).col(0);
    for (int round = 0; round < 3; ++round) { y -= (basis * (basis.adjoint() * y)).eval(); }
    ASSERT_GT((d.X.adjoint() * y).cwiseAbs().maxCoeff(), 0.0) << "rounding is left";
    for (const bool intercept : {true, false}) {
        ms::InformedElasticNetCV cv;
        EXPECT_THROW(cv.fit(d.X, y, d.groups, 4, 6, 1e4, 6, -1.0, 0, 100000, 1e-4, 0.8, intercept),
                     std::runtime_error);
    }
}

// Both grids have two values or more, lambda2_ratio lies above 1, lambda1_min_ratio in (0, 1) or below 0 for the
// automatic one, and a tolerance is positive and finite. A refusal says the value.
TEST(InformedElasticNetCVTest, TheGridsAndTheToleranceAreChecked) {
    const auto d = make_grouped_data(30, 3, 3, 14);
    ms::InformedElasticNetCV cv;
    const auto fit = [&](Eigen::Index n_lambda2, double lambda2_ratio, Eigen::Index n_lambda1, double lambda1_ratio,
                         double tol = 1e-4) {
        return refusal_of([&] {
            cv.fit(d.X, d.y, d.groups, 5, n_lambda2, lambda2_ratio, n_lambda1, lambda1_ratio, 0, 100, tol);
        });
    };
    const std::string who = "InformedElasticNetCV: fit(): ";
    EXPECT_EQ(fit(2, 1e4, 2, -1.0), "(accepted)");
    EXPECT_EQ(cv.get_cv_mse_full().size(), 4);
    EXPECT_EQ(fit(6, 1.5, 6, 0.5), "(accepted)");
    for (const Eigen::Index values : {1, 0, -2}) {
        const std::string text = who + "n_lambda1 and n_lambda2 must be >= 2. Got: n_lambda1 = ";
        EXPECT_EQ(fit(values, 1e4, 6, -1.0), text + "6, n_lambda2 = " + std::to_string(values));
        EXPECT_EQ(fit(6, 1e4, values, -1.0), text + std::to_string(values) + ", n_lambda2 = 6");
    }
    for (const auto& [ratio, got] : {std::pair{1.0, "1"}, std::pair{0.5, "0.5"}, std::pair{0.0, "0"},
                                     std::pair{-1.0, "-1"}, std::pair{nan_value, "NaN"}, std::pair{inf_value, "Inf"}}) {
        EXPECT_EQ(fit(6, ratio, 6, -1.0), who + "lambda2_ratio must be finite and > 1. Got: " + got);
    }
    for (const auto& [ratio, got] : {std::pair{0.0, "0"}, std::pair{1.0, "1"}, std::pair{10.0, "10"},
                                     std::pair{nan_value, "NaN"}, std::pair{inf_value, "Inf"},
                                     std::pair{0x1p-1023, "1.1125369292536007e-308"}}) {
        EXPECT_EQ(fit(6, 1e4, 6, ratio),
                  who + "lambda1_min_ratio must be in (0, 1) and at least 2.2250738585072014e-308, or negative for the "
                        "automatic one. Got: " + got);
    }
    EXPECT_EQ(fit(6, 1e4, 6, 0x1p-1022), "(accepted)") << "the smallest ratio";
    ct::VectorXd grid(1);
    grid << 0.5;
    ms::InformedElasticNet en;
    for (const auto& [tol, got] : {std::pair{0.0, "0"}, std::pair{-1e-4, "-0.0001"}, std::pair{nan_value, "NaN"},
                                   std::pair{inf_value, "Inf"}}) {
        const std::string text = std::string("tol must be positive and finite. Got: ") + got;
        EXPECT_EQ(fit(6, 1e4, 6, -1.0, tol), who + text);
        EXPECT_EQ(refusal_of([&] { en.fit(d.X, d.y, 0.5, d.groups, grid, 100, tol); }), "InformedElasticNet: " + text);
    }
    EXPECT_EQ(refusal_of([&] { en.fit(d.X, d.y, 0.5, d.groups, grid); }), "(accepted)");
}

// The CV counts the fits that stopped at max_iter, on the full data and on every fold, in its getter and in the
// record of both picks. The count is that of the same fits outside the class: each path starts from the one of the
// lambda2 before, and a fold runs the path lengths of the full data.
TEST(InformedElasticNetCVTest, CountsTheFitsWithoutConvergence) {
    const int n_folds = 4;
    for (const auto& d : {make_grouped_data(30, 3, 3, 15), make_grouped_data(14, 6, 4, 16)}) {
        const Eigen::Index n = d.X.rows();
        for (const bool intercept : {true, false}) {
            ms::InformedElasticNetCV cv;  // refitted, so a count of the earlier fit must not stay
            EXPECT_EQ(cv.get_num_nonconverged(), 0) << "before a fit";
            for (const int max_iter : {1, 3, 100000}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", intercept " + std::to_string(intercept) + ", max_iter " +
                             std::to_string(max_iter));
                cv.fit(d.X, d.y, d.groups, n_folds, 6, 1e3, 8, -1.0, /*seed=*/3, max_iter, 1e-4, /*dfmax_ratio=*/0.0,
                       intercept);

                Eigen::Index on_full_data = 0, on_folds = 0;
                const auto scan = [&](const ct::MatrixXcd& X, const ct::VectorXcd& y, Eigen::Index& count, bool full) {
                    ct::MatrixXcd warm;
                    for (Eigen::Index k = 0; k < cv.get_lambdas().size(); ++k) {
                        ms::InformedElasticNet en;
                        if (k > 0) { en.set_warm_start(&warm); }
                        const Eigen::Index length = cv.get_path_lengths()(k);
                        if (full) {
                            en.fit(X, y, cv.get_lambdas()(k), d.groups, cv.get_lambda1s(), max_iter, 1e-4, 1e-5, 0.999,
                                   -1, intercept);
                            EXPECT_EQ(en.get_num_computed(), length);
                        } else {
                            en.fit(X, y, cv.get_lambdas()(k), d.groups, cv.get_lambda1s().head(length), max_iter, 1e-4,
                                   0.0, 1.0, -1, intercept);
                        }
                        warm = en.get_coef_std();
                        count += en.get_num_nonconverged();
                    }
                };
                scan(d.X, d.y, on_full_data, true);
                std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
                std::iota(order.begin(), order.end(), Eigen::Index{0});
                std::mt19937 rng(3);
                rnd::shuffle(order.begin(), order.end(), rng);
                for (int f = 0; f < n_folds; ++f) {
                    std::vector<Eigen::Index> train;
                    for (Eigen::Index i = 0; i < n; ++i) {
                        if (i % n_folds != f) { train.push_back(order[static_cast<std::size_t>(i)]); }
                    }
                    std::sort(train.begin(), train.end());
                    scan(d.X(train, Eigen::placeholders::all), d.y(train), on_folds, false);
                }
                EXPECT_EQ(cv.get_num_nonconverged(), on_full_data + on_folds);
                EXPECT_EQ(on_full_data > 0, max_iter < 100000);
                EXPECT_EQ(on_folds > 0, max_iter < 100000);
                for (const bool one_se : {true, false}) {
                    EXPECT_EQ(cv.get_diagnostics(one_se).num_nonconverged, cv.get_num_nonconverged());
                }
            }
        }
    }
}

TEST(InformedElasticNetCVTest, TheWarningCountsTheFitsWithoutConvergence) {
    ms::Lambda2CVDiagnostics record;
    EXPECT_EQ(ms::nonconvergence_message(record, "CV_1SE_IEN_CCD", 0.5), "");
    record.num_nonconverged = 1;
    EXPECT_EQ(ms::nonconvergence_message(record, "CV_1SE_IEN_CCD", 0.5),
              "the cross-validation of the rule CV_1SE_IEN_CCD holds 1 fit that stopped at the limit of the sweeps "
              "without convergence. Columns that are almost equal can cause it. The tolerance does not bound the "
              "error of lambda2 = 0.5 then. The value is used as it is. Give lambda2 a value, or leave lambda2_method "
              "at its default.");
    record.num_nonconverged = 12;
    EXPECT_NE(ms::nonconvergence_message(record, "CV_1SE_CCD", 0.5).find("CV_1SE_CCD holds 12 fits that stopped"),
              std::string::npos);
}

TEST(InformedElasticNetTest, RefusesANaNLambda2) {
    const auto d = make_grouped_data(30, 3, 3, 13);
    ct::VectorXd lambda1_grid(2);
    lambda1_grid << 1.0, 0.5;
    ms::InformedElasticNet en;
    EXPECT_THROW(en.fit(d.X, d.y, std::numeric_limits<double>::quiet_NaN(), d.groups, lambda1_grid),
                 std::invalid_argument);
    EXPECT_THROW(en.fit(d.X, d.y, -1.0, d.groups, lambda1_grid), std::invalid_argument);
    EXPECT_NO_THROW(en.fit(d.X, d.y, 0.0, d.groups, lambda1_grid));
}

}  // namespace ctrex::test::ml_methods
