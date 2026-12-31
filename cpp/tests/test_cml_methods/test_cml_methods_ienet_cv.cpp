#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cutils/types/ctrex_types.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../support/complex_draws.hpp"

namespace ms = ctrex::cml_methods::model_selection;
namespace ct = ctrex::cutils::types;
namespace rnd = ctrex::cutils::random;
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
                            Eigen::Index grp_size, unsigned seed) {
    const Eigen::Index p = n_groups * grp_size;
    const ct::MatrixXcd base = random_complex(n, n_groups, seed);
    const ct::MatrixXcd noise = random_complex(n, p, seed + 1);

    GroupedData d;
    d.X.resize(n, p);
    d.groups.resize(p);
    for (Eigen::Index g = 0; g < n_groups; ++g) {
        for (Eigen::Index k = 0; k < grp_size; ++k) {
            const Eigen::Index j = g * grp_size + k;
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
        d.y += d.X.col(static_cast<Eigen::Index>(s) * grp_size) * coef;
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
    EXPECT_THROW(ien.fit(X_orth, y_orth, groups_orth, 2, 3), std::runtime_error);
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
    ms::record_grid_pick(record, 9, 10, /*cut_short=*/true);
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
