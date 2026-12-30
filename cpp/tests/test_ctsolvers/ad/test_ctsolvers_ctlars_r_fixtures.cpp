#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <ctsolvers/ctsolvers.hpp>

#include "../../support/fixture_io.hpp"

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace fx = ctrex::test::support;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ctsolvers {

/**
 * @brief Compares the CT-LARS path with the one of the R package ctlars on one
 * exported problem (n = 50, p = 15, 15 CN dummies, t_stop = 3). A regression pin:
 * it holds no tie, no copy of a column, no row bound and no T beyond 3. The
 * definition of the path is tested without R in test_ctsolvers_ctlars.cpp.
 *
 * The R solver standardizes internally and reports the coefficient path in
 * STANDARDIZED coordinates. Here the data is pre-standardized externally
 * (identical scale_x math) and the solver runs as a reader, so
 * both paths live in the same coordinates.
 */
class CTLARSFixtureTest : public ::testing::Test {
protected:
    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;

    Eigen::MatrixXcd r_beta_history_;
    std::vector<std::size_t> r_active_set_;   // 0-based unified indices
    Eigen::VectorXd r_ssr_, r_r2_;
    std::size_t r_t_stop_{}, r_count_dummies_{}, r_steps_{};

    void SetUp() override {
        X_ = fx::read_complex_matrix("base_X");
        y_ = fx::read_complex_vector("base_y");
        D_ = fx::read_complex_matrix("base_D");

        r_beta_history_ = fx::read_complex_matrix("ctlars_beta_history");
        const Eigen::VectorXd active_1based = fx::read_real_vector("ctlars_active_set");
        for (Eigen::Index i = 0; i < active_1based.size(); ++i) {
            r_active_set_.push_back(static_cast<std::size_t>(active_1based(i)) - 1);
        }
        r_ssr_ = fx::read_real_vector("ctlars_ssr");
        r_r2_ = fx::read_real_vector("ctlars_r2");

        const Eigen::VectorXd meta = fx::read_real_vector("ctlars_meta");
        r_t_stop_ = static_cast<std::size_t>(meta(0));
        r_count_dummies_ = static_cast<std::size_t>(meta(1));
        r_steps_ = static_cast<std::size_t>(meta(2));

        // Pre-standardize exactly like R's ctlars (scale_x on X and D
        // separately equals scale_x on cbind(X, D); y mean-centered)
        scaler::scale_X_in_place(X_);
        scaler::scale_X_in_place(D_);
        scaler::center_y_in_place(y_);
    }

    lars::CTSolverLARS make_solver() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return lars::CTSolverLARS(Xm, Dm, ym, {.normalize = false, .intercept = false});
    }
};

TEST_F(CTLARSFixtureTest, ActiveSetMatchesRInOrder) {
    auto solver = make_solver();
    solver.execute_step(r_t_stop_, /*early_stop=*/true);

    EXPECT_EQ(solver.get_num_active_dummies(), r_count_dummies_);
    ASSERT_EQ(solver.get_actives().size(), r_active_set_.size());
    for (std::size_t i = 0; i < r_active_set_.size(); ++i) {
        EXPECT_EQ(solver.get_actives()[i], r_active_set_[i])
            << "selection order differs at position " << i;
    }
}

TEST_F(CTLARSFixtureTest, BetaPathMatchesR) {
    auto solver = make_solver();
    solver.execute_step(r_t_stop_, /*early_stop=*/true);

    // R history: (p_total x steps), column k = beta after step k+1 (no zero
    // column). Ours: (p_total x steps+1) including the initial zero column.
    const auto beta_path = solver.get_beta_path().dense();
    ASSERT_EQ(solver.get_num_steps(), r_steps_);
    ASSERT_EQ(beta_path.cols(), r_beta_history_.cols() + 1);
    ASSERT_EQ(beta_path.rows(), r_beta_history_.rows());

    for (Eigen::Index k = 0; k < r_beta_history_.cols(); ++k) {
        const double scale = std::max(1.0, r_beta_history_.col(k).norm());
        EXPECT_LT((beta_path.col(k + 1) - r_beta_history_.col(k)).norm(),
                  1e-8 * scale)
            << "beta mismatch at step " << (k + 1);
    }
}

TEST_F(CTLARSFixtureTest, SsrAndR2MatchR) {
    auto solver = make_solver();
    solver.execute_step(r_t_stop_, /*early_stop=*/true);

    const auto& rss = solver.get_rss();
    const auto& r2 = solver.get_r2();

    // R initializes ssr with ssy and r2 with 0, then appends per step —
    // both sequences align 1:1 with ours (steps + 1 entries)
    ASSERT_EQ(rss.size(), static_cast<std::size_t>(r_ssr_.size()));
    ASSERT_EQ(r2.size(), static_cast<std::size_t>(r_r2_.size()));
    for (Eigen::Index k = 0; k < r_ssr_.size(); ++k) {
        EXPECT_NEAR(rss[static_cast<std::size_t>(k)], r_ssr_(k),
                    1e-8 * std::max(1.0, r_ssr_(k)));
        EXPECT_NEAR(r2[static_cast<std::size_t>(k)], r_r2_(k), 1e-8);
    }
}

TEST_F(CTLARSFixtureTest, InternalStandardizationMatchesExternal) {
    // Run on the RAW fixture data with internal preprocessing (ZSCORE) and
    // verify the de-normalized final coefficients equal the externally
    // standardized run's coefficients divided by the column stds.
    ct::MatrixXcd X_raw = fx::read_complex_matrix("base_X");
    ct::MatrixXcd D_raw = fx::read_complex_matrix("base_D");
    ct::VectorXcd y_raw = fx::read_complex_vector("base_y");

    // Column stds of the raw data (scale_x definition)
    ct::MatrixXcd X_tmp = X_raw, D_tmp = D_raw;
    const ct::VectorXd stds_x = scaler::scale_X_in_place(X_tmp);
    const ct::VectorXd stds_d = scaler::scale_X_in_place(D_tmp);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_raw.data(), X_raw.rows(), X_raw.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_raw.data(), D_raw.rows(), D_raw.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y_raw.data(), y_raw.size());
    lars::CTSolverLARS solver(Xm, Dm, ym, {.scaling_mode = ctrex::ctsolvers::ad::CTSolverScalingMode::ZSCORE});
    solver.execute_step(r_t_stop_, /*early_stop=*/true);

    ASSERT_EQ(solver.get_num_steps(), r_steps_);

    // get_beta() de-normalizes: beta_orig = beta_std / std
    const ct::VectorXcd beta_orig = solver.get_beta();
    const Eigen::Index p = X_raw.cols();
    for (Eigen::Index j = 0; j < p; ++j) {
        const ct::Scalar expected =
            r_beta_history_(j, r_beta_history_.cols() - 1) / stds_x(j);
        EXPECT_LT(std::abs(beta_orig(j) - expected),
                  1e-8 * std::max(1.0, std::abs(expected)));
    }
    for (Eigen::Index j = 0; j < D_raw.cols(); ++j) {
        const ct::Scalar expected =
            r_beta_history_(p + j, r_beta_history_.cols() - 1) / stds_d(j);
        EXPECT_LT(std::abs(beta_orig(p + j) - expected),
                  1e-8 * std::max(1.0, std::abs(expected)));
    }
}

} /* End of namespace ctrex::test::ctsolvers */
