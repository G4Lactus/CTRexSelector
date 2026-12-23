#include <gtest/gtest.h>

#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>

#include "../../support/fixture_io.hpp"

namespace fdp = ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp;
namespace fx = ctrex::test::support;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ctrex_selector_methods {

/**
 * @brief Compare the FDP estimator math against the CTrex R internals
 * (Phi_prime_fun, fdp_hat, select_var_fun) on the pinned fixture inputs.
 */
class FdpRFixtureTest : public ::testing::Test {
protected:
    Eigen::MatrixXd phi_T_mat_, FDP_hat_mat_, R_mat_;
    Eigen::VectorXd Phi_, V_, Phi_prime_r_, FDP_hat_r_, selected_r_;
    Eigen::Index p_{}, num_dummies_{}, T_stop_{};
    double tFDR_{}, v_thresh_r_{};

    void SetUp() override {
        phi_T_mat_ = fx::read_real_matrix("fdp_phi_T_mat");
        Phi_ = fx::read_real_vector("fdp_Phi");
        V_ = fx::read_real_vector("fdp_V");
        Phi_prime_r_ = fx::read_real_vector("fdp_Phi_prime_out");
        FDP_hat_r_ = fx::read_real_vector("fdp_FDP_hat_out");
        FDP_hat_mat_ = fx::read_real_matrix("fdp_FDP_hat_mat");
        selected_r_ = fx::read_real_vector("fdp_selected_var");
        v_thresh_r_ = fx::read_real_vector("fdp_v_thresh")(0);
        R_mat_ = fx::read_real_matrix("fdp_R_mat");

        const Eigen::VectorXd params = fx::read_real_vector("fdp_params");
        p_ = static_cast<Eigen::Index>(params(0));
        num_dummies_ = static_cast<Eigen::Index>(params(1));
        T_stop_ = static_cast<Eigen::Index>(params(2));
        tFDR_ = params(4);
    }
};

TEST_F(FdpRFixtureTest, PhiPrimeMatchesR) {
    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(p_, T_stop_, num_dummies_, phi_T_mat_, Phi_);
    ASSERT_EQ(phi_prime.size(), Phi_prime_r_.size());
    EXPECT_LT((phi_prime - Phi_prime_r_).cwiseAbs().maxCoeff(), 1e-12);
}

TEST_F(FdpRFixtureTest, FdpHatMatchesR) {
    const ct::VectorXd phi_prime =
        fdp::compute_Phi_prime(p_, T_stop_, num_dummies_, phi_T_mat_, Phi_);
    const ct::VectorXd fdp_hat = fdp::compute_FDP_hat(V_, Phi_, phi_prime);
    ASSERT_EQ(fdp_hat.size(), FDP_hat_r_.size());
    EXPECT_LT((fdp_hat - FDP_hat_r_).cwiseAbs().maxCoeff(), 1e-12);
}

TEST_F(FdpRFixtureTest, SelectVarFunMatchesR) {
    // Phi_mat rows are the per-T occurrence columns of phi_T_mat
    const Eigen::MatrixXd Phi_mat = phi_T_mat_.transpose();

    const auto sel = fdp::select_var_fun(p_, tFDR_, T_stop_,
                                       FDP_hat_mat_, Phi_mat, V_);

    EXPECT_NEAR(sel.v_thresh, v_thresh_r_, 1e-15);
    ASSERT_EQ(sel.R_mat.rows(), R_mat_.rows());
    ASSERT_EQ(sel.R_mat.cols(), R_mat_.cols());
    EXPECT_LT((sel.R_mat - R_mat_).cwiseAbs().maxCoeff(), 1e-12);

    ASSERT_EQ(sel.selected_var.size(), selected_r_.size());
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_EQ(sel.selected_var(j), static_cast<int>(selected_r_(j)))
            << "selection differs at variable " << j;
    }
}

} /* End of namespace ctrex::test::ctrex_selector_methods */
