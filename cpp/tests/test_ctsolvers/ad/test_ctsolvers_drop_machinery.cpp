#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <ctsolvers/ctsolvers.hpp>

namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace datagen = ctrex::cutils::datageneration::datagen;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ctsolvers {

/**
 * @brief Probe re-exporting the protected shared drop machinery hosted by
 * CTSolverLARS for its cycling descendants (project probe convention).
 */
class DropProbe : public lars::CTSolverLARS {
public:
    using lars::CTSolverLARS::CTSolverLARS;
    using lars::CTSolverLARS::compute_gamma_sign_change;
    using lars::CTSolverLARS::process_lasso_drops;
    using lars::CTSolverLARS::refresh_dropped_correlation;
    using lars::CTSolverLARS::running_beta;
    using lars::CTSolverLARS::downdate_R;
    using lars::CTSolverLARS::get_column;
    using lars::CTSolverLARS::actives_;
    using lars::CTSolverLARS::inactives_;
    using lars::CTSolverLARS::actions_;
    using lars::CTSolverLARS::correlations_;
    using lars::CTSolverLARS::r_;
    using lars::CTSolverLARS::R_;
    using lars::CTSolverLARS::num_active_dummies_;
    using lars::CTSolverLARS::dummy_start_index_;
};

/**
 * @brief Fixture: pre-standardized problem (scale_x + centered y, solver
 * normalize = false) with CN(0,1) dummies, complex or real-degenerate.
 */
class DropMachineryTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 12;
    static constexpr Eigen::Index num_dummies_ = 12;

    ct::MatrixXcd X_, D_;
    ct::VectorXcd y_;

    void build_data(bool real_valued) {
        datagen::SyntheticCCGConfig config;
        config.beta_cardinality = 3;
        config.snr_linear = 10.0;
        auto data = datagen::generate_ccg_data(n_, p_, 42, config);

        X_ = data.X;
        y_ = data.y;
        D_.resize(n_, num_dummies_);
        dg::generate_dummies(D_, n_, num_dummies_, 4711);

        if (real_valued) {
            X_ = X_.real().cast<ct::Scalar>();
            D_ = D_.real().cast<ct::Scalar>();
            y_ = y_.real().cast<ct::Scalar>();
        }

        scaler::scale_X_in_place(X_);
        scaler::scale_X_in_place(D_);
        scaler::center_y_in_place(y_);
    }

    DropProbe make_probe() {
        Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y_.data(), y_.size());
        return DropProbe(Xm, Dm, ym, /*normalize=*/false,
                         /*intercept=*/false, /*verbose=*/false);
    }

    /** @brief Reference computation of the modulus-minimum candidates. */
    static Eigen::VectorXd expected_Z(const DropProbe& probe,
                                     const Eigen::VectorXcd& w_A) {
        const auto m = static_cast<Eigen::Index>(probe.actives_.size());
        Eigen::VectorXd z(m);
        for (Eigen::Index i = 0; i < m; ++i) {
            const auto beta_i =
                probe.running_beta(probe.actives_[static_cast<std::size_t>(i)]);
            z(i) = -(std::conj(w_A(i)) * beta_i).real() / std::norm(w_A(i));
        }
        return z;
    }
};

TEST_F(DropMachineryTest, RealDegenerationMatchesReferenceRule) {
    build_data(/*real_valued=*/true);
    auto probe = make_probe();
    probe.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    ASSERT_GE(probe.actives_.size(), 3u);

    const auto m = static_cast<Eigen::Index>(probe.actives_.size());

    // Real w with mixed signs: the real reference rule is z = -beta / w.
    Eigen::VectorXcd w_A(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        w_A(i) = ct::Scalar((i % 2 == 0) ? 0.5 * (double)(i + 1)
                                         : -0.5 * (double)(i + 1), 0.0);
    }

    Eigen::VectorXd z_ref(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        const auto beta_i =
            probe.running_beta(probe.actives_[static_cast<std::size_t>(i)]);
        // Data is real-degenerate: betas have vanishing imaginary parts.
        ASSERT_LT(std::abs(beta_i.imag()), 1e-12);
        z_ref(i) = -beta_i.real() / w_A(i).real();
    }

    const double gamhat = 1e6;
    double zmin_ref = gamhat;
    for (Eigen::Index i = 0; i < m; ++i) {
        if (z_ref(i) > 0.0 && z_ref(i) < zmin_ref) { zmin_ref = z_ref(i); }
    }
    ASSERT_LT(zmin_ref, gamhat) << "fixture must produce a positive candidate";

    std::vector<bool> drops(probe.actives_.size(), false);
    const double gamma = probe.compute_gamma_sign_change(gamhat, drops, w_A);

    EXPECT_NEAR(gamma, zmin_ref, 1e-12 * std::max(1.0, zmin_ref));
    for (Eigen::Index i = 0; i < m; ++i) {
        EXPECT_EQ(drops[static_cast<std::size_t>(i)],
                  std::abs(z_ref(i) - zmin_ref) <= 1e-12)
            << "drop mask mismatch at active slot " << i;
    }
}

TEST_F(DropMachineryTest, ComplexModulusMinimizerFormula) {
    build_data(/*real_valued=*/false);
    auto probe = make_probe();
    probe.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    ASSERT_GE(probe.actives_.size(), 3u);

    const auto m = static_cast<Eigen::Index>(probe.actives_.size());

    // Complex direction engineered so slot 0 has a positive candidate:
    // w_0 = -beta_0 gives z_0 = |beta_0|^2 / |beta_0|^2 = 1 exactly.
    Eigen::VectorXcd w_A(m);
    w_A(0) = -probe.running_beta(probe.actives_[0]);
    for (Eigen::Index i = 1; i < m; ++i) {
        w_A(i) = ct::Scalar(0.3 * (double)i, -0.7 * (double)i);
    }
    ASSERT_GT(std::abs(w_A(0)), 0.0);

    const Eigen::VectorXd z_ref = expected_Z(probe, w_A);
    EXPECT_NEAR(z_ref(0), 1.0, 1e-12);

    double zmin_ref = 10.0;
    for (Eigen::Index i = 0; i < m; ++i) {
        if (z_ref(i) > 0.0 && z_ref(i) < zmin_ref) { zmin_ref = z_ref(i); }
    }

    std::vector<bool> drops(probe.actives_.size(), false);
    const double gamma = probe.compute_gamma_sign_change(10.0, drops, w_A);

    EXPECT_NEAR(gamma, zmin_ref, 1e-12);
    EXPECT_TRUE(std::any_of(drops.begin(), drops.end(),
                            [](bool b) { return b; }));
}

TEST_F(DropMachineryTest, NoPositiveCandidateLeavesStepUnchanged) {
    build_data(/*real_valued=*/false);
    auto probe = make_probe();
    probe.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    ASSERT_GE(probe.actives_.size(), 2u);

    // w_i = beta_i makes every candidate z_i = -1 (moving away from zero).
    const auto m = static_cast<Eigen::Index>(probe.actives_.size());
    Eigen::VectorXcd w_A(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        w_A(i) = probe.running_beta(probe.actives_[static_cast<std::size_t>(i)]);
    }

    std::vector<bool> drops(probe.actives_.size(), false);
    const double gamhat = 0.37;
    const double gamma = probe.compute_gamma_sign_change(gamhat, drops, w_A);

    EXPECT_EQ(gamma, gamhat);
    EXPECT_TRUE(std::none_of(drops.begin(), drops.end(),
                             [](bool b) { return b; }));
}

TEST_F(DropMachineryTest, DowndateRMatchesShrunkenGram) {
    build_data(/*real_valued=*/false);
    auto probe = make_probe();
    probe.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    ASSERT_GE(probe.actives_.size(), 3u);

    const std::size_t k_drop = 1;  // middle column
    const Eigen::MatrixXcd Rd = DropProbe::downdate_R(probe.R_, k_drop, 1e-12);

    // Gram of the remaining active columns
    std::vector<std::size_t> remaining = probe.actives_;
    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(k_drop));
    const auto mr = static_cast<Eigen::Index>(remaining.size());
    Eigen::MatrixXcd G(mr, mr);
    for (Eigen::Index a = 0; a < mr; ++a) {
        for (Eigen::Index b = 0; b < mr; ++b) {
            G(a, b) = probe.get_column(remaining[static_cast<std::size_t>(a)])
                          .dot(probe.get_column(remaining[static_cast<std::size_t>(b)]));
        }
    }

    ASSERT_EQ(Rd.rows(), mr);
    EXPECT_TRUE((Rd.adjoint() * Rd).isApprox(G, 1e-10))
        << "downdated factor must satisfy R^H R = Gram of remaining columns";

    // The factor stays upper triangular with real positive diagonal
    for (Eigen::Index a = 0; a < mr; ++a) {
        EXPECT_GT(Rd(a, a).real(), 0.0);
        EXPECT_NEAR(Rd(a, a).imag(), 0.0, 1e-12);
        for (Eigen::Index b = 0; b < a; ++b) {
            EXPECT_NEAR(std::abs(Rd(a, b)), 0.0, 1e-12);
        }
    }
}

TEST_F(DropMachineryTest, ProcessLassoDropsBookkeeping) {
    build_data(/*real_valued=*/false);
    auto probe = make_probe();
    probe.execute_step(/*T_stop=*/1, /*early_stop=*/true);
    ASSERT_EQ(probe.get_num_active_dummies(), 1u);

    // Locate the active dummy
    auto it = std::find_if(probe.actives_.begin(), probe.actives_.end(),
                           [&](std::size_t j) { return j >= probe.dummy_start_index_; });
    ASSERT_NE(it, probe.actives_.end());
    const std::size_t dummy_var = *it;
    const auto slot =
        static_cast<std::size_t>(std::distance(probe.actives_.begin(), it));

    const std::size_t actives_before = probe.actives_.size();
    const auto R_rows_before = probe.R_.rows();

    std::vector<bool> drops(probe.actives_.size(), false);
    drops[slot] = true;
    probe.actions_.emplace_back();  // the step's action record (caller-owned)
    probe.process_lasso_drops(drops);

    // Active set and Cholesky shrink by one; dummy accounting inverted
    EXPECT_EQ(probe.actives_.size(), actives_before - 1);
    EXPECT_EQ(probe.R_.rows(), R_rows_before - 1);
    EXPECT_EQ(probe.get_num_active_dummies(), 0u);
    EXPECT_EQ(probe.get_num_removals(), 1u);
    EXPECT_GT(probe.get_cycling_ratio(), 0.0);

    // Negative action recorded; variable back among the inactives (re-entry)
    const auto& last_actions = probe.actions_.back();
    ASSERT_EQ(last_actions.size(), 1u);
    EXPECT_EQ(last_actions[0], -static_cast<int>(dummy_var + 1));
    EXPECT_TRUE(std::find(probe.inactives_.begin(), probe.inactives_.end(),
                          dummy_var) != probe.inactives_.end());
    EXPECT_TRUE(std::find(probe.actives_.begin(), probe.actives_.end(),
                          dummy_var) == probe.actives_.end());

    // Running coefficient zeroed and correlation refreshed against r_
    EXPECT_EQ(probe.running_beta(dummy_var), ct::Scalar(0.0, 0.0));
    const ct::Scalar c_ref = probe.get_column(dummy_var).dot(probe.r_);
    EXPECT_LT(std::abs(probe.correlations_(
                  static_cast<Eigen::Index>(dummy_var)) - c_ref), 1e-14);
}

TEST_F(DropMachineryTest, NumRemovalsSurvivesSerialization) {
    build_data(/*real_valued=*/false);
    auto probe = make_probe();
    probe.execute_step(/*T_stop=*/1, /*early_stop=*/true);

    std::vector<bool> drops(probe.actives_.size(), false);
    drops[0] = true;
    probe.actions_.emplace_back();
    probe.process_lasso_drops(drops);
    ASSERT_EQ(probe.get_num_removals(), 1u);

    const std::string path =
        ::testing::TempDir() + "ctlars_drop_checkpoint.bin";
    probe.save(path);

    Eigen::Map<Eigen::MatrixXcd> Xm(X_.data(), X_.rows(), X_.cols());
    Eigen::Map<Eigen::MatrixXcd> Dm(D_.data(), D_.rows(), D_.cols());
    auto loaded = lars::CTSolverLARS::load(path, Xm, Dm);
    EXPECT_EQ(loaded.get_num_removals(), 1u);
}

} /* End of namespace ctrex::test::ctsolvers */
