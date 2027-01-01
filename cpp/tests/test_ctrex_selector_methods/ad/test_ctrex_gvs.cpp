#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace disp = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch;
namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;
namespace stats = ctrex::ml_methods::stats;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_gvs {

/**
 * @brief Probe exposing the clusters, their Cholesky factors, the dummy
 * blocks of the runner, the dummy stream of one experiment and the solver.
 */
class GVSDummyProbe : public tg::CTRexGVSSelector {
public:
    using tg::CTRexGVSSelector::CTRexGVSSelector;
    using tg::CTRexGVSSelector::on_select_begin;
    using tg::CTRexGVSSelector::prepare_dummies_for_L_step;
    using tg::CTRexGVSSelector::gvs_setup_;

    /** @brief Returns the dummy blocks the runner holds. */
    const std::vector<ct::MatrixXcd>& dummy_blocks() const { return experiment_runner_->get_dummy_blocks(); }

    /** @brief Returns a copy of the working (normalized) design. */
    ct::MatrixXcd working_X() const { return *X_; }

    /** @brief Returns the solver of the random experiments, resolved at construction. */
    disp::CTSolverType solver_type() const { return ctrex_control_.solver_type; }

    /** @brief Returns the dummy stream of experiment k in L iteration L_iter. */
    std::mt19937 dummy_stream(int k, int L_iter) const {
        std::seed_seq seq{static_cast<std::uint32_t>(resolved_base_seed_ & 0xFFFFFFFFu),
                          static_cast<std::uint32_t>(resolved_base_seed_ >> 32),
                          static_cast<std::uint32_t>(k),
                          static_cast<std::uint32_t>(L_iter),
                          0x9E3779B9u};
        return std::mt19937(seq);
    }
};

/**
 * @brief Grouped complex design:
 * groups of phase-rotated copies of a base signal plus noise; one active
 * variable per active group.
 */
class CTRexGVSTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 80;
    static constexpr Eigen::Index p_ = 40;
    static constexpr Eigen::Index group_size_ = 5;
    static constexpr Eigen::Index n_groups_ = p_ / group_size_;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;
    std::vector<std::size_t> active_;   // one active variable per active group
    std::vector<int> true_groups_;      // group id per variable

    void SetUp() override {
        ct::MatrixXcd base(n_, n_groups_), noise(n_, p_);
        dummygen::generate_dummies(base, n_, n_groups_, 31);
        dummygen::generate_dummies(noise, n_, p_, 32);

        std::mt19937 gen(33);
        rnd::UniformReal phase(0.0, 6.28);

        X_.resize(n_, p_);
        true_groups_.resize(static_cast<std::size_t>(p_));
        for (Eigen::Index j = 0; j < p_; ++j) {
            const Eigen::Index g = j / group_size_;
            true_groups_[static_cast<std::size_t>(j)] = static_cast<int>(g);
            const double theta = phase(gen);
            X_.col(j) = base.col(g) *
                            ct::Scalar(std::cos(theta), std::sin(theta)) +
                        0.1 * noise.col(j);
        }

        // Three active groups, first member each, coefficient 1 + 1i
        active_ = {0, 10, 20};
        ct::VectorXcd y_true = ct::VectorXcd::Zero(n_);
        for (auto idx : active_) {
            y_true += ct::Scalar(1.0, 1.0) * X_.col(static_cast<Eigen::Index>(idx));
        }

        // Circular noise at SNR ~ 8
        const double signal_power = y_true.squaredNorm() / double(n_);
        const double noise_sd = std::sqrt(signal_power / 8.0 / 2.0);
        rnd::Normal normal;
        y_.resize(n_);
        for (Eigen::Index i = 0; i < n_; ++i) {
            y_(i) = y_true(i) + fx::draw_complex(normal, gen, noise_sd);
        }
    }

    tc::CTRexResult run_gvs(tg::GVSType type,
                               hac::LinkageMethod linkage,
                               tg::CTRexGVSResult* result_out = nullptr) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = type;
        ctrl.hc_linkage = linkage;
        ctrl.corr_max = 0.5;

        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        auto result = selector.select();
        if (result_out) { *result_out = selector.get_result(); }
        return result;
    }

    /** @brief Group ids hit by the selection. */
    std::vector<bool> groups_hit(const tc::CTRexResult& result) const {
        std::vector<bool> hit(static_cast<std::size_t>(n_groups_), false);
        for (Eigen::Index j = 0; j < p_; ++j) {
            if (result.selected_var(j) == 1) {
                hit[static_cast<std::size_t>(j / group_size_)] = true;
            }
        }
        return hit;
    }

    /** @brief Returns the column of X_ that is column i of the interleaved
     *  design; variable i of that design belongs to group i % n_groups_,
     *  and its c-th member is the c-th member of the contiguous group. */
    static Eigen::Index interleaved_source(Eigen::Index i) {
        return (i % n_groups_) * group_size_ + i / n_groups_;
    }

    /** @brief Returns X_ with interleaved groups (column i = interleaved_source(i)). */
    ct::MatrixXcd interleaved_design() const {
        ct::MatrixXcd X(n_, p_);
        for (Eigen::Index i = 0; i < p_; ++i) {
            X.col(i) = X_.col(interleaved_source(i));
        }
        return X;
    }

    /** @brief Returns the interleaved prior groups: id i % n_groups_. */
    static std::vector<Eigen::Index> interleaved_groups() {
        std::vector<Eigen::Index> groups(static_cast<std::size_t>(p_));
        for (Eigen::Index i = 0; i < p_; ++i) {
            groups[static_cast<std::size_t>(i)] = i % n_groups_;
        }
        return groups;
    }

    /** @brief Expects the construction on a copy of X_ to throw
     *  std::invalid_argument whose text holds every part, and X to come back
     *  (within the rounding of normalize / denormalize) with its claim released. */
    void expect_refused(const tg::CTRexGVSControl& ctrl,
                       const std::vector<std::string>& parts) const {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        try {
            const tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
            ADD_FAILURE() << "the construction must be refused";
        } catch (const std::invalid_argument& e) {
            const std::string text = e.what();
            for (const auto& part : parts) {
                EXPECT_NE(text.find(part), std::string::npos) << "missing '" << part << "' in: " << text;
            }
        }
        EXPECT_TRUE(X.isApprox(X_, 1e-12)) << "a refused construction gives X back";
        EXPECT_NO_THROW(tc::CTRexSelector(Xm, ym, 0.2, fx::quiet_control(11)))
            << "a refused construction releases the claim on X";
    }

    /** @brief Expects the construction on a copy of X_ to succeed. */
    void expect_accepted(const tg::CTRexGVSControl& ctrl) const {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        EXPECT_NO_THROW(tg::CTRexGVSSelector(Xm, ym, 0.2, ctrl));
    }
};

TEST_F(CTRexGVSTest, ClusteringRecoversTheGroups) {
    tg::CTRexGVSResult result;
    run_gvs(tg::GVSType::EN, hac::LinkageMethod::SINGLE, &result);

    EXPECT_EQ(result.num_groups, static_cast<std::size_t>(n_groups_));
    EXPECT_EQ(result.hc_linkage_used, "single");
    EXPECT_EQ(result.gvs_type, tg::GVSType::EN);
    ASSERT_EQ(result.assigned_groups.size(), p_);
    // First-appearance numbering, 0-based: the variables of group g get the id g
    std::vector<Eigen::Index> sizes(result.num_groups, 0);
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_EQ(result.assigned_groups(j), true_groups_[static_cast<std::size_t>(j)]);
        ++sizes[static_cast<std::size_t>(result.assigned_groups(j))];
    }
    for (const auto size : sizes) {
        EXPECT_EQ(size, group_size_);
    }
    EXPECT_GT(result.lambda2_used, 0.0);
    EXPECT_TRUE(result.group_labels.empty());
}

TEST_F(CTRexGVSTest, SelectsWithinActiveGroups) {
    for (auto type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        for (auto linkage : {hac::LinkageMethod::SINGLE,
                             hac::LinkageMethod::COMPLETE}) {
            const auto result = run_gvs(type, linkage);
            const auto hit = groups_hit(result);

            // All active groups represented in the selection
            int active_hits = 0;
            for (auto idx : active_) {
                if (hit[static_cast<std::size_t>(
                        static_cast<Eigen::Index>(idx) / group_size_)]) {
                    ++active_hits;
                }
            }
            EXPECT_GE(active_hits, 2)
                << "type " << static_cast<int>(type)
                << ", linkage " << static_cast<int>(linkage);

            // Not too many null groups selected (statistical bound: on this
            // small, highly coherent design a few null groups may pass at
            // tFDR = 0.2)
            int null_hits = 0;
            for (Eigen::Index g = 0; g < n_groups_; ++g) {
                const bool is_active =
                    g == 0 || g == 10 / group_size_ || g == 20 / group_size_;
                if (!is_active && hit[static_cast<std::size_t>(g)]) {
                    ++null_hits;
                }
            }
            EXPECT_LE(null_hits, 3)
                << "type " << static_cast<int>(type)
                << ", linkage " << static_cast<int>(linkage);
        }
    }
}

TEST_F(CTRexGVSTest, ExplicitLambda2IsRespected) {
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 2;
    ctrl.lambda2 = 0.42;

    Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
    selector.select();
    EXPECT_DOUBLE_EQ(selector.get_lambda2_used(), 0.42);
}

TEST_F(CTRexGVSTest, InvalidCorrMaxThrows) {
    // corr_max lies in (0, 1); NaN passed the comparisons before.
    const std::vector<std::pair<double, std::string>> refused = {
        {1.5, "Got: 1.5"}, {std::numeric_limits<double>::quiet_NaN(), "Got: NaN"}, {0.0, "Got: 0"},
        {1.0, "Got: 1"}};
    for (const auto& [value, got] : refused) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.corr_max = value;
        expect_refused(ctrl, {"CTRexGVSSelector: corr_max must be in (0, 1)", got});
    }
}

TEST_F(CTRexGVSTest, WardLinkageIsRefused) {
    // Its merge heights are no coherence distances, so corr_max has no meaning on them. The linkage is checked
    // on both tracks and also beside prior_groups, which switch the clustering off.
    for (const auto type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.gvs_type = type;
        ctrl.hc_linkage = hac::LinkageMethod::WARD;
        expect_refused(ctrl, {"CTRexGVSSelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA."});
        for (Eigen::Index j = 0; j < p_; ++j) { ctrl.prior_groups.push_back(j / group_size_); }
        expect_refused(ctrl, {"CTRexGVSSelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA."});
    }
}

TEST_F(CTRexGVSTest, LambdaTwoMustBeFinite) {
    // NaN counted as "not supplied" and started the cross-validation, and
    // infinity ran as a fixed penalty. A value >= 0 is used as it is, a
    // negative one lets the rule choose.
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<std::pair<double, std::string>> refused = {
        {std::numeric_limits<double>::quiet_NaN(), "Got: NaN"}, {inf, "Got: Inf"}, {-inf, "Got: -Inf"}};
    for (const auto& [value, got] : refused) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.lambda2 = value;
        expect_refused(ctrl, {"CTRexGVSSelector: lambda2 must be finite", got});
    }
    for (const double value : {-1.0, 0.0, 0.42}) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.lambda2 = value;
        expect_accepted(ctrl);
    }
}

TEST_F(CTRexGVSTest, CrossValidationSizesAreCheckedAtConstruction) {
    // The sizes of the rule that will choose lambda2 are refused with the
    // selector's text at construction, not by a tuner inside select().
    const std::string who = "CTRexGVSSelector: ";
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    auto control = [](tg::GVSType type, tg::GVSLambda2Method method) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.gvs_type = type;
        ctrl.lambda2_method = method;
        return ctrl;
    };
    {
        auto ctrl = control(tg::GVSType::EN, tg::GVSLambda2Method::CV_1SE_CCD);
        ctrl.cv_n_folds = 1;
        expect_refused(ctrl, {who + "cv_n_folds must be in [2, n]", "cv_n_folds = 1, n = 80"});
        ctrl.cv_n_folds = 81;
        expect_refused(ctrl, {who + "cv_n_folds must be in [2, n]", "cv_n_folds = 81, n = 80"});
        ctrl.cv_n_folds = 10;
        for (const Eigen::Index values : {0, 1}) {  // one value is no grid
            ctrl.cv_n_lambda = values;
            expect_refused(ctrl, {who + "cv_n_lambda must be >= 2 for the rule CV_1SE_CCD. Got: cv_n_lambda = " +
                                  std::to_string(values)});
        }
        ctrl.cv_n_lambda = 2;
        expect_accepted(ctrl);
    }
    for (const auto method : {tg::GVSLambda2Method::CV_1SE_IEN_CCD, tg::GVSLambda2Method::CV_MIN_IEN_CCD}) {
        auto ctrl = control(tg::GVSType::IEN, method);
        ctrl.cv_n_folds = 0;
        expect_refused(ctrl, {who + "cv_n_folds must be in [2, n]", "cv_n_folds = 0, n = 80"});
        ctrl.cv_n_folds = 10;
        const std::string sizes = who + "cv_n_lambda2 and cv_n_lambda1 must be >= 2 for the rules CV_1SE_IEN_CCD and "
                                        "CV_MIN_IEN_CCD. Got: cv_n_lambda2 = ";
        for (const Eigen::Index values : {0, 1}) {
            ctrl.cv_n_lambda2 = values;
            ctrl.cv_n_lambda1 = 40;
            expect_refused(ctrl, {sizes + std::to_string(values) + ", cv_n_lambda1 = 40"});
            ctrl.cv_n_lambda2 = 100;
            ctrl.cv_n_lambda1 = values;
            expect_refused(ctrl, {sizes + "100, cv_n_lambda1 = " + std::to_string(values)});
        }
        ctrl.cv_n_lambda2 = 2;
        ctrl.cv_n_lambda1 = 2;
        expect_accepted(ctrl);
        for (const auto& [ratio, got] : {std::pair{nan, "NaN"}, std::pair{inf, "Inf"}, std::pair{-inf, "-Inf"}}) {
            ctrl.cv_dfmax_ratio = ratio;
            expect_refused(ctrl, {who + "cv_dfmax_ratio must be finite for the rules CV_1SE_IEN_CCD and "
                                        "CV_MIN_IEN_CCD", std::string("cv_dfmax_ratio = ") + got});
        }
        ctrl.cv_dfmax_ratio = -1.0;  // the cap is off
        expect_accepted(ctrl);
    }

    // The edges of the fold count, and the sizes that the rule does not read
    {
        auto ctrl = control(tg::GVSType::EN, tg::GVSLambda2Method::CV_1SE_CCD);
        ctrl.cv_n_folds = 80;
        expect_accepted(ctrl);
        ctrl.cv_n_folds = 2;
        ctrl.cv_n_lambda2 = 0;
        ctrl.cv_n_lambda1 = 0;
        ctrl.cv_dfmax_ratio = nan;
        expect_accepted(ctrl);
    }
    for (const auto type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        // The default of both tracks is a fixed value: no cross-validation runs, and no size is read
        auto ctrl = control(type, tg::GVSLambda2Method::AUTO);
        ctrl.cv_n_folds = 0;
        ctrl.cv_n_lambda = 0;
        ctrl.cv_n_lambda2 = 0;
        ctrl.cv_n_lambda1 = 0;
        expect_accepted(ctrl);
    }
    {
        auto ctrl = control(tg::GVSType::IEN, tg::GVSLambda2Method::CV_1SE_IEN_CCD);
        ctrl.cv_n_lambda = 0;
        expect_accepted(ctrl);
    }
    {
        auto ctrl = control(tg::GVSType::IEN, tg::GVSLambda2Method::CV_1SE_IEN_CCD);
        ctrl.lambda2 = 0.1;  // fixed: no cross-validation runs
        ctrl.cv_n_folds = 0;
        ctrl.cv_n_lambda = 0;
        ctrl.cv_n_lambda2 = 0;
        ctrl.cv_n_lambda1 = 0;
        expect_accepted(ctrl);
    }
}

TEST_F(CTRexGVSTest, ARuleWhoseFoldsHoldOneRowIsRefusedAtConstruction) {
    // The fit of a fold needs two rows. 2 folds on 2 or 3 rows leave one to the smallest training fold.
    const auto refusal_of = [&](Eigen::Index n, int folds, tg::GVSLambda2Method method, double lambda2) -> std::string {
        ct::MatrixXcd X = X_.topRows(n);
        ct::VectorXcd y = y_.head(n);
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.lambda2_method = method;
        ctrl.lambda2 = lambda2;
        ctrl.cv_n_folds = folds;
        const ctrex::utils::logging::ScopedWarningsOff quiet(true);
        try {
            const tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(accepted)";
    };
    using Method = tg::GVSLambda2Method;
    for (const auto method : {Method::CV_1SE_CCD, Method::CV_1SE_IEN_CCD, Method::CV_MIN_IEN_CCD}) {
        for (const Eigen::Index n : {2, 3}) {
            EXPECT_EQ(refusal_of(n, 2, method, -1.0),
                      "CTRexGVSSelector: the smallest training fold of a rule of lambda2_method, n - ceil(n / "
                      "cv_n_folds) rows, must have >= 2 rows. Got: cv_n_folds = 2, n = " + std::to_string(n) +
                      ", so 1.");
            EXPECT_EQ(refusal_of(n, 2, method, 0.5), "(accepted)") << "a given lambda2 runs no rule";
        }
        EXPECT_EQ(refusal_of(3, 3, method, -1.0), "(accepted)");
        EXPECT_EQ(refusal_of(4, 2, method, -1.0), "(accepted)");
    }
    EXPECT_EQ(refusal_of(3, 2, Method::AUTO, -1.0), "(accepted)");
}

TEST_F(CTRexGVSTest, TheGridRatioOfTheRidgeRuleIsCheckedAtConstruction) {
    // cv_lambda_min_ratio is the smallest lambda of the grid over its largest one. The value 10 would search above the
    // largest one, and a value that is negative or NaN would stand for another rule of the class.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.gvs_type = type;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_CCD;
        for (const auto& [value, got] : {std::pair{10.0, "10"}, std::pair{1.0, "1"}, std::pair{0.0, "0"},
                                         std::pair{-1.0, "-1"}, std::pair{nan, "NaN"},
                                         std::pair{0x1p-1023, "1.1125369292536007e-308"}}) {
            ctrl.cv_lambda_min_ratio = value;
            expect_refused(ctrl, {"CTRexGVSSelector: cv_lambda_min_ratio must be in (0, 1) and at least "
                                  "2.2250738585072014e-308 for the rule CV_1SE_CCD. Got: cv_lambda_min_ratio = " +
                                  std::string(got)});
        }
        ctrl.cv_lambda_min_ratio = 0x1p-1022;  // the smallest ratio
        expect_accepted(ctrl);
        ctrl.cv_lambda_min_ratio = 10.0;
        ctrl.lambda2 = 0.1;  // fixed: no cross-validation runs
        expect_accepted(ctrl);
        ctrl.lambda2 = -1.0;
        ctrl.lambda2_method = tg::GVSLambda2Method::AUTO;
        expect_accepted(ctrl);
    }
}

TEST_F(CTRexGVSTest, ClusteringNeedsTwoColumns) {
    // Without prior_groups the columns are clustered, which needs two of
    // them; agglomerative_cluster refused a single column only inside select() before.
    ct::MatrixXcd X1 = X_.leftCols(1);
    const ct::MatrixXcd X1_original = X1;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X1.data(), n_, 1);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);

    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 5;
    ctrl.lambda2 = 0.1;
    try {
        const tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        ADD_FAILURE() << "the construction must be refused";
    } catch (const std::invalid_argument& e) {
        const std::string text = e.what();
        EXPECT_NE(text.find("CTRexGVSSelector: without prior_groups the selector clusters the columns, which "
                            "needs at least 2 of them. Got: p = 1"),
                  std::string::npos)
            << text;
    }
    EXPECT_TRUE(X1.isApprox(X1_original, 1e-12)) << "a refused construction gives X back";

    // One prior group needs no clustering
    ctrl.prior_groups = {0};
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
    tc::CTRexResult result;
    ASSERT_NO_THROW(result = selector.select());
    EXPECT_EQ(result.selected_var.size(), 1);
}

TEST_F(CTRexGVSTest, ScalingModeParity) {
    // L2 and ZSCORE runs must produce the identical selection for the
    // default and for the rule CV_1SE_CCD, on both tracks: the selector
    // converts lambda2 to the working columns, which makes the augmented
    // systems global scalar multiples of each other, and LARS paths are
    // invariant under global column scaling.
    for (auto method : {tg::GVSLambda2Method::AUTO,
                        tg::GVSLambda2Method::CV_1SE_CCD}) {
        for (auto type : {tg::GVSType::EN, tg::GVSType::IEN}) {
            auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
            ctrl.K = 20;
            ctrl.max_dummy_multiplier = 2;
            ctrl.gvs_type = type;
            ctrl.lambda2_method = method;

            tc::CTRexResult res_l2, res_z;
            double lambda_l2 = 0.0, lambda_z = 0.0;
            // Each run on its own copy of the fixture (the restore of X is
            // exact only up to rounding).
            {
                ct::MatrixXcd X = X_;
                ct::VectorXcd y = y_;
                Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
                Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
                ctrl.scaling_mode = tc::dn::ScalingMode::L2;
                tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
                res_l2 = s.select();
                lambda_l2 = s.get_lambda2_used();
            }
            {
                ct::MatrixXcd X = X_;
                ct::VectorXcd y = y_;
                Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
                Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
                ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
                tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
                res_z = s.select();
                lambda_z = s.get_lambda2_used();
            }

            EXPECT_GT(res_l2.T_stop, 1u)
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);
            EXPECT_GT(res_l2.selected_var.sum(), 0)
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);
            EXPECT_TRUE((res_l2.selected_var.array() ==
                         res_z.selected_var.array()).all())
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);
            EXPECT_EQ(res_l2.T_stop, res_z.T_stop)
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);

            // Both modes report lambda2 for columns of norm 1
            EXPECT_NEAR(lambda_z / lambda_l2, 1.0, 1e-9)
                << "method " << static_cast<int>(method)
                << ", type " << static_cast<int>(type);
        }
    }
}

/** @brief On the IEN track L2 and ZSCORE give the same T_stop, votes and selection also where the random experiments
 *  reach the end of their paths, with p > n. There a path that goes on behind its exact fit admits columns by
 *  rounding, which differs between the two scales. Each data set is a design as the one of the fixture. */
TEST(CTRexGVSScalingModeParity, TheInformedTrackWithMoreColumnsThanRows) {
    struct DataSets {
        Eigen::Index n, p;
        std::vector<std::uint64_t> seeds;
    };
    const ctrex::utils::logging::ScopedWarningsOff quiet(true);
    for (const DataSets& sets : {DataSets{30, 60, {1348, 2368, 4057, 6334}}, DataSets{80, 40, {1000, 1003}}}) {
        const Eigen::Index n = sets.n, p = sets.p, group = 5;
        for (const std::uint64_t seed : sets.seeds) {
            ct::MatrixXcd base(n, p / group), noise(n, p), design(n, p);
            dummygen::generate_dummies(base, n, p / group, seed);
            dummygen::generate_dummies(noise, n, p, seed + 1);
            std::mt19937 gen(static_cast<std::uint32_t>(seed + 2));
            rnd::UniformReal phase(0.0, 6.28);
            for (Eigen::Index j = 0; j < p; ++j) {
                design.col(j) = std::polar(1.0, phase(gen)) * base.col(j / group) + 0.1 * noise.col(j);
            }
            const ct::VectorXcd signal = ct::Scalar(1.0, 1.0) * (design.col(0) + design.col(10) + design.col(20));
            const double noise_sd = std::sqrt(signal.squaredNorm() / static_cast<double>(n) / 16.0);
            rnd::Normal normal;
            ct::VectorXcd response = signal;
            for (Eigen::Index i = 0; i < n; ++i) { response(i) += fx::draw_complex(normal, gen, noise_sd); }

            for (const auto solver_type : {disp::CTSolverType::CTIENET, disp::CTSolverType::CTIENET_AUG}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", p = " + std::to_string(p) + ", seed " +
                             std::to_string(seed) + ", " + disp::solver_type_name(solver_type));
                const auto run = [&](tc::dn::ScalingMode mode) {
                    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
                    ctrl.K = 20;
                    ctrl.max_dummy_multiplier = 2;
                    ctrl.gvs_type = tg::GVSType::IEN;
                    ctrl.solver_type = solver_type;
                    ctrl.scaling_mode = mode;
                    ct::MatrixXcd X = design;
                    ct::VectorXcd y = response;
                    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
                    Eigen::Map<ct::VectorXcd> ym(y.data(), n);
                    return tg::CTRexGVSSelector(Xm, ym, 0.2, ctrl).select();
                };
                const tc::CTRexResult l2 = run(tc::dn::ScalingMode::L2);
                const tc::CTRexResult zscore = run(tc::dn::ScalingMode::ZSCORE);
                EXPECT_GT(l2.T_stop, 1u);
                EXPECT_GT(l2.selected_var.sum(), 0);
                EXPECT_EQ(l2.T_stop, zscore.T_stop);
                EXPECT_EQ(l2.num_dummies, zscore.num_dummies);
                EXPECT_TRUE(l2.Phi_mat.rows() == zscore.Phi_mat.rows() && l2.Phi_mat == zscore.Phi_mat) << "the votes";
                EXPECT_EQ(l2.selected_indices, zscore.selected_indices);
            }
        }
    }
}

TEST_F(CTRexGVSTest, NoneModeOnUnitL2DesignMatchesL2) {
    // ScalingMode::NONE on a copy whose columns the caller scaled to the
    // norm 1 must select identically to L2 on the raw
    // design, with the same lambda2 for the default and for the rule
    // CV_1SE_CCD: under NONE the selector converts nothing.
    ct::MatrixXcd X_unit = X_;
    for (Eigen::Index j = 0; j < p_; ++j) {
        X_unit.col(j) /= X_unit.col(j).norm();
    }

    for (auto method : {tg::GVSLambda2Method::AUTO,
                        tg::GVSLambda2Method::CV_1SE_CCD}) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.lambda2_method = method;

        tc::CTRexResult res_l2, res_none;
        double lambda_l2 = 0.0, lambda_none = 0.0;
        {
            ctrl.scaling_mode = tc::dn::ScalingMode::L2;
            Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
            Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
            tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
            res_l2 = s.select();
            lambda_l2 = s.get_lambda2_used();
        }
        {
            ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
            Eigen::Map<ct::MatrixXcd> Xm(X_unit.data(), n_, p_);
            Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
            tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
            res_none = s.select();
            lambda_none = s.get_lambda2_used();
        }

        EXPECT_TRUE((res_l2.selected_var.array() ==
                     res_none.selected_var.array()).all())
            << "method " << static_cast<int>(method);
        EXPECT_EQ(res_l2.T_stop, res_none.T_stop)
            << "method " << static_cast<int>(method);
        EXPECT_NEAR(lambda_none / lambda_l2, 1.0, 1e-9)
            << "method " << static_cast<int>(method);
    }
}

TEST_F(CTRexGVSTest, EveryRuleRunsOnTheIenTrackWhenItIsNamed) {
    // The rules are options beside the fixed default. Each one runs its cross-validation on the IEN track, and
    // the run uses the pick of its class at the fold seed of the control.
    namespace ms = ctrex::ml_methods::model_selection;
    using Method = tg::GVSLambda2Method;
    ct::VectorXi groups(p_);
    for (Eigen::Index j = 0; j < p_; ++j) { groups(j) = true_groups_[static_cast<std::size_t>(j)]; }
    ms::InformedElasticNetCV informed;
    informed.fit(X_, y_, groups, /*n_folds=*/10, /*n_lambda2=*/8, /*lambda2_ratio=*/1e4, /*n_lambda1=*/8,
                 /*lambda1_min_ratio=*/-1.0, /*seed=*/5u, /*max_iter=*/100000,
                 ms::InformedElasticNetCV::default_tolerance, /*dfmax_ratio=*/0.8, /*intercept=*/false);
    ms::ElasticNetCV ridge;
    ridge.fit(X_, y_ / (y_.norm() / std::sqrt(static_cast<double>(n_))), /*alpha=*/0.0,
              /*n_folds=*/10, /*n_lambda=*/100, /*lambda_min_ratio=*/1e-3, /*seed=*/5u, /*standardize=*/true,
              /*intercept=*/false);
    ASSERT_NE(informed.get_cv_1se(), informed.get_cv_min()) << "the two rules of the IEN geometry differ here";

    for (const auto& [method, pick] : {std::pair{Method::CV_1SE_CCD, ridge.get_cv_1se()},
                                       std::pair{Method::CV_1SE_IEN_CCD, informed.get_cv_1se()},
                                       std::pair{Method::CV_MIN_IEN_CCD, informed.get_cv_min()}}) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.lambda2_method = method;
        ctrl.cv_seed = 5;
        ctrl.cv_n_lambda2 = 8;  // a small 2D scan
        ctrl.cv_n_lambda1 = 8;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        s.select();
        EXPECT_TRUE(s.get_lambda2_cv_diagnostics().ran) << "method " << static_cast<int>(method);
        EXPECT_NEAR(s.get_lambda2_used(), pick, 1e-9 * pick) << "method " << static_cast<int>(method);
    }
}

TEST(CTRexGVSRules, UnderCenterARuleFitsAnInterceptInEveryFold) {
    // The working X and y are centered then, but the rows of a fold are not. So a rule without an intercept has the
    // grid of the rule with one and picks another value of it for some of the fold seeds. The two rules of the
    // informed elastic net are counted together, because one fit serves both.
    namespace ms = ctrex::ml_methods::model_selection;
    using Method = tg::GVSLambda2Method;
    const double tol = ms::InformedElasticNetCV::default_tolerance;
    const Eigen::Index size = 4;
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{30, 12}, {14, 24}}) {
        ct::MatrixXcd base(n, p / size), own(n, p), error(n, 1), X_raw(n, p);
        dummygen::generate_dummies(base, n, p / size, 81);
        dummygen::generate_dummies(own, n, p, 82);
        dummygen::generate_dummies(error, n, 1, 83);
        ct::VectorXi groups(p);
        std::vector<Eigen::Index> prior_groups;
        for (Eigen::Index j = 0; j < p; ++j) {
            X_raw.col(j) = base.col(j / size) + own.col(j);
            groups(j) = static_cast<int>(j / size);
            prior_groups.push_back(j / size);
        }
        const ct::VectorXcd y_raw = X_raw.col(0) + X_raw.col(1) + X_raw.col(5) + 0.5 * error.col(0);
        const ct::MatrixXcd X_centered = X_raw.rowwise() - X_raw.colwise().mean();
        const ct::VectorXcd y_centered = (y_raw.array() - y_raw.mean()).matrix();
        const ct::VectorXcd y_unit = y_centered / (y_centered.norm() / std::sqrt(static_cast<double>(n)));
        int ridge_differs = 0, informed_differs = 0;
        for (const auto method : {Method::CV_1SE_CCD, Method::CV_1SE_IEN_CCD, Method::CV_MIN_IEN_CCD}) {
            int& differs = method == Method::CV_1SE_CCD ? ridge_differs : informed_differs;
            for (unsigned int seed = 0; seed < 10; ++seed) {
                const auto pick = [&](bool intercept) {
                    if (method == Method::CV_1SE_CCD) {
                        ms::ElasticNetCV ridge;
                        ridge.fit(X_centered, y_unit, 0.0, 5, 100, 1e-3, seed, true, intercept);
                        return ridge.get_cv_1se();
                    }
                    ms::InformedElasticNetCV informed;
                    informed.fit(X_centered, y_centered, groups, 5, 40, 1e4, 12, -1.0, seed, 100000, tol, 0.8,
                                 intercept);
                    return method == Method::CV_1SE_IEN_CCD ? informed.get_cv_1se() : informed.get_cv_min();
                };
                const double with = pick(true);
                if (std::abs(pick(false) - with) > 1e-6 * with) { ++differs; }

                ct::MatrixXcd X = X_raw;
                ct::VectorXcd y = y_raw;
                Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
                Eigen::Map<ct::VectorXcd> ym(y.data(), n);
                auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
                ctrl.gvs_type = tg::GVSType::IEN;
                ctrl.prior_groups = prior_groups;
                ctrl.lambda2_method = method;
                ctrl.center = true;
                ctrl.cv_seed = seed;
                ctrl.cv_n_folds = 5;
                ctrl.cv_n_lambda2 = 40;
                ctrl.cv_n_lambda1 = 12;
                const ctrex::utils::logging::ScopedWarningsOff quiet(true);
                GVSDummyProbe s(Xm, ym, 0.2, ctrl);
                s.on_select_begin();
                EXPECT_NEAR(s.get_lambda2_used(), with, 1e-9 * with)
                    << "n = " << n << ", method " << static_cast<int>(method) << ", fold seed " << seed;
            }
        }
        EXPECT_GT(ridge_differs, 1) << "n = " << n;
        EXPECT_GT(informed_differs, 1) << "n = " << n;
    }
}

TEST_F(CTRexGVSTest, IenetOracleRequiresIENTrackAndFillsDiagnostics) {
    // Misuse gate: the IEN-geometry oracles consume the group structure and
    // must refuse the EN track, at construction.
    {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.gvs_type = tg::GVSType::EN;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_IEN_CCD;
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
        EXPECT_THROW(tg::CTRexGVSSelector(Xm, ym, 0.2, ctrl), std::invalid_argument);
    }

    // IEN + CV_1SE_IEN_CCD end-to-end: positive solver-scale lambda2 and a
    // populated tuner health record (structural fields are IEN-only).
    {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_IEN_CCD;
        ctrl.cv_n_lambda2 = 8;
        ctrl.cv_n_lambda1 = 8;
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        const auto result = s.select();
        EXPECT_GT(s.get_lambda2_used(), 0.0);
        EXPECT_EQ(result.selected_var.size(), p_);
        const auto& diag = s.get_lambda2_cv_diagnostics();
        EXPECT_TRUE(diag.ran);
        EXPECT_GT(diag.seconds, 0.0);
        EXPECT_GT(diag.support_cap, 0);
    }

    // User-supplied lambda2: no tuner runs, the record says so.
    {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.lambda2 = 0.42;
        Eigen::Map<ct::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y_.data(), n_);
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        s.select();
        EXPECT_FALSE(s.get_lambda2_cv_diagnostics().ran);
    }
}

TEST_F(CTRexGVSTest, TheSupportCapOfTheTunerFollowsTheControl) {
    // cv_dfmax_ratio is the share of the smallest training fold (72 of 80 rows) that caps the supports. A tight
    // cap ends the path of the pick, which the record and the warning say. The run itself goes on with the pick.
    const auto run = [&](double ratio, std::vector<std::string>& warnings) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_IEN_CCD;
        ctrl.cv_n_lambda2 = 8;
        ctrl.cv_n_lambda1 = 8;
        ctrl.cv_dfmax_ratio = ratio;
        ctrex::utils::logging::ScopedWarningCollector collector;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        s.select();
        warnings = collector.take();
        return s.get_lambda2_cv_diagnostics();
    };
    std::vector<std::string> warnings;
    const auto tight = run(0.05, warnings);
    EXPECT_EQ(tight.dfmax_ratio, 0.05);
    EXPECT_EQ(tight.support_cap, 3);
    EXPECT_TRUE(tight.profile_at_edge);
    EXPECT_TRUE(tight.profile_at_support_cap);
    ASSERT_EQ(warnings.size(), 1u);
    EXPECT_NE(warnings[0].find("CTRexGVSSelector: the rule CV_1SE_IEN_CCD returned lambda2 = "), std::string::npos)
        << warnings[0];
    EXPECT_NE(warnings[0].find("The support cap of 3 nonzero coefficients ended the path (cv_dfmax_ratio = 0.05)"),
              std::string::npos) << warnings[0];

    EXPECT_EQ(run(0.8, warnings).support_cap, 57);
    const auto uncapped = run(0.0, warnings);
    EXPECT_EQ(uncapped.support_cap, -1);
    EXPECT_FALSE(uncapped.profile_at_support_cap);
}

TEST_F(CTRexGVSTest, APickOnTheEdgeOfTheRidgeGridIsRecordedAndWarned) {
    // The ridge curve of a response that X does not explain is flat, so CV_1SE_CCD returns the first of its
    // values, for n > p and for p > n. With the response of the fixture the pick lies inside the grid.
    ct::VectorXcd noise(n_);
    std::mt19937 gen(91);
    rnd::Normal normal;
    for (Eigen::Index i = 0; i < n_; ++i) { noise(i) = fx::draw_complex(normal, gen); }

    const auto run = [&](const ct::VectorXcd& response, Eigen::Index rows, Eigen::Index n_lambda, double epsilon,
                         std::vector<std::string>& warnings) {
        ct::MatrixXcd X = X_.topRows(rows);
        ct::VectorXcd y = response.head(rows);
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), rows, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), rows);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_CCD;
        ctrl.cv_n_lambda = n_lambda;
        ctrl.cv_lambda_min_ratio = epsilon;
        ctrex::utils::logging::ScopedWarningCollector collector;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        s.select();
        warnings = collector.take();
        return s.get_lambda2_cv_diagnostics();
    };
    std::vector<std::string> warnings;
    for (const Eigen::Index rows : {n_, Eigen::Index{30}}) {
        SCOPED_TRACE("n = " + std::to_string(rows));
        const auto edge = run(noise, rows, 50, 1e-3, warnings);
        EXPECT_TRUE(edge.at_grid_edge);
        EXPECT_EQ(edge.grid_index, 0);
        EXPECT_EQ(edge.grid_size, 50);
        ASSERT_EQ(warnings.size(), 1u);
        EXPECT_NE(warnings[0].find("CTRexGVSSelector: the rule CV_1SE_CCD returned lambda2 = "), std::string::npos)
            << warnings[0];
        EXPECT_NE(warnings[0].find("It is the first of the 50 values of its grid"), std::string::npos) << warnings[0];

        const auto inside = run(y_, rows, 50, 1e-3, warnings);
        EXPECT_TRUE(inside.ran);
        EXPECT_FALSE(inside.at_grid_edge);
        EXPECT_GT(inside.grid_index, 0);
        EXPECT_LT(inside.grid_index, inside.grid_size - 1);
        EXPECT_TRUE(warnings.empty());
    }

    // Without noise the curve falls to the last value. That is an edge on the full grid, and none where the
    // deviance rules cut the grid short, because the fit is saturated there.
    const ct::VectorXcd exact = X_.col(0) + X_.col(10) + X_.col(20);
    const auto full = run(exact, n_, 5, 1e-6, warnings);
    EXPECT_EQ(full.grid_size, 5);
    EXPECT_EQ(full.grid_index, 4);
    EXPECT_TRUE(full.at_grid_edge);
    ASSERT_EQ(warnings.size(), 1u);
    EXPECT_NE(warnings[0].find("It is the last of the 5 values of its grid"), std::string::npos) << warnings[0];
    const auto cut = run(exact, n_, 5, 1e-8, warnings);
    EXPECT_LT(cut.grid_size, 5);
    EXPECT_EQ(cut.grid_index, cut.grid_size - 1);
    EXPECT_FALSE(cut.at_grid_edge);
    EXPECT_TRUE(warnings.empty());
}

TEST(CTRexGVSRules, FitsWithoutConvergenceAreRecordedAndWarned) {
    // Pairs of almost equal columns and a response along the difference of the first pair: the coordinate descent
    // of the ridge rule crawls at the small lambda of a wide grid. With columns that differ every fit converges.
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{20, 4}, {12, 16}}) {
        for (const double own : {3e-3, 1.0}) {
            SCOPED_TRACE("n = " + std::to_string(n) + ", own part " + std::to_string(own));
            ct::MatrixXcd base(n, p / 2), noise(n, p), error(n, 1), X(n, p);
            dummygen::generate_dummies(base, n, p / 2, 71);
            dummygen::generate_dummies(noise, n, p, 72);
            dummygen::generate_dummies(error, n, 1, 73);
            auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
            for (Eigen::Index j = 0; j < p; ++j) {
                X.col(j) = base.col(j / 2) + own * noise.col(j);
                ctrl.prior_groups.push_back(j / 2);
            }
            ct::VectorXcd y = (X.col(0) - X.col(1)) / own + 0.1 * error.col(0);
            Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
            Eigen::Map<ct::VectorXcd> ym(y.data(), n);
            ctrl.K = 5;
            ctrl.max_dummy_multiplier = 1;
            ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_CCD;
            ctrl.cv_lambda_min_ratio = 1e-9;
            ctrl.cv_n_lambda = 10;
            ctrl.cv_n_folds = 4;
            ctrex::utils::logging::ScopedWarningCollector collector;
            tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
            s.select();
            const Eigen::Index count = s.get_lambda2_cv_diagnostics().num_nonconverged;
            EXPECT_EQ(count > 0, own < 1.0);
            int warned = 0;
            for (const std::string& warning : collector.take()) {
                if (warning.find("CTRexGVSSelector: the cross-validation of the rule CV_1SE_CCD holds " +
                                 std::to_string(count) + " fit") != std::string::npos) { ++warned; }
            }
            EXPECT_EQ(warned, own < 1.0 ? 1 : 0);
        }
    }
}

TEST_F(CTRexGVSTest, UnderNoneARulePicksForColumnsOfNormOne) {
    // Under NONE the working columns are those of the caller, here of the norms 0.5 to 2. A rule scales its copy to
    // norm 1 all the same, so its pick is the one under L2, with and without centering.
    using Method = tg::GVSLambda2Method;
    for (const Eigen::Index n : {n_, Eigen::Index{24}}) {
        ct::MatrixXcd design = X_.topRows(n);
        for (Eigen::Index j = 0; j < p_; ++j) {
            design.col(j) *= (0.5 + 1.5 * static_cast<double>(j) / static_cast<double>(p_ - 1)) / design.col(j).norm();
        }
        for (const bool center : {false, true}) {
            for (const auto method : {Method::CV_1SE_CCD, Method::CV_1SE_IEN_CCD, Method::CV_MIN_IEN_CCD}) {
                const auto pick = [&](tc::dn::ScalingMode mode) {
                    ct::MatrixXcd X = design;
                    ct::VectorXcd y = y_.head(n);
                    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p_);
                    Eigen::Map<ct::VectorXcd> ym(y.data(), n);
                    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
                    ctrl.K = 5;
                    ctrl.max_dummy_multiplier = 1;
                    ctrl.gvs_type = tg::GVSType::IEN;
                    ctrl.lambda2_method = method;
                    ctrl.scaling_mode = mode;
                    ctrl.center = center;
                    ctrl.cv_n_folds = 5;
                    ctrl.cv_n_lambda2 = 8;
                    ctrl.cv_n_lambda1 = 8;
                    const ctrex::utils::logging::ScopedWarningsOff quiet(true);
                    tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
                    s.select();
                    return s.get_lambda2_used();
                };
                const double under_l2 = pick(tc::dn::ScalingMode::L2);
                EXPECT_NEAR(pick(tc::dn::ScalingMode::NONE), under_l2, 1e-9 * under_l2)
                    << "n = " << n << ", center " << center << ", method " << static_cast<int>(method);
            }
        }
    }
}

TEST_F(CTRexGVSTest, TheUnitsOfXAndYMoveNoPickOfARule) {
    // Under NONE a rule gets the columns in the units of the caller. X times 2^-60 moves the pick of no rule, and y
    // times 2^-60 not that of the ridge rule. The other two follow the units of y.
    using Method = tg::GVSLambda2Method;
    for (const Eigen::Index n : {n_, Eigen::Index{24}}) {
        for (const bool center : {false, true}) {
            for (const auto method : {Method::CV_1SE_CCD, Method::CV_1SE_IEN_CCD, Method::CV_MIN_IEN_CCD}) {
                const auto pick = [&](double unit_X, double unit_y) {
                    ct::MatrixXcd X = unit_X * X_.topRows(n);
                    ct::VectorXcd y = unit_y * y_.head(n);
                    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p_);
                    Eigen::Map<ct::VectorXcd> ym(y.data(), n);
                    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
                    ctrl.gvs_type = tg::GVSType::IEN;
                    ctrl.lambda2_method = method;
                    ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
                    ctrl.center = center;
                    ctrl.cv_n_folds = 5;
                    ctrl.cv_n_lambda2 = 8;
                    ctrl.cv_n_lambda1 = 8;
                    const ctrex::utils::logging::ScopedWarningsOff quiet(true);
                    GVSDummyProbe s(Xm, ym, 0.2, ctrl);
                    s.on_select_begin();
                    return s.get_lambda2_used();
                };
                SCOPED_TRACE("n = " + std::to_string(n) + ", center " + std::to_string(center) + ", method " +
                             std::to_string(static_cast<int>(method)));
                const double expected = pick(1.0, 1.0);
                EXPECT_NEAR(pick(0x1p-60, 1.0), expected, 1e-9 * expected);
                if (method == Method::CV_1SE_CCD) {
                    EXPECT_NEAR(pick(1.0, 0x1p-60), expected, 1e-9 * expected);
                } else {
                    EXPECT_GT(pick(1.0, 0x1p-60), 0.0) << "accepted, with a value of the grid in the units of y";
                }
            }
        }
    }
}

TEST_F(CTRexGVSTest, IenetOracleScalingModeParity) {
    // The IEN tuner standardizes internally, so its pick does not depend on
    // the working columns. The selector converts it to them (factor n - 1
    // under ZSCORE), so both modes select alike, as for the default.
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 2;
    ctrl.gvs_type = tg::GVSType::IEN;
    ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_IEN_CCD;
    ctrl.cv_n_lambda2 = 8;
    ctrl.cv_n_lambda1 = 8;

    tc::CTRexResult res_l2, res_z;
    double lambda_l2 = 0.0, lambda_z = 0.0;
    // Each run on its own copy of the fixture (the restore of X is exact only
    // up to rounding).
    {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        ctrl.scaling_mode = tc::dn::ScalingMode::L2;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        res_l2 = s.select();
        lambda_l2 = s.get_lambda2_used();
    }
    {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        ctrl.scaling_mode = tc::dn::ScalingMode::ZSCORE;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        res_z = s.select();
        lambda_z = s.get_lambda2_used();
    }

    EXPECT_GT(res_l2.T_stop, 1u);
    EXPECT_GT(res_l2.selected_var.sum(), 0);
    EXPECT_TRUE((res_l2.selected_var.array() == res_z.selected_var.array())
                    .all());
    EXPECT_EQ(res_l2.T_stop, res_z.T_stop);
    EXPECT_NEAR(lambda_z / lambda_l2, 1.0, 1e-9);  // both for columns of norm 1
}

TEST_F(CTRexGVSTest, TheDefaultOfBothTracksIsAFixedLambda2) {
    // Without a value and without a rule both tracks run lambda2 = 3 on columns of norm 1. No cross-validation
    // runs, the run is bit for bit the one of the value named, and the value reported is 3 for z-scored columns too.
    const auto run = [&](tg::GVSType type, tc::dn::ScalingMode scaling, double lambda2) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.gvs_type = type;
        ctrl.scaling_mode = scaling;
        ctrl.lambda2 = lambda2;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        s.select();
        return s.get_result();
    };
    const double fixed = tg::CTRexGVSSelector::default_lambda2;
    ASSERT_EQ(fixed, 3.0);

    for (const auto type : {tg::GVSType::EN, tg::GVSType::IEN}) {
        SCOPED_TRACE(type == tg::GVSType::EN ? "EN" : "IEN");
        const tg::CTRexGVSResult by_default = run(type, tc::dn::ScalingMode::L2, -1.0);
        const tg::CTRexGVSResult by_name = run(type, tc::dn::ScalingMode::L2, fixed);
        EXPECT_EQ(by_default.lambda2_used, fixed);
        EXPECT_FALSE(by_default.lambda2_cv_diagnostics.ran) << "the default runs no cross-validation";
        EXPECT_FALSE(by_name.lambda2_cv_diagnostics.ran);
        EXPECT_EQ(by_default.T_stop, by_name.T_stop);
        EXPECT_TRUE((by_default.selected_var.array() == by_name.selected_var.array()).all());
        EXPECT_TRUE((by_default.Phi_mat.array() == by_name.Phi_mat.array()).all());

        const tg::CTRexGVSResult zscored = run(type, tc::dn::ScalingMode::ZSCORE, -1.0);
        EXPECT_EQ(zscored.lambda2_used, fixed);
        EXPECT_FALSE(zscored.lambda2_cv_diagnostics.ran);
    }
}

TEST_F(CTRexGVSTest, TheCrossValidatedRuleDoesNotFollowTheUnitsOfTheResponse) {
    // CV_1SE_CCD cross-validates the response over its scale. A response in any other units gives the same
    // lambda2 and the same selection, with and without centering.
    auto run = [&](double units, bool center, double& used, bool& ran) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_ * units;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 2;
        ctrl.center = center;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_CCD;
        ctrl.cv_seed = 5;
        tg::CTRexGVSSelector s(Xm, ym, 0.2, ctrl);
        const ct::VectorXi selected = s.select().selected_var;
        used = s.get_lambda2_used();
        ran = s.get_lambda2_cv_diagnostics().ran;
        return selected;
    };
    for (const bool center : {false, true}) {
        double used = 0.0;
        bool ran = false;
        const ct::VectorXi selected = run(1.0, center, used, ran);
        EXPECT_TRUE(ran);
        EXPECT_GT(used, 0.0);
        for (const double units : {1e-150, 1e-30, 1e-13, 1e-3, 1e3, 1e30, 1e150}) {
            double used_units = 0.0;
            bool ran_units = false;
            const ct::VectorXi selected_units = run(units, center, used_units, ran_units);
            EXPECT_NEAR(used_units, used, 1e-9 * used) << "units " << units << ", center " << center;
            EXPECT_TRUE((selected.array() == selected_units.array()).all())
                << "units " << units << ", center " << center;
        }

        // The value is the lambda.1se of the class over the root mean square of the response, both with an
        // intercept exactly when the selector centers
        ctrex::ml_methods::model_selection::ElasticNetCV cv;
        cv.fit(X_, y_, /*alpha=*/0.0, /*n_folds=*/10, /*n_lambda=*/100, /*lambda_min_ratio=*/1e-3, /*seed=*/5u,
               /*standardize=*/true, /*intercept=*/center);
        const ct::Scalar mean = center ? y_.mean() : ct::Scalar(0.0, 0.0);
        const double scale = (y_.array() - mean).matrix().norm() / std::sqrt(static_cast<double>(n_));
        EXPECT_NEAR(used, cv.get_cv_1se() / scale, 1e-9 * used);
    }
}

TEST_F(CTRexGVSTest, TheCrossValidatedRuleNeedsAResponseWithVariation) {
    // A response without variation has no scale to divide by: a zero one, and a constant one where the selector
    // centers. Without centering the rule fits no intercept, and a constant response is data like any other.
    const auto refused = [&](const ct::VectorXcd& response, bool center, const std::string& what) {
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = response;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.center = center;
        ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_CCD;
        ctrex::utils::logging::ScopedWarningCollector collector;
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        try {
            selector.select();
            ADD_FAILURE() << what << ": a response without variation must be refused by the rule";
        } catch (const std::invalid_argument& e) {
            EXPECT_EQ(std::string(e.what()),
                      std::string("CTRexGVSSelector: the rule CV_1SE_CCD of lambda2_method needs a response ") +
                          (center ? "with variation" : "that is not zero") +
                          ". Give lambda2 a value, or leave lambda2_method at its default.")
                << what;
        }
    };
    const ct::VectorXcd constant = ct::VectorXcd::Constant(n_, ct::Scalar(0.3, 0.7));
    refused(constant, true, "constant, centered by the selector");
    refused(ct::VectorXcd::Zero(n_), false, "zero");
    refused(ct::VectorXcd::Zero(n_), true, "zero, centered by the selector");

    ct::MatrixXcd X = X_;
    ct::VectorXcd y = constant;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 5;
    ctrl.lambda2_method = tg::GVSLambda2Method::CV_1SE_CCD;
    ctrex::utils::logging::ScopedWarningCollector collector;
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
    EXPECT_NO_THROW(selector.select());
    EXPECT_GT(selector.get_lambda2_used(), 0.0);
}

TEST_F(CTRexGVSTest, LambdaOverTheScaleOfTheResponseIsTheRidgeOnColumnsOfNormOne) {
    // The conversion behind CV_1SE_CCD: the ridge fit of the cross-validation class at lambda is the ridge
    // regression on centered columns of norm 1 with the penalty lambda over the scale of the response.
    const double lambda = 0.37;
    ct::VectorXd grid(1);
    grid << lambda;
    // The class iterates: a tolerance of 1e-13 brings its fit to the closed form
    ctrex::ml_methods::model_selection::ElasticNet ridge;
    ridge.fit(X_, y_, grid, /*alpha=*/0.0, /*standardize=*/true, /*intercept=*/true,
              /*max_iter=*/1000000, /*tol=*/1e-13);
    ASSERT_TRUE(ridge.get_converged());
    const ct::VectorXcd beta = ridge.get_coef().col(0);

    ct::MatrixXcd X_unit = X_;
    ct::VectorXd norms(p_);
    for (Eigen::Index j = 0; j < p_; ++j) {
        X_unit.col(j).array() -= X_unit.col(j).mean();
        norms(j) = X_unit.col(j).norm();
        X_unit.col(j) /= norms(j);
    }
    const ct::VectorXcd y_centered = (y_.array() - y_.mean()).matrix();
    const double scale = y_centered.norm() / std::sqrt(static_cast<double>(n_));
    const auto ridge_of = [&](double penalty) {
        const ct::MatrixXcd gram =
            X_unit.adjoint() * X_unit + penalty * ct::MatrixXcd::Identity(p_, p_);
        ct::VectorXcd solution = gram.llt().solve(X_unit.adjoint() * y_centered);
        solution.array() /= norms.array();
        return solution;
    };
    const ct::VectorXcd expected = ridge_of(lambda / scale);
    EXPECT_LE((beta - expected).norm(), 1e-9 * expected.norm());

    // A factor p / 2 in place of the scale gives another fit
    const ct::VectorXcd other = ridge_of(lambda * static_cast<double>(p_) / 2.0);
    EXPECT_GT((beta - other).norm(), 0.1 * expected.norm());
}

// ---------------------------------------------------------------------------
// Solver-encapsulated architecture: solver_type picks the native solver or
// its wrapper, whose paths agree up to rounding errors before the row bound,
// so the SELECTIONS must coincide (same seed => same dummies => same paths).
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, ENSolverRealizationsSelectIdentically) {
    auto run = [&](disp::CTSolverType solver_type) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = tg::GVSType::EN;
        ctrl.solver_type = solver_type;
        ctrl.corr_max = 0.5;

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        return selector.select();
    };

    const auto res_native = run(disp::CTSolverType::CTENET);
    const auto res_aug = run(disp::CTSolverType::CTENET_AUG);
    EXPECT_GT(res_native.T_stop, 1u);
    EXPECT_GT(res_native.selected_var.sum(), 0);
    EXPECT_TRUE((res_native.selected_var.array() ==
                 res_aug.selected_var.array()).all())
        << "native CTENET and CTENET_AUG must select identically";
}

TEST_F(CTRexGVSTest, IENSolverRealizationsSelectIdentically) {
    auto run = [&](disp::CTSolverType solver_type) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.solver_type = solver_type;
        ctrl.corr_max = 0.5;

        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        return selector.select();
    };

    const auto res_aug = run(disp::CTSolverType::CTIENET_AUG);
    const auto res_native = run(disp::CTSolverType::CTIENET);
    EXPECT_GT(res_aug.T_stop, 1u);
    EXPECT_GT(res_aug.selected_var.sum(), 0);
    EXPECT_TRUE((res_native.selected_var.array() ==
                 res_aug.selected_var.array()).all())
        << "native CTIENET and CTIENET_AUG must select identically";
    EXPECT_EQ(res_aug.selected_var.size(), p_);
}

// The native solvers are the default of both tracks, through the one field solver_type: its default CTENET
// stands for CTIENET on the IEN track. The wrappers are the cross-check of their paths.
TEST_F(CTRexGVSTest, TheNativeSolversAreTheDefaultOfBothTracks) {
    EXPECT_EQ(tg::CTRexGVSControl{}.solver_type, disp::CTSolverType::CTENET);

    auto default_solver_of = [&](tg::GVSType gvs_type) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.gvs_type = gvs_type;
        ct::MatrixXcd X = X_;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        return GVSDummyProbe(Xm, ym, 0.2, ctrl).solver_type();
    };
    EXPECT_EQ(default_solver_of(tg::GVSType::EN), disp::CTSolverType::CTENET);
    EXPECT_EQ(default_solver_of(tg::GVSType::IEN), disp::CTSolverType::CTIENET);
}

// ---------------------------------------------------------------------------
// Route 1: prior_groups skips the HAC and uses the labels directly.
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, PriorGroupsRouteHonorsLabels) {
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 3;
    ctrl.gvs_type = tg::GVSType::EN;
    // Oracle labels: the TRUE groups (0-based)
    ctrl.prior_groups.resize(static_cast<std::size_t>(p_));
    for (Eigen::Index j = 0; j < p_; ++j) {
        ctrl.prior_groups[static_cast<std::size_t>(j)] = j / group_size_;
    }

    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
    selector.select();

    const auto& result = selector.get_result();
    EXPECT_EQ(result.num_groups, static_cast<std::size_t>(n_groups_));
    EXPECT_EQ(result.hc_linkage_used, "prior");
    ASSERT_EQ(result.assigned_groups.size(), p_);
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_EQ(result.assigned_groups(j), static_cast<int>(j / group_size_))
            << "prior label not honored at variable " << j;
    }
}

// ---------------------------------------------------------------------------
// The result of T-Rex+GVS: its defaults, its getters, the names of the groups
// and the origin of the groups.
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, TheResultHoldsItsDefaultsBeforeSelect) {
    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    const tg::CTRexGVSSelector selector(Xm, ym, 0.2, fx::quiet_control<tg::CTRexGVSControl>(11));

    const tg::CTRexGVSResult& result = selector.get_result();
    EXPECT_EQ(result.lambda2_used, -1.0);
    EXPECT_FALSE(result.lambda2_cv_diagnostics.ran);
    EXPECT_EQ(result.gvs_type, tg::GVSType::EN);
    EXPECT_EQ(result.num_groups, 0u);
    EXPECT_TRUE(result.hc_linkage_used.empty());
    EXPECT_EQ(result.assigned_groups.size(), 0);
    EXPECT_TRUE(result.group_labels.empty());
    EXPECT_EQ(result.T_stop, 0u) << "the base part is empty as well";
    EXPECT_EQ(selector.get_lambda2_used(), -1.0);
    EXPECT_EQ(selector.get_num_groups(), 0u);
}

TEST_F(CTRexGVSTest, TheGettersReadTheResult) {
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 2;
    ctrl.gvs_type = tg::GVSType::IEN;
    ctrl.lambda2 = 0.3;
    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
    const tc::CTRexResult returned = selector.select();

    const tg::CTRexGVSResult& result = selector.get_result();
    EXPECT_EQ(selector.get_gvs_type(), tg::GVSType::IEN);
    EXPECT_EQ(result.gvs_type, tg::GVSType::IEN);
    EXPECT_EQ(selector.get_lambda2_used(), 0.3);
    EXPECT_EQ(result.lambda2_used, 0.3);
    EXPECT_EQ(selector.get_num_groups(), result.num_groups);
    EXPECT_EQ(selector.get_hc_linkage_used(), result.hc_linkage_used);
    EXPECT_EQ(selector.get_assigned_groups(), result.assigned_groups);
    EXPECT_EQ(selector.get_group_labels(), result.group_labels);
    EXPECT_FALSE(selector.get_lambda2_cv_diagnostics().ran) << "lambda2 came from the caller";
    EXPECT_FALSE(result.lambda2_cv_diagnostics.ran);

    // The ids are 0-based and use every id below num_groups
    ASSERT_EQ(result.assigned_groups.size(), p_);
    EXPECT_EQ(result.assigned_groups.minCoeff(), 0);
    EXPECT_EQ(static_cast<std::size_t>(result.assigned_groups.maxCoeff()) + 1, result.num_groups);

    // The base part is the result that select() returned
    EXPECT_EQ(result.selected_indices, returned.selected_indices);
    EXPECT_EQ(result.T_star, returned.T_star);
    EXPECT_EQ(result.v_thresh, returned.v_thresh);
}

/** @brief After the setup the result holds the groups of the setup, supplied or found by the clustering, and the
 *  setup holds one factor per group for the kind of the dummies in use. */
TEST_F(CTRexGVSTest, TheResultHoldsTheGroupsOfTheSetup) {
    for (const bool supplied : {true, false}) {
        for (const bool matched : {true, false}) {
            SCOPED_TRACE(std::string(supplied ? "prior groups, " : "clustering, ") +
                         (matched ? "MATCHED" : "COMPLEX_GAUSSIAN"));
            auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
            ctrl.lambda2 = 0.1;  // fixed: no cross-validation
            if (!matched) { ctrl.dummy_distribution = dummygen::DummyDistribution::complex_gaussian(); }
            if (supplied) {
                ctrl.prior_groups = interleaved_groups();
                for (Eigen::Index m = 0; m < n_groups_; ++m) {
                    ctrl.group_labels.push_back("block " + std::to_string(m));
                }
            }
            ct::MatrixXcd X = X_;
            ct::VectorXcd y = y_;
            Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
            GVSDummyProbe probe(Xm, ym, 0.2, ctrl);
            probe.on_select_begin();

            const tg::GVSSetupResult& setup = probe.gvs_setup_;
            const tg::CTRexGVSResult& result = probe.get_result();
            EXPECT_EQ(setup.num_groups, static_cast<std::size_t>(n_groups_));
            EXPECT_EQ(setup.hc_linkage_used, supplied ? "prior" : "single");
            EXPECT_EQ(result.num_groups, setup.num_groups);
            EXPECT_EQ(result.group_labels, setup.group_labels);
            EXPECT_EQ(result.hc_linkage_used, setup.hc_linkage_used);
            ASSERT_EQ(setup.assigned_groups.size(), p_);
            ASSERT_EQ(result.assigned_groups.size(), p_);
            EXPECT_EQ(result.assigned_groups, setup.assigned_groups);
            EXPECT_EQ(matched ? setup.matched_cluster_factors.size() : setup.cholesky_lower_list.size(),
                      setup.num_groups);
        }
    }
}

TEST_F(CTRexGVSTest, TheOriginOfTheGroupsIsNamed) {
    const std::vector<std::pair<hac::LinkageMethod, std::string>> linkages = {
        {hac::LinkageMethod::SINGLE, "single"},
        {hac::LinkageMethod::COMPLETE, "complete"},
        {hac::LinkageMethod::AVERAGE, "average"},
        {hac::LinkageMethod::WPGMA, "wpgma"}};
    for (const auto& [linkage, name] : linkages) {
        tg::CTRexGVSResult result;
        run_gvs(tg::GVSType::EN, linkage, &result);
        EXPECT_EQ(result.hc_linkage_used, name);
    }
}

TEST_F(CTRexGVSTest, GroupLabelsNameThePriorGroups) {
    const std::string who = "CTRexGVSSelector: ";
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 2;
    ctrl.lambda2 = 0.1;

    // Without prior_groups the clustering numbers the groups itself: no names
    ctrl.group_labels = {"a", "b"};
    expect_refused(ctrl, {who + "group_labels names the groups of prior_groups and needs them",
                         "2 labels and no prior_groups"});

    // One name per group
    for (Eigen::Index j = 0; j < p_; ++j) { ctrl.prior_groups.push_back(j / group_size_); }
    const auto num_groups = static_cast<std::size_t>(n_groups_);
    ctrl.group_labels.assign(num_groups - 1, "group");
    expect_refused(ctrl, {who + "group_labels must have one entry per group",
                         std::to_string(num_groups - 1) + " entries and " + std::to_string(num_groups) + " groups"});

    ctrl.group_labels.clear();
    for (std::size_t m = 0; m < num_groups; ++m) { ctrl.group_labels.push_back("block " + std::to_string(m)); }
    ct::MatrixXcd X = X_;
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
    selector.select();
    EXPECT_EQ(selector.get_result().group_labels, ctrl.group_labels);
    EXPECT_EQ(selector.get_group_labels(), ctrl.group_labels);
    EXPECT_EQ(selector.get_result().hc_linkage_used, "prior");

    // No names are no error
    ctrl.group_labels.clear();
    expect_accepted(ctrl);
}

TEST_F(CTRexGVSTest, PriorGroupsValidationThrows) {
    // The ids are checked at construction and bounded by p before any vector
    // is sized by the largest id.
    auto control = [](std::vector<Eigen::Index> groups) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.prior_groups = std::move(groups);
        return ctrl;
    };
    const std::string who = "CTRexGVSSelector: ";
    const std::vector<Eigen::Index> zeros(static_cast<std::size_t>(p_), 0);

    // Wrong length
    expect_refused(control(std::vector<Eigen::Index>(static_cast<std::size_t>(p_ - 1), 0)),
                  {who + "prior_groups must have one id per column of X", "39 ids and p = 40"});
    // Ids outside [0, p - 1]: negative, p, and far beyond p
    {
        auto bad = zeros;
        bad[0] = -1;
        expect_refused(control(bad), {who + "the ids of prior_groups must lie in [0, p - 1]", "id = -1 at column 0"});
    }
    {
        auto bad = zeros;
        bad[3] = p_;
        expect_refused(control(bad), {"id = 40 at column 3, p = 40"});
    }
    {
        auto bad = zeros;
        bad[5] = 1'000'000'000'000;
        expect_refused(control(bad), {"id = 1000000000000 at column 5"});
    }
    // A gap
    {
        auto bad = zeros;
        bad[0] = 5;
        expect_refused(control(bad), {who + "the ids of prior_groups must run from 0 to M - 1 without gaps",
                                     "The id 1 is missing"});
    }
    // The largest valid id: every variable a group of its own
    {
        std::vector<Eigen::Index> singletons(static_cast<std::size_t>(p_));
        for (Eigen::Index j = 0; j < p_; ++j) { singletons[static_cast<std::size_t>(j)] = j; }
        expect_accepted(control(singletons));
    }
}

TEST_F(CTRexGVSTest, SurvivesConstantAtom) {
    // A steering matrix contains an exactly constant column (the broadside
    // atom). The GVS selector must complete on such a design with the default
    // preprocessing. Centering makes the column zero and its coherence
    // 0/0 = NaN, so with explicit centering the constructor refuses it before
    // X is touched.
    ct::MatrixXcd X_const = X_;
    X_const.col(7).setConstant(ct::Scalar(0.125, 0.0));

    auto make_control = [](bool center) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.center = center;
        ctrl.gvs_type = tg::GVSType::EN;
        ctrl.corr_max = 0.5;
        ctrl.lambda2 = 0.1;  // fixed: keep the test off the CV path
        return ctrl;
    };

    {
        ct::MatrixXcd X = X_const;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, make_control(false));

        tc::CTRexResult result;
        ASSERT_NO_THROW(result = selector.select())
            << "GVS must survive a constant atom without centering";
        EXPECT_EQ(result.selected_var.size(), p_);
    }
    {
        ct::MatrixXcd X = X_const;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        EXPECT_THROW(tg::CTRexGVSSelector(Xm, ym, 0.2, make_control(true)),
                     std::invalid_argument)
            << "centering annihilates the constant atom: refused at construction";
        EXPECT_TRUE(X == X_const) << "a refused construction leaves X as it was";
    }
}

// ---------------------------------------------------------------------------
// The grouping reads the working design, the columns that the solvers see.
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, TheGroupsAreThoseOfTheWorkingDesign) {
    // Every column gets the same offset of about two standard deviations. Under centering the working design
    // does not hold it, so the groups are the eight of the data without the offset. Without centering the
    // columns are coherent through the offset (about 0.8) and form one group.
    ct::MatrixXcd X_offset = X_;
    X_offset.array() += ct::Scalar(1.6, 1.2);

    auto groups = [&](const ct::MatrixXcd& X_in, bool center) {
        ct::MatrixXcd X = X_in;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.center = center;
        ctrl.lambda2 = 0.1;  // fixed: keep the test off the CV path
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
        return selector.get_assigned_groups();
    };
    // Two variables share a group exactly when they share one in the design of the fixture
    auto expect_true_groups = [&](const ct::VectorXi& assigned, const std::string& what) {
        ASSERT_EQ(assigned.size(), p_) << what;
        for (Eigen::Index j = 0; j < p_; ++j) {
            for (Eigen::Index k = j + 1; k < p_; ++k) {
                EXPECT_EQ(assigned(j) == assigned(k), j / group_size_ == k / group_size_)
                    << what << ", variables " << j << " and " << k;
            }
        }
    };

    expect_true_groups(groups(X_, false), "no offset, not centered");
    expect_true_groups(groups(X_, true), "no offset, centered");
    expect_true_groups(groups(X_offset, true), "offset, centered");

    const ct::VectorXi coherent = groups(X_offset, false);
    EXPECT_EQ(coherent.minCoeff(), 0);
    EXPECT_EQ(coherent.maxCoeff(), 0) << "An offset that stays in the columns makes them one group.";

    // The coherence does not depend on the scale of a column: one in other units keeps its group, and its
    // small norm is no reason to refuse the design
    ct::MatrixXcd X_units = X_;
    X_units.col(7) *= 1e-8;
    expect_true_groups(groups(X_units, false), "one column in other units");

    // Where the selector leaves the scaling to the caller, that column lies below the floor of the correlation,
    // as the residue of a centered constant column does. It is refused with its number.
    ctrex::utils::logging::ScopedWarningCollector collector;
    const auto unscaled = [&] {
        ct::MatrixXcd X = X_units;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.scaling_mode = tc::dn::ScalingMode::NONE;
        ctrl.lambda2 = 0.1;
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        selector.select();
    };
    try {
        unscaled();
        ADD_FAILURE() << "the column is accepted";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("column 7 (0-based) has a variance that is not finite or at most "
                                             "1e-12 times the largest one"),
                  std::string::npos)
            << e.what();
    }
}

// ---------------------------------------------------------------------------
// Dummy layout: the IEN solvers give dummy column j of every layer the group
// of variable j, so the colored draw of a cluster sits at the positions of
// its members, also when a cluster is not an index-contiguous block.
// ---------------------------------------------------------------------------
TEST_F(CTRexGVSTest, ClusterDummiesSitAtThePositionsOfTheirVariables) {
    // Interleaved prior groups (id i % M). The expected blocks are recomputed from the same stream and the
    // stored Cholesky factors: per layer, cluster by cluster, column c of the colored draw at the c-th
    // member. The columns of one group carry its covariance, those of different groups are independent.

    // Four settings, on both tracks: a dummy keeps the share s = min(1, largest relative column mean of X)
    // of its mean, and the block is scaled by sqrt((n - 1) / (n - 1 + s^2)) to the norms of the columns.
    struct Setting {
        const char* name;
        bool center;
        double kept_by_the_caller;  // part of each column mean that the caller leaves in X
    };
    const std::vector<Setting> settings = {{"as drawn", false, 1.0},
                                           {"center = true", true, 1.0},
                                           {"centered by the caller", false, 0.0},
                                           {"a fifth of each mean left", false, 0.2}};
    for (const Setting& setting : settings) {
        for (const auto type : {tg::GVSType::IEN, tg::GVSType::EN}) {
            ct::MatrixXcd X = interleaved_design();
            double share = 0.0;
            for (Eigen::Index j = 0; j < p_; ++j) {
                X.col(j).array() -= (1.0 - setting.kept_by_the_caller) * X.col(j).mean();
                share = std::max(share, std::abs(X.col(j).sum()) / X.col(j).norm());
            }
            share = setting.center ? 0.0 : std::min(1.0, share);
            if (setting.kept_by_the_caller == 0.2) {
                ASSERT_GT(share, 0.1);
                ASSERT_LT(share, 0.9);
            }
            ct::VectorXcd y = y_;
            Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
            Eigen::Map<ct::VectorXcd> ym(y.data(), n_);

            auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
            ctrl.K = 3;
            ctrl.gvs_type = type;
            ctrl.lambda2 = 0.1;  // fixed: no cross-validation
            ctrl.prior_groups = interleaved_groups();
            ctrl.center = setting.center;
            ctrl.dummy_distribution = dummygen::DummyDistribution::complex_gaussian();  // the dummies of these factors
            const std::string where = std::string(setting.name) + ", type " + std::to_string(static_cast<int>(type));

            constexpr Eigen::Index layers = 2;
            constexpr int L_iter = 1;
            GVSDummyProbe probe(Xm, ym, 0.2, ctrl);
            probe.on_select_begin();
            probe.prepare_dummies_for_L_step(layers * p_, L_iter);

            // Group m holds the variables m, m + M, m + 2M, ... in this order, and its
            // factor is the one of these columns of the working design.
            ASSERT_EQ(probe.gvs_setup_.clusters_list.size(), static_cast<std::size_t>(n_groups_));
            const ct::MatrixXcd X_work = probe.working_X();
            for (Eigen::Index m = 0; m < n_groups_; ++m) {
                const auto& members = probe.gvs_setup_.clusters_list[static_cast<std::size_t>(m)];
                ASSERT_EQ(members.size(), static_cast<std::size_t>(group_size_));
                ct::MatrixXcd X_m(n_, group_size_);
                for (Eigen::Index c = 0; c < group_size_; ++c) {
                    ASSERT_EQ(members[static_cast<std::size_t>(c)], m + c * n_groups_);
                    X_m.col(c) = X_work.col(m + c * n_groups_);
                }
                const ct::MatrixXcd& chol = probe.gvs_setup_.cholesky_lower_list[static_cast<std::size_t>(m)];
                EXPECT_TRUE((chol * chol.adjoint()).isApprox(stats::hermitian_second_moment(X_m), 1e-12))
                    << where << ", group " << m;
            }

            const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
            const auto& blocks = probe.dummy_blocks();
            ASSERT_EQ(blocks.size(), 3u);
            for (int k = 0; k < 3; ++k) {
                std::mt19937 rng = probe.dummy_stream(k, L_iter);
                ct::MatrixXcd expected(n_, layers * p_);
                for (Eigen::Index w = 0; w < layers; ++w) {
                    for (Eigen::Index m = 0; m < n_groups_; ++m) {
                        ct::MatrixXcd W(n_, group_size_);
                        for (Eigen::Index c = 0; c < group_size_; ++c) {
                            for (Eigen::Index i = 0; i < n_; ++i) {
                                const auto [re, im] = rnd::normal_pair(rng);
                                W(i, c) = ct::Scalar(re * inv_sqrt2, im * inv_sqrt2);
                            }
                        }
                        const ct::MatrixXcd colored =
                            W * probe.gvs_setup_.cholesky_lower_list[static_cast<std::size_t>(m)].adjoint();
                        for (Eigen::Index c = 0; c < group_size_; ++c) {
                            expected.col(w * p_ + m + c * n_groups_) = colored.col(c);
                        }
                    }
                }
                for (Eigen::Index j = 0; j < expected.cols(); ++j) {
                    expected.col(j).array() -= (1.0 - share) * expected.col(j).mean();
                }
                expected *= std::sqrt(static_cast<double>(n_ - 1) / (static_cast<double>(n_ - 1) + share * share));

                const ct::MatrixXcd& block = blocks[static_cast<std::size_t>(k)];
                ASSERT_EQ(block.rows(), n_);
                ASSERT_EQ(block.cols(), layers * p_);
                const double scale = expected.cwiseAbs().maxCoeff();
                EXPECT_LE((block - expected).cwiseAbs().maxCoeff(), 1e-12 * scale)
                    << where << ", experiment " << k;
            }
        }
    }
}

/** @brief The columns of a cluster block have the Hermitian moment matrix of their cluster on average,
 *  D_c^H D_c = X_c^H X_c, and not its conjugate. Each column of X is turned by its own phase, so that the two
 *  matrices differ. The test above recomputes the blocks with the formula of the selector, so it cannot tell
 *  whether that formula is the right one. */
TEST_F(CTRexGVSTest, AClusterBlockHasTheMomentMatrixOfItsClusterAndNotTheConjugate) {
    ct::MatrixXcd X = interleaved_design();
    for (Eigen::Index j = 0; j < p_; ++j) {
        X.col(j) *= std::polar(1.0, 0.7 * static_cast<double>(j));
    }
    ct::VectorXcd y = y_;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
    Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
    auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
    ctrl.K = 3;
    ctrl.lambda2 = 0.1;  // fixed: no cross-validation
    ctrl.prior_groups = interleaved_groups();
    ctrl.center = true;  // centered dummies: the expected Gram matrix of a block is that of the cluster
    ctrl.dummy_distribution = dummygen::DummyDistribution::complex_gaussian();

    constexpr Eigen::Index layers = 40;
    GVSDummyProbe probe(Xm, ym, 0.2, ctrl);
    probe.on_select_begin();
    probe.prepare_dummies_for_L_step(layers * p_, /*L_iter=*/1);
    const ct::MatrixXcd X_work = probe.working_X();
    const auto& blocks = probe.dummy_blocks();
    ASSERT_EQ(blocks.size(), 3u);
    for (Eigen::Index m = 0; m < n_groups_; ++m) {
        ct::MatrixXcd X_m(n_, group_size_);
        ct::MatrixXcd mean_gram = ct::MatrixXcd::Zero(group_size_, group_size_);
        for (Eigen::Index c = 0; c < group_size_; ++c) { X_m.col(c) = X_work.col(m + c * n_groups_); }
        for (const ct::MatrixXcd& block : blocks) {
            for (Eigen::Index w = 0; w < layers; ++w) {
                ct::MatrixXcd D_m(n_, group_size_);
                for (Eigen::Index c = 0; c < group_size_; ++c) { D_m.col(c) = block.col(w * p_ + m + c * n_groups_); }
                mean_gram += D_m.adjoint() * D_m;
            }
        }
        mean_gram /= static_cast<double>(blocks.size() * layers);
        const ct::MatrixXcd gram = X_m.adjoint() * X_m;
        ASSERT_GT((gram - gram.conjugate()).norm(), 0.5 * gram.norm()) << "group " << m;
        EXPECT_LT((mean_gram - gram).norm(), 0.1 * gram.norm()) << "group " << m;
        EXPECT_GT((mean_gram - gram.conjugate()).norm(), 0.5 * gram.norm()) << "group " << m;
    }
}

/** @brief A cluster dummy has the squared norm of its column of X on average, whether it is centered, keeps
 *  its mean or a part of it, also in the layers that HCONCAT appends, under ZSCORE and with the clusters of
 *  the selector. Small n, where a divisor of n in place of n - 1 shows: 12 rows make a difference of 9 %. */
TEST(CTRexGVSDummies, AClusterDummyHasTheNormOfItsColumnOnAverage) {
    constexpr Eigen::Index n = 12, p = 24, group_size = 2;
    std::mt19937 gen(71);
    rnd::Normal normal;
    ct::MatrixXcd X0(n, p);
    ct::VectorXcd y0(n);
    std::vector<Eigen::Index> groups(static_cast<std::size_t>(p));
    for (Eigen::Index j = 0; j < p; ++j) {
        groups[static_cast<std::size_t>(j)] = j / group_size;
        for (Eigen::Index i = 0; i < n; ++i) { X0(i, j) = fx::draw_complex(normal, gen); }
        // The second member of a group shares half of its direction with the first
        if (j % group_size == 1) { X0.col(j) = 0.7 * X0.col(j - 1) + 0.7 * X0.col(j); }
    }
    for (Eigen::Index i = 0; i < n; ++i) { y0(i) = fx::draw_complex(normal, gen); }

    // Centered by the selector, as drawn, and with a quarter of each mean left by the caller
    struct Setting {
        bool center;
        double kept_by_the_caller;
        tc::dn::ScalingMode mode = tc::dn::ScalingMode::L2;
        bool prior_groups = true;
    };
    const std::vector<Setting> settings = {{true, 1.0},
                                           {false, 1.0},
                                           {false, 0.25},
                                           {false, 0.25, tc::dn::ScalingMode::ZSCORE},
                                           {false, 0.25, tc::dn::ScalingMode::L2, /*prior_groups=*/false}};
    // Both types: the proper draw meets a singular cluster in the last setting and needs its ridge there
    for (const auto type :
         {dummygen::DummyDistribution::Type::MATCHED, dummygen::DummyDistribution::Type::COMPLEX_GAUSSIAN}) {
        for (const auto& [center, kept, mode, prior_groups] : settings) {
            ct::MatrixXcd X = X0;
            double share = 0.0;
            for (Eigen::Index j = 0; j < p; ++j) {
                X.col(j).array() -= (1.0 - kept) * X.col(j).mean();
                share = std::max(share, std::abs(X.col(j).sum()) / X.col(j).norm());
            }
            share = center ? 0.0 : std::min(1.0, share);
            ct::VectorXcd y = y0;
            Eigen::Map<ct::MatrixXcd> Xm(X.data(), n, p);
            Eigen::Map<ct::VectorXcd> ym(y.data(), n);
            auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(5);
            ctrl.K = 20;
            ctrl.lambda2 = 0.1;
            if (prior_groups) { ctrl.prior_groups = groups; }
            ctrl.center = center;
            ctrl.scaling_mode = mode;
            ctrl.lloop_strategy = tc::LLoopStrategy::HCONCAT;
            ctrl.dummy_distribution = dummygen::DummyDistribution(type);
            GVSDummyProbe probe(Xm, ym, 0.2, ctrl);
            probe.on_select_begin();
            const std::string where = "share " + std::to_string(share) + ", mode " +
                std::to_string(static_cast<int>(mode)) + (prior_groups ? "" : ", clusters of the selector");
            constexpr Eigen::Index layers = 4;
            for (Eigen::Index layer = 1; layer <= layers; ++layer) {
                probe.prepare_dummies_for_L_step(layer * p, static_cast<std::size_t>(layer));
            }
            const ct::MatrixXcd X_work = probe.working_X();
            // Per layer, relative to the squared norm of the column: the mean of the squared norm of a dummy, and
            // that of its squared column sum, which is s^2 n / (n - 1 + s^2) for the share s
            const double expected_mean = share * share * n / (n - 1 + share * share);
            for (Eigen::Index layer = 0; layer < layers; ++layer) {
                double ratio = 0.0, squared_mean = 0.0;
                for (const auto& block : probe.dummy_blocks()) {
                    ASSERT_EQ(block.cols(), layers * p);
                    for (Eigen::Index j = 0; j < p; ++j) {
                        const double column_norm = X_work.col(j).squaredNorm();
                        ratio += block.col(layer * p + j).squaredNorm() / column_norm;
                        squared_mean += std::norm(block.col(layer * p + j).sum()) / column_norm;
                    }
                }
                const auto dummies = static_cast<double>(probe.dummy_blocks().size() * static_cast<std::size_t>(p));
                ratio /= dummies;
                squared_mean /= dummies;
                EXPECT_NEAR(ratio, 1.0, 0.05) << where << ", layer " << layer;
                EXPECT_NEAR(squared_mean, expected_mean, 0.25 * expected_mean + 1e-20) << where << ", layer " << layer;
            }
        }
    }
}

TEST_F(CTRexGVSTest, InterleavedGroupsSelectAsThePermutedContiguousDesign) {
    // The interleaved design is X_ with its columns permuted. With the dummies
    // at the positions of their variables both runs solve the same systems up
    // to the column order, so the selection and the relative occurrences are
    // the ones of the contiguous run, mapped through the permutation. Prior
    // groups and the clustering, both IEN solvers.
    const ct::MatrixXcd X_int = interleaved_design();

    auto run = [&](const ct::MatrixXcd& X_in, std::vector<Eigen::Index> prior_groups,
                   disp::CTSolverType solver_type, ct::VectorXi& labels) {
        auto ctrl = fx::quiet_control<tg::CTRexGVSControl>(11);
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 3;
        ctrl.gvs_type = tg::GVSType::IEN;
        ctrl.solver_type = solver_type;
        ctrl.corr_max = 0.5;
        ctrl.lambda2 = 0.1;  // fixed: no cross-validation
        ctrl.prior_groups = std::move(prior_groups);

        ct::MatrixXcd X = X_in;
        ct::VectorXcd y = y_;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), n_, p_);
        Eigen::Map<ct::VectorXcd> ym(y.data(), n_);
        tg::CTRexGVSSelector selector(Xm, ym, 0.2, ctrl);
        auto result = selector.select();
        labels = selector.get_assigned_groups();
        return result;
    };

    for (const bool prior : {true, false}) {
        for (const auto solver_type : {disp::CTSolverType::CTIENET_AUG, disp::CTSolverType::CTIENET}) {
            std::vector<Eigen::Index> groups_contiguous, groups_interleaved;
            if (prior) {
                groups_interleaved = interleaved_groups();
                for (Eigen::Index j = 0; j < p_; ++j) { groups_contiguous.push_back(j / group_size_); }
            }
            ct::VectorXi labels_c, labels_i;
            const auto res_c = run(X_, groups_contiguous, solver_type, labels_c);
            const auto res_i = run(X_int, groups_interleaved, solver_type, labels_i);
            const std::string where = std::string(prior ? "prior groups" : "clustering") + ", solver " +
                                      disp::solver_type_name(solver_type);

            // The clusters of the interleaved run are the interleaved groups
            for (Eigen::Index i = 0; i < p_; ++i) {
                ASSERT_EQ(labels_i(i), static_cast<int>(i % n_groups_)) << where;
                ASSERT_EQ(labels_c(i), static_cast<int>(i / group_size_)) << where;
            }

            EXPECT_GT(res_c.T_stop, 1u) << where;
            EXPECT_GT(res_c.selected_var.sum(), 0) << where;
            ASSERT_EQ(res_i.T_stop, res_c.T_stop) << where;
            ASSERT_EQ(res_i.num_dummies, res_c.num_dummies) << where;
            ASSERT_EQ(res_i.Phi_mat.rows(), res_c.Phi_mat.rows()) << where;
            EXPECT_EQ(res_i.v_thresh, res_c.v_thresh) << where;
            for (Eigen::Index i = 0; i < p_; ++i) {
                const Eigen::Index j = interleaved_source(i);
                EXPECT_EQ(res_i.selected_var(i), res_c.selected_var(j)) << where << ", variable " << i;
                EXPECT_TRUE(res_i.Phi_mat.col(i) == res_c.Phi_mat.col(j)) << where << ", variable " << i;
            }
            EXPECT_TRUE(res_i.FDP_hat_mat.isApprox(res_c.FDP_hat_mat, 1e-12)) << where;
        }
    }
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_gvs */
