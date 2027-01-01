// A selection is bitwise independent of the thread options. Every selector runs a seeded problem under six
// settings: experiments in sequence with an inner budget of 1, 2 and 4, experiments in parallel on 2 and on 4
// threads, and both options at 4. Each result holds the bits of the run in sequence on one thread.
// The cluster dummies of T-Rex+GVS and the distances that the selectors cluster on hold the same bits for
// every thread count of Eigen as well. After the reference's test_trex_thread_determinism.cpp.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <iterator>
#include <numeric>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/eigen_threads.hpp"
#include "../../support/quiet_control.hpp"

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_core {

namespace {

/** @brief One thread setting of the control. */
struct ThreadSetting {
    bool parallel;
    int outer;
    int inner;
    const char* label;
};

/** @brief The settings of a test. The first is the one that the others are compared with. */
constexpr ThreadSetting settings[] = {
    {false, 1, 1, "in sequence, one thread"},
    {false, 1, 2, "in sequence, inner budget 2"},
    {false, 1, 4, "in sequence, inner budget 4"},
    {true, 2, 1, "parallel experiments on 2 threads"},
    {true, 4, 1, "parallel experiments on 4 threads"},
    {true, 4, 4, "parallel experiments on 4 threads with an inner budget of 4"},
};

/** @brief Returns a quiet control of type Control with the thread setting, four experiments and at most twice
 *  as many dummies as variables. */
template <class Control>
Control control_for(const ThreadSetting& setting) {
    auto control = fx::quiet_control<Control>(42);
    control.parallel_rnd_experiments = setting.parallel;
    control.max_outer_threads = setting.outer;
    control.max_inner_threads = setting.inner;
    control.K = 4;
    control.max_dummy_multiplier = 2;
    return control;
}

/** @brief The seeded problem of the tests: 120 rows, 40 white complex variables, four of them active. */
struct Problem {
    ct::MatrixXcd X{120, 40};
    ct::VectorXcd y{120};
    Problem() {
        dummygen::generate_dummies(X, 120, 40, 42);
        ct::MatrixXcd noise(120, 1);
        dummygen::generate_dummies(noise, 120, 1, 43);
        y = 5.0 * X.col(1) - 3.0 * X.col(2) + 2.0 * X.col(3) + 4.0 * X.col(7) + noise.col(0);
    }
};

/** @brief Runs a selector of type Selector on a copy of the problem and returns its result. */
template <class Selector, class Control>
tc::CTRexResult select_on(const Problem& problem, const Control& control) {
    ct::MatrixXcd X = problem.X;
    ct::VectorXcd y = problem.y;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
    const Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
    Selector selector(Xm, ym, 0.2, control);
    return selector.select();
}

/** @brief True when two matrices or vectors hold the same bits. */
template <typename Derived>
bool same_bits(const Eigen::PlainObjectBase<Derived>& A, const Eigen::PlainObjectBase<Derived>& B) {
    using Entry = typename Derived::Scalar;
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(Entry)) == 0;
}

/** @brief Expects that a run holds the bits of the run in sequence, field by field. */
void expect_same_selection(const tc::CTRexResult& sequential, const tc::CTRexResult& run) {
    EXPECT_TRUE(same_bits(sequential.selected_var, run.selected_var)) << "selected_var";
    EXPECT_EQ(sequential.selected_indices, run.selected_indices);
    EXPECT_EQ(sequential.T_stop, run.T_stop);
    EXPECT_EQ(sequential.T_star, run.T_star);
    EXPECT_EQ(std::memcmp(&sequential.v_thresh, &run.v_thresh, sizeof(double)), 0) << "v_thresh";
    EXPECT_EQ(sequential.dummy_multiplier_L, run.dummy_multiplier_L);
    EXPECT_EQ(sequential.num_dummies, run.num_dummies);
    EXPECT_TRUE(same_bits(sequential.Phi_mat, run.Phi_mat)) << "Phi_mat";
    EXPECT_TRUE(same_bits(sequential.FDP_hat_mat, run.FDP_hat_mat)) << "FDP_hat_mat";
    EXPECT_TRUE(same_bits(sequential.R_mat, run.R_mat)) << "R_mat";
    EXPECT_TRUE(same_bits(sequential.Phi_prime, run.Phi_prime)) << "Phi_prime";
    EXPECT_EQ(std::memcmp(&sequential.mean_FDP_hat, &run.mean_FDP_hat, sizeof(double)), 0) << "mean_FDP_hat";
    EXPECT_EQ(std::memcmp(&sequential.sd_FDP_hat, &run.sd_FDP_hat, sizeof(double)), 0) << "sd_FDP_hat";
}

/** @brief A design of 200 rows and 200 columns that share one factor, so they form one cluster. At this size
 *  the moment of the cluster, its colored draw and the distance matrix each gave other last bits under two
 *  Eigen threads before their products were held at one. */
struct OneCluster {
    ct::MatrixXcd X{200, 200};
    ct::VectorXcd y{200};
    OneCluster() {
        ct::MatrixXcd factor(200, 1);
        dummygen::generate_dummies(X, 200, 200, 7);
        dummygen::generate_dummies(factor, 200, 1, 8);
        X = 0.6 * X + factor * Eigen::RowVectorXcd::Ones(200);
        y = X.col(3) + factor.col(0);
    }
};

/** @brief Probe that runs the setup and one design of T-Rex+GVS and reads its factors and dummy blocks. */
class ClusterDummyProbe : public tg::CTRexGVSSelector {
public:
    using tg::CTRexGVSSelector::CTRexGVSSelector;
    using tg::CTRexGVSSelector::prepare_dummies_for_L_step;
    using tg::CTRexGVSSelector::cholesky_lower_list_;
    using tg::CTRexGVSSelector::clusters_list_;
    using tg::CTRexGVSSelector::on_select_begin;
    const std::vector<ct::MatrixXcd>& dummy_blocks() const { return experiment_runner_->get_dummy_blocks(); }
};

/** @brief Probe that reads the distance matrix a selector clusters on. */
class DistanceProbe : public tc::CTRexSelector {
public:
    using tc::CTRexSelector::CTRexSelector;
    using tc::CTRexSelector::corr_distance_matrix;
};

/** @brief Runs every setting and compares it with the first. */
template <class Run>
void check_every_setting(Run run) {
    const tc::CTRexResult sequential = run(settings[0]);
    EXPECT_GE(sequential.T_stop, 1u);
    for (std::size_t i = 1; i < std::size(settings); ++i) {
        SCOPED_TRACE(settings[i].label);
        expect_same_selection(sequential, run(settings[i]));
    }
}

} // namespace

/** @brief The plain selector under each of its L-loop strategies. */
TEST(CTRexThreadDeterminismTest, CoreSelector) {
    const Problem problem;
    for (const auto strategy : {tc::LLoopStrategy::STANDARD, tc::LLoopStrategy::HCONCAT, tc::LLoopStrategy::SKIPL}) {
        SCOPED_TRACE(static_cast<int>(strategy));
        check_every_setting([&](const ThreadSetting& setting) {
            auto control = control_for<tc::CTRexControl>(setting);
            control.lloop_strategy = strategy;
            return select_on<tc::CTRexSelector>(problem, control);
        });
    }
}

/** @brief T-Rex+DA with the AR(1) model. */
TEST(CTRexThreadDeterminismTest, DependencyAwareSelector) {
    const Problem problem;
    check_every_setting([&](const ThreadSetting& setting) {
        auto control = control_for<da::CTRexDAControl>(setting);
        control.da_method = da::DAMethod::AR1;
        return select_on<da::CTRexDASelector>(problem, control);
    });
}

/** @brief T-Rex+GVS with the elastic net and a given penalty. */
TEST(CTRexThreadDeterminismTest, GroupedVariableSelector) {
    const Problem problem;
    check_every_setting([&](const ThreadSetting& setting) {
        auto control = control_for<tg::CTRexGVSControl>(setting);
        control.gvs_type = tg::GVSType::EN;
        control.lambda2 = 1.0;
        return select_on<tg::CTRexGVSSelector>(problem, control);
    });
}

/** @brief The Cholesky factor of a cluster of 200 columns and the COMPLEX_GAUSSIAN dummies drawn from it are the
 *  same bits under one and under two Eigen threads. Live in a build without BLAS. */
TEST(CTRexThreadDeterminismTest, ClusterDummiesForEveryEigenThreadCount) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const OneCluster design;
    struct Drawn {
        ct::MatrixXcd factor, dummies;
    };
    const auto draw_under = [&](int eigen_threads) {
        const fx::EigenThreadsScope threads(eigen_threads);
        ct::MatrixXcd X = design.X;
        ct::VectorXcd y = design.y;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        const Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        auto control = fx::quiet_control<tg::CTRexGVSControl>(42);
        control.K = 2;
        control.gvs_type = tg::GVSType::EN;
        control.lambda2 = 1.0;
        control.dummy_distribution = dummygen::DummyDistribution::complex_gaussian();
        ClusterDummyProbe selector(Xm, ym, 0.2, control);
        selector.on_select_begin();
        selector.prepare_dummies_for_L_step(X.cols(), /*L_iter=*/1);
        EXPECT_EQ(selector.clusters_list_.size(), 1u);
        return Drawn{selector.cholesky_lower_list_.front(), selector.dummy_blocks().front()};
    };

    const Drawn one = draw_under(1);
    const Drawn two = draw_under(2);
    ASSERT_EQ(one.factor.rows(), 200);
    EXPECT_TRUE(same_bits(one.factor, two.factor)) << "the Cholesky factor of the cluster";
    EXPECT_TRUE(same_bits(one.dummies, two.dummies)) << "the dummy block of the first experiment";
}

/** @brief The distance matrix that T-Rex+GVS and T-Rex+DA cluster on, whole and for a subset of the columns,
 *  is the same bits under one and under two Eigen threads. Live in a build without BLAS. */
TEST(CTRexThreadDeterminismTest, TheDistanceMatrixForEveryEigenThreadCount) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const OneCluster design;
    std::vector<Eigen::Index> every_column(200);
    std::iota(every_column.begin(), every_column.end(), Eigen::Index{0});
    struct Distances {
        ct::MatrixXd whole, subset;
    };
    const auto distances_under = [&](int eigen_threads) {
        const fx::EigenThreadsScope threads(eigen_threads);
        ct::MatrixXcd X = design.X;
        ct::VectorXcd y = design.y;
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        const Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        const DistanceProbe selector(Xm, ym, 0.2, fx::quiet_control<tc::CTRexControl>(42));
        return Distances{selector.corr_distance_matrix(),
                         selector.corr_distance_matrix(every_column)};
    };

    const Distances one = distances_under(1);
    const Distances two = distances_under(2);
    ASSERT_EQ(one.whole.rows(), 200);
    EXPECT_TRUE(same_bits(one.whole, two.whole)) << "the whole matrix";
    EXPECT_TRUE(same_bits(one.subset, two.subset)) << "the matrix of a subset of the columns";
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_core */
