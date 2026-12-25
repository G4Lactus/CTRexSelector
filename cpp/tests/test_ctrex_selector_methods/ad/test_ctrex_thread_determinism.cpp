// A selection is bitwise independent of the thread options. Every selector runs a seeded problem under six
// settings: experiments in sequence with an inner budget of 1, 2 and 4, experiments in parallel on 2 and on 4
// threads, and both options at 4. Each result holds the bits of the run in sequence on one thread.
// After the reference's test_trex_thread_determinism.cpp.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <iterator>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/quiet_control.hpp"

namespace ct = ctrex::cutils::types;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace td = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;

namespace ctrex::test::ctrex_selector_methods {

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
    auto control = fx::quiet_control<Control>(0.2, 42);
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
        dg::generate_dummies(X, 120, 40, 42);
        ct::MatrixXcd noise(120, 1);
        dg::generate_dummies(noise, 120, 1, 43);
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
    Selector selector(Xm, ym, control);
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
}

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
TEST(CTRexThreadDeterminism, CoreSelector) {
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
TEST(CTRexThreadDeterminism, DependencyAwareSelector) {
    const Problem problem;
    check_every_setting([&](const ThreadSetting& setting) {
        auto control = control_for<td::CTRexDAControl>(setting);
        control.da_method = td::DAMethod::AR1;
        return select_on<td::CTRexDASelector>(problem, control);
    });
}

/** @brief T-Rex+GVS with the elastic net and a given penalty. */
TEST(CTRexThreadDeterminism, GroupedVariableSelector) {
    const Problem problem;
    check_every_setting([&](const ThreadSetting& setting) {
        auto control = control_for<tg::CTRexGVSControl>(setting);
        control.gvs_type = tg::GVSType::EN;
        control.lambda2 = 1.0;
        return select_on<tg::CTRexGVSSelector>(problem, control);
    });
}

} /* End of namespace ctrex::test::ctrex_selector_methods */
