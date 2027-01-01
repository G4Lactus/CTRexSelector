// Data that were centered in front have one rank less than a selector without center = true counts. Its paths fit
// the response before the count says so, and nothing is left to fit there. A step behind the fit would run on
// rounding, which every scaling mode rounds in its own way. So a selector selects alike under L2 and under ZSCORE on
// such data: the T of the stop, the dummies, the votes and the selection. T_stop stays the only stop.

#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/quiet_control.hpp"

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_fitted_response {

namespace {

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace lg = ctrex::utils::logging;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
using tc::dn::ScalingMode;

/** @brief The sizes of a design: n rows and p variables in groups of group_size. */
struct Domain {
    const char* name;
    Eigen::Index n, p;
};
constexpr Eigen::Index group_size = 5;

/** @brief A design and a response. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
};

/** @brief Seeded complex Gaussian columns. */
ct::MatrixXcd drawn(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    return M;
}

/** @brief Groups of phase-rotated copies of one column, each copy with a tenth of noise of its own. The first variable
 *  of three groups is active, with noise of a sixteenth of the power of the signal. X and y are centered here, in
 *  front of the selector, which is told nothing about it. */
Data centered_data(const Domain& domain, std::uint64_t seed) {
    const Eigen::Index n = domain.n, p = domain.p;
    const ct::MatrixXcd shared = drawn(n, p / group_size, seed);
    const ct::MatrixXcd phases = drawn(p, 1, seed + 100000);
    Data d{0.1 * drawn(n, p, seed + 200000), ct::VectorXcd::Zero(n)};
    for (Eigen::Index j = 0; j < p; ++j) {
        d.X.col(j) += std::polar(1.0, std::arg(phases(j, 0))) * shared.col(j / group_size);
    }
    for (const Eigen::Index active : {0, 10, 20}) { d.y += ct::Scalar(1.0, 1.0) * d.X.col(active); }
    const ct::VectorXcd noise = drawn(n, 1, seed + 300000).col(0);
    const double factor = 0.25 * d.y.norm() / noise.norm();
    d.y += factor * noise;
    d.X.rowwise() -= d.X.colwise().mean().eval();
    d.y.array() -= d.y.mean();
    return d;
}

/** @brief The result of a selector on its own copy of the data, with 20 experiments and two dummies per variable.
 *  center stays false. */
template <class Selector, class Control>
tc::CTRexResult result_of(const Data& d, Control control, ScalingMode mode) {
    const lg::ScopedWarningsOff quiet(true);
    Data copy = d;
    Eigen::Map<Eigen::MatrixXcd> X(copy.X.data(), copy.X.rows(), copy.X.cols());
    const Eigen::Map<Eigen::VectorXcd> y(copy.y.data(), copy.y.size());
    control.K = 20;
    control.max_dummy_multiplier = 2;
    control.scaling_mode = mode;
    Selector selector(X, y, /*tFDR=*/0.2, control);
    selector.select();
    return selector.get_result();
}

/** @brief A run of the plain selector with CT-LARS. */
tc::CTRexResult select_plain(const Data& d, ScalingMode mode) {
    return result_of<tc::CTRexSelector>(d, fx::quiet_control<tc::CTRexControl>(/*seed=*/11), mode);
}

/** @brief A run of T-Rex+GVS on the IEN track with lambda2 = 3. */
tc::CTRexResult select_grouped(const Data& d, ScalingMode mode) {
    auto control = fx::quiet_control<tg::CTRexGVSControl>(/*seed=*/11);
    control.gvs_type = tg::GVSType::IEN;
    control.lambda2 = 3.0;
    return result_of<tg::CTRexGVSSelector>(d, control, mode);
}

/** @brief Returns whether two runs stopped at the same T with the same dummies, votes and selection. */
bool the_same_run(const tc::CTRexResult& a, const tc::CTRexResult& b) {
    return a.T_stop == b.T_stop && a.num_dummies == b.num_dummies && a.Phi_mat.rows() == b.Phi_mat.rows() &&
           a.Phi_mat.cols() == b.Phi_mat.cols() && a.Phi_mat == b.Phi_mat && a.selected_indices == b.selected_indices;
}

/** @brief A selector, a domain and the seeds of its data sets. */
struct Scenario {
    tc::CTRexResult (*select)(const Data&, ScalingMode);
    Domain domain;
    std::vector<std::uint64_t> seeds;
};

/** @brief Expects one run under L2 and under ZSCORE on every data set of a scenario. */
void expect_alike_under_l2_and_zscore(const Scenario& scenario) {
    for (const std::uint64_t seed : scenario.seeds) {
        SCOPED_TRACE(std::string(scenario.domain.name) + ", seed " + std::to_string(seed));
        const Data d = centered_data(scenario.domain, seed);
        const tc::CTRexResult l2 = scenario.select(d, ScalingMode::L2);
        const tc::CTRexResult zscore = scenario.select(d, ScalingMode::ZSCORE);
        EXPECT_EQ(l2.T_stop, zscore.T_stop);
        EXPECT_EQ(l2.num_dummies, zscore.num_dummies);
        EXPECT_TRUE(the_same_run(l2, zscore)) << "the votes or the selection differ";
        EXPECT_FALSE(l2.selected_indices.empty()) << "an empty selection compares nothing";
    }
}

constexpr Domain wide{"p > n", 30, 60};
constexpr Domain tall{"n >= p", 45, 40};

}  // namespace

/** @brief The plain selector with CT-LARS selects alike under L2 and under ZSCORE on data that were centered in front,
 *  in both domains. In these data sets the votes of the two runs differ when a path walks on behind the fit. With
 *  n >= p a path reaches the fit only at a large T, so few data sets show it there: 1 of 2,300 that were tried. */
TEST(SelectorOnDataCenteredInFront, ThePlainSelectorSelectsAlikeUnderL2AndZScore) {
    expect_alike_under_l2_and_zscore({select_plain, wide, {6, 95, 96}});
    expect_alike_under_l2_and_zscore({select_plain, tall, {11070}});
}

/** @brief T-Rex+GVS on the IEN track selects alike under L2 and under ZSCORE on data that were centered in front, in
 *  both domains. In these data sets the votes of the two runs differ when a path walks on behind the fit, with
 *  n >= p in 3 of 2,300 that were tried. */
TEST(SelectorOnDataCenteredInFront, TRexGVSOnTheIENTrackSelectsAlikeUnderL2AndZScore) {
    expect_alike_under_l2_and_zscore({select_grouped, wide, {4, 5, 9}});
    expect_alike_under_l2_and_zscore({select_grouped, tall, {69, 10588, 11563}});
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::ctrex_fitted_response
