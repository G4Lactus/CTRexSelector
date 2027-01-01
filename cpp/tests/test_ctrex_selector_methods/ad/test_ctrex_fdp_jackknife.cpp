// ===================================================================================
// test_ctrex_fdp_jackknife.cpp
// ===================================================================================
/** @file test_ctrex_fdp_jackknife.cpp
 *  @brief The jackknife of the FDP estimate over the K random experiments: the helper on numbers computed by hand,
 *  and mean_FDP_hat and sd_FDP_hat of the selectors against a second computation in plain loops, which shares no
 *  function with the library. */
// ===================================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp_jackknife.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/quiet_control.hpp"
#include "../../support/scripted_path.hpp"

namespace ct = ctrex::utils::types;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fj = ctrex::ctrex_selector_methods::ad::utils::fdp_jackknife;
namespace fx = ctrex::test::support;
namespace rnd = ctrex::utils::random;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;

namespace ctrex::test::ctrex_selector_methods::ad::fdp_jackknife {

namespace {

/** @brief Largest difference from the plain computation that the tests allow. */
constexpr double tolerance = 1e-12;

/** @brief Seeded data sets per case. */
constexpr int data_sets = 5;

/** @brief One number per stopping time t and variable j, as table[t][j]. */
using Table = std::vector<std::vector<double>>;

/** @brief The variables that T-Rex+DA compares each variable with, empty for a selector without a deflation. */
using Mates = std::vector<std::vector<Eigen::Index>>;

/** @brief The estimate from all experiments, its jackknife mean and its standard error. */
struct Numbers {
    double estimate = 0.0;
    double mean = 0.0;
    double standard_error = 0.0;
};

/** @brief Returns the shares of the votes at the first T stopping times without the experiment left_out, or of
 *  all votes when left_out is the number of experiments. With mates the votes of a variable are divided by twice
 *  the number of experiments, less the smallest distance of its votes from those of a mate at T. */
Table plain_shares(const fj::ExperimentRecords& records, std::size_t p, std::size_t T, std::size_t left_out,
                   const Mates& mates) {
    Table shares(T, std::vector<double>(p, 0.0));
    double experiments = 0.0;
    for (std::size_t k = 0; k < records.size(); ++k) {
        if (k == left_out) { continue; }
        experiments += 1.0;
        for (std::size_t t = 0; t < T; ++t) {
            for (const std::size_t j : records[k][t]) { shares[t][j] += 1.0; }
        }
    }
    const std::vector<double> last = shares.back();
    for (std::size_t j = 0; j < p; ++j) {
        double divisor = experiments;
        if (!mates.empty()) {
            double nearest = mates[j].empty() ? 0.0 : experiments;
            for (const Eigen::Index k : mates[j]) {
                nearest = std::min(nearest, std::abs(last[j] - last[static_cast<std::size_t>(k)]));
            }
            divisor = 2.0 * experiments - nearest;
        }
        for (auto& row : shares) { row[j] /= divisor; }
    }
    return shares;
}

/** @brief Returns the FDP estimate of the selected variables in plain loops. A step of the history counts with
 *  1 - (expected number of selected nulls) / (what the variables above 0.5 gain in it). Where that is negative,
 *  a variable that loses votes gets nothing for them. */
double plain_estimate(const Table& shares, const std::vector<bool>& selected, const std::vector<bool>& high,
                      std::size_t num_dummies) {
    const std::size_t p = selected.size();
    std::vector<double> deflated(p, 0.0);
    for (std::size_t t = 0; t < shares.size(); ++t) {
        const auto step = [&](std::size_t j) { return shares[t][j] - (t > 0 ? shares[t - 1][j] : 0.0); };
        double average_selected = 0.0;
        double gain = 0.0;
        for (std::size_t j = 0; j < p; ++j) {
            average_selected += shares[t][j];
            if (high[j]) { gain += step(j); }
        }
        if (gain < 1e-9) { continue; }
        const double nulls = (static_cast<double>(p) - average_selected) / static_cast<double>(num_dummies - t);
        const double scale = 1.0 - nulls / gain;
        for (std::size_t j = 0; j < p; ++j) { deflated[j] += scale * (scale < 0.0 ? std::max(0.0, step(j)) : step(j)); }
    }
    double false_mass = 0.0;
    double count = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        if (!selected[j]) { continue; }
        false_mass += 1.0 - std::min(1.0, deflated[j]);
        count += 1.0;
    }
    return std::clamp(false_mass / count, 0.0, 1.0);
}

/** @brief Returns the three numbers from the votes of the experiments: every history without one experiment is
 *  counted from scratch, and the pseudo-values are formed as they are defined. */
Numbers plain_jackknife(const fj::ExperimentRecords& records, const tc::CTRexResult& result, const Mates& mates) {
    const std::size_t K = records.size();
    const auto p = static_cast<std::size_t>(result.selected_var.size());
    const Table of_all = plain_shares(records, p, result.T_star, K, mates);
    std::vector<bool> selected(p), high(p);
    for (std::size_t j = 0; j < p; ++j) {
        selected[j] = of_all.back()[j] > result.v_thresh;
        high[j] = of_all.back()[j] > 0.5;
    }

    Numbers out;
    out.estimate = plain_estimate(of_all, selected, high, result.num_dummies);
    const auto count = static_cast<double>(K);
    std::vector<double> pseudo_values;
    for (std::size_t k = 0; k < K; ++k) {
        const Table without_k = plain_shares(records, p, result.T_star, k, mates);
        const double left_out = plain_estimate(without_k, selected, high, result.num_dummies);
        pseudo_values.push_back(count * out.estimate - (count - 1.0) * left_out);
        out.mean += pseudo_values.back() / count;
    }
    for (const double f : pseudo_values) {
        out.standard_error += (f - out.mean) * (f - out.mean) / (count * (count - 1.0));
    }
    out.standard_error = std::sqrt(out.standard_error);
    out.mean = std::clamp(out.mean, 0.0, 1.0);
    return out;
}

/** @brief Returns the FDP estimate that the run stored at its selected cell, from the matrix it selected on. */
double stored_estimate(const tc::CTRexResult& result, const ct::MatrixXd& FDP_hat_mat) {
    for (Eigen::Index v = 0; v < result.voting_grid.size(); ++v) {
        if (result.voting_grid(v) == result.v_thresh) {
            return FDP_hat_mat(static_cast<Eigen::Index>(result.T_star) - 1, v);
        }
    }
    ADD_FAILURE() << "v_thresh is no point of the voting grid";
    return -1.0;
}

/** @brief Proper complex columns in groups of three with a common factor, one active group of three columns (one
 *  of its columns under one_per_group) and three active single columns, and noise. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Data(Eigen::Index n, Eigen::Index p, unsigned seed, bool one_per_group = false) : X(n, p), y(n) {
        ct::MatrixXcd factors(n, p / 3 + 1), noise(n, 1);
        dummygen::generate_dummies(X, n, p, seed);
        dummygen::generate_dummies(factors, n, factors.cols(), seed + 1000);
        dummygen::generate_dummies(noise, n, 1, seed + 2000);
        for (Eigen::Index j = 0; j < p; ++j) { X.col(j) = 0.7 * X.col(j) + factors.col(j / 3); }
        y = X.col(0) + X.col(1) + X.col(2) + 2.0 * X.col(6) + 2.0 * X.col(12) - 2.0 * X.col(18) + 3.0 * noise.col(0);
        if (one_per_group) { y += X.col(0) - X.col(1) - X.col(2); }
    }
};

/** @brief A selector that shows the votes of the experiments of its last run. */
template <class Selector>
struct RecordProbe : Selector {
    using Selector::Selector;
    const fj::ExperimentRecords& records() const { return this->experiment_runner_->get_experiment_records(); }
};

/** @brief T-Rex+DA with the votes of its last run and the neighbors that its deflation used. */
struct DeflationProbe : RecordProbe<da::CTRexDASelector> {
    using RecordProbe::RecordProbe;

    /** @brief Returns the index of the selected correlation level, 0 for AR1. */
    std::size_t level() const {
        const ct::VectorXd& grid = da_setup_.rho_grid;
        const auto it = std::find(grid.begin(), grid.end(), get_rho_thresh());
        return da_setup_.use_bt_style ? static_cast<std::size_t>(it - grid.begin()) : 0;
    }

    /** @brief Returns the matrix of FDP estimates that the selection was made on. */
    const ct::MatrixXd& selected_FDP_hat_mat() const {
        return da_setup_.use_bt_style ? get_FDP_hat_array_bt()[level()] : get_FDP_hat_mat();
    }

    /** @brief Returns the neighbors at the selected level, or in the window of AR1. */
    Mates mates() const {
        Mates out(static_cast<std::size_t>(p_));
        for (Eigen::Index j = 0; j < p_; ++j) {
            auto& of_j = out[static_cast<std::size_t>(j)];
            if (da_setup_.use_bt_style) {
                of_j = da_setup_.gr_j_list[static_cast<std::size_t>(j)][level()];
                continue;
            }
            for (Eigen::Index k = 0; k < p_; ++k) {
                if (k != j && std::abs(k - j) <= static_cast<Eigen::Index>(da_setup_.kap)) { of_j.push_back(k); }
            }
        }
        return out;
    }
};

/** @brief Largest differences of a series of runs from the plain computation, and what the runs covered. */
struct Comparison {
    double difference = 0.0;
    int selections = 0;
    int positive_errors = 0;

    /** @brief Adds a run with a selection that was made on FDP_hat_mat. The run without one is left out. */
    void add(const tc::CTRexResult& result, const fj::ExperimentRecords& records, const ct::MatrixXd& FDP_hat_mat,
             const Mates& mates = {}) {
        if (result.selected_indices.empty()) { return; }
        const Numbers plain = plain_jackknife(records, result, mates);
        difference = std::max({difference, std::abs(stored_estimate(result, FDP_hat_mat) - plain.estimate),
                               std::abs(result.mean_FDP_hat - plain.mean),
                               std::abs(result.sd_FDP_hat - plain.standard_error)});
        ++selections;
        if (result.sd_FDP_hat > 0.0) { ++positive_errors; }
    }
};

/** @brief Runs a selector on a copy of the data and adds the run to the comparison. */
template <class Selector, class Control>
void compare_run(const Data& data, double tFDR, const Control& control, Comparison& comparison) {
    ct::MatrixXcd X = data.X;
    ct::VectorXcd y = data.y;
    Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
    const Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());
    RecordProbe<Selector> selector(Xm, ym, tFDR, control);
    const tc::CTRexResult result = selector.select();
    comparison.add(result, selector.records(), result.FDP_hat_mat);
}

}  // namespace

/** @brief The product of two shares by hand. Variable 0 has 3 of 4 votes and variable 1 has 2 of 4, so the
 *  pseudo-values are 5/6, 5/6, 1/6 and -1/2. The estimate gets whole votes and their number of experiments. */
TEST(CTRexFdpJackknife, TheHelperGivesTheNumbersComputedByHand) {
    const fj::ExperimentRecords records = {{{0, 1}, {0, 1}}, {{0, 1}, {1}}, {{0}, {}}, {{}, {0}}};
    std::vector<double> seen;
    const auto product = [&seen](const ct::MatrixXd& votes, double experiments) {
        seen.insert(seen.end(), {votes(0, 0), votes(1, 0), experiments});
        return (votes(0, 0) / experiments) * (votes(1, 0) / experiments);
    };
    const fj::JackknifeResult jackknife = fj::jackknife_over_experiments(records, /*p=*/2, /*T=*/1, product);
    EXPECT_EQ(seen, (std::vector<double>{3, 2, 4, 2, 1, 3, 2, 1, 3, 2, 2, 3, 3, 2, 3}));
    EXPECT_NEAR(jackknife.mean, 1.0 / 3.0, 1e-14);
    EXPECT_NEAR(jackknife.standard_error, std::sqrt(11.0 / 108.0), 1e-14);
}

/** @brief The experiments replay votes that the test wrote, so nothing is read back from the runner. Twelve
 *  variables join early in most experiments, and the others join late in few. */
TEST(CTRexFdpJackknife, TheSelectorGivesTheNumbersOfTheScriptedVotes) {
    constexpr std::size_t K = 8, p = 40, T_max = 12;
    Comparison comparison;
    for (int seed = 1; seed <= data_sets; ++seed) {
        std::mt19937 gen(static_cast<unsigned>(seed));
        fj::ExperimentRecords votes(K, std::vector<std::vector<std::size_t>>(T_max));
        for (auto& experiment : votes) {
            for (std::size_t j = 0; j < p; ++j) {
                const double joins = rnd::uniform_real(gen, 0.0, j < 12 ? 3.0 : 60.0);
                for (std::size_t t = 0; t < T_max; ++t) {
                    if (static_cast<double>(t) >= joins) { experiment[t].push_back(j); }
                }
            }
        }
        std::vector<ctrex::ctsolvers::ad::SparseBetaPath> paths;
        for (const auto& experiment : votes) { paths.push_back(fx::path_of(p, experiment)); }

        const Data data(20, static_cast<Eigen::Index>(p), static_cast<unsigned>(seed));
        ct::MatrixXcd X = data.X;
        ct::VectorXcd y = data.y;
        Eigen::Map<ct::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        const Eigen::Map<ct::VectorXcd> ym(y.data(), y.size());
        auto control = fx::quiet_control(seed);
        control.K = K;
        control.max_dummy_multiplier = 3;
        fx::ScriptedPathSelector selector(Xm, ym, 0.3, control);
        selector.replay(std::move(paths));
        const tc::CTRexResult result = selector.select();
        comparison.add(result, votes, result.FDP_hat_mat);
    }
    EXPECT_LT(comparison.difference, tolerance);
    EXPECT_GE(comparison.selections, 1);
    EXPECT_GE(comparison.positive_errors, 1);
}

/** @brief The plain selector and T-Rex+GVS on complex data with n > p and with p > n: the stored estimate, the
 *  mean and the standard error agree with the plain computation from the votes of the run. */
TEST(CTRexFdpJackknife, TheSelectorsGiveTheNumbersOfThePlainComputation) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{90, 30}, {60, 90}}) {
        SCOPED_TRACE(testing::Message() << "n = " << n << ", p = " << p);
        Comparison plain, grouped;
        for (int seed = 1; seed <= data_sets; ++seed) {
            const Data data(n, p, static_cast<unsigned>(seed));
            auto control = fx::quiet_control(seed);
            control.K = 10;
            compare_run<tc::CTRexSelector>(data, 0.2, control, plain);
            auto gvs_control = fx::quiet_control<tg::CTRexGVSControl>(seed);
            gvs_control.K = 10;
            compare_run<tg::CTRexGVSSelector>(data, 0.2, gvs_control, grouped);
        }
        for (const Comparison& comparison : {plain, grouped}) {
            EXPECT_LT(comparison.difference, tolerance);
            EXPECT_GE(comparison.selections, 1);
            EXPECT_GE(comparison.positive_errors, 1);
        }
    }
}

/** @brief T-Rex+DA with every method, on one active column per group with n > p and with p > n: the numbers belong
 *  to the deflated estimate of its own cell, and every set of K - 1 experiments has its own deflation. */
TEST(CTRexFdpJackknife, TheDependencyAwareSelectorGivesTheNumbersOfItsDeflation) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{90, 30}, {60, 90}}) {
        for (const auto method :
             {da::DAMethod::AR1, da::DAMethod::BT, da::DAMethod::NN, da::DAMethod::PRIOR_GROUPS}) {
            SCOPED_TRACE(testing::Message() << "n = " << n << ", p = " << p << ", method "
                                            << static_cast<int>(method));
            Comparison comparison;
            for (int seed = 1; seed <= data_sets; ++seed) {
                Data data(n, p, static_cast<unsigned>(seed), /*one_per_group=*/true);
                Eigen::Map<ct::MatrixXcd> Xm(data.X.data(), n, p);
                const Eigen::Map<ct::VectorXcd> ym(data.y.data(), n);
                auto control = fx::quiet_control<da::CTRexDAControl>(seed);
                control.K = 10;
                control.da_method = method;
                control.corr_coef = 0.1;
                if (method == da::DAMethod::PRIOR_GROUPS) {
                    control.prior_groups.emplace_back();
                    for (Eigen::Index j = 0; j < p; ++j) { control.prior_groups.back().push_back(j / 6); }
                }
                DeflationProbe selector(Xm, ym, 0.3, control);
                const tc::CTRexResult result = selector.select();
                EXPECT_EQ(selector.get_result().mean_FDP_hat, result.mean_FDP_hat);
                EXPECT_EQ(selector.get_result().sd_FDP_hat, result.sd_FDP_hat);
                if (result.selected_indices.empty()) { continue; }
                comparison.add(result, selector.records(), selector.selected_FDP_hat_mat(), selector.mates());
            }
            EXPECT_LT(comparison.difference, tolerance);
            EXPECT_GE(comparison.selections, 1);
            EXPECT_GE(comparison.positive_errors, 1);
        }
    }
}

/** @brief At n = 16 paths end within the T-loop, and a variable loses their votes. Counted as evidence, a lost
 *  vote under a negative scale gives an estimate of 0 or near it and a standard error of up to 2. A number in
 *  [0, 1] has a standard deviation of at most 1/2. White columns, three of them active, with n = p and p > n. */
TEST(CTRexFdpJackknife, NoSelectionRestsOnAVoteThatAnEndedPathTookAway) {
    constexpr Eigen::Index n = 16;
    constexpr int runs = 100;
    for (const Eigen::Index p : {16, 60}) {
        double largest = 0.0;
        int selections = 0;
        for (int seed = 0; seed < runs; ++seed) {
            ct::MatrixXcd X(n, p), noise(n, 1);
            dummygen::generate_dummies(X, n, p, static_cast<unsigned>(seed));
            dummygen::generate_dummies(noise, n, 1, static_cast<unsigned>(seed) + 100000);
            ct::VectorXcd y = ct::Scalar(1.0, 1.0) * (X.col(0) + X.col(5) + X.col(10)) + 0.85 * noise.col(0);
            for (const auto method : {da::DAMethod::BT, da::DAMethod::NN}) {
                ct::MatrixXcd X_run = X;
                Eigen::Map<ct::MatrixXcd> Xm(X_run.data(), n, p);
                const Eigen::Map<ct::VectorXcd> ym(y.data(), n);
                auto control = fx::quiet_control<da::CTRexDAControl>(11);
                control.da_method = method;
                control.max_dummy_multiplier = 2;
                da::CTRexDASelector selector(Xm, ym, 0.4, control);
                const tc::CTRexResult result = selector.select();
                selections += result.selected_indices.empty() ? 0 : 1;
                largest = std::max(largest, result.sd_FDP_hat);
            }
        }
        EXPECT_LT(largest, 0.5) << "p = " << p;
        EXPECT_GE(selections, 10) << "p = " << p;
    }
}

/** @brief An empty selection has the numbers 0. At the target 0 the design has no feasible cell. */
TEST(CTRexFdpJackknife, AnEmptySelectionHasTheNumbersZero) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{90, 30}, {60, 90}}) {
        Data data(n, p, 1);
        Eigen::Map<ct::MatrixXcd> Xm(data.X.data(), n, p);
        const Eigen::Map<ct::VectorXcd> ym(data.y.data(), n);
        auto control = fx::quiet_control(1);
        control.K = 10;
        control.max_dummy_multiplier = 1;
        tc::CTRexSelector selector(Xm, ym, 0.0, control);
        const tc::CTRexResult result = selector.select();
        ASSERT_TRUE(result.selected_indices.empty());
        ASSERT_EQ(result.T_star, 0u) << "no feasible cell";
        EXPECT_EQ(result.mean_FDP_hat, 0.0);
        EXPECT_EQ(result.sd_FDP_hat, 0.0);
    }
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::fdp_jackknife
