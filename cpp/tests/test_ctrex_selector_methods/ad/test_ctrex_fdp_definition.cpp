// The estimated false discovery proportion and the selection rule over a whole voting grid, against the definitions
// computed by plain loops. The shares are vote counts over K, so a share is compared with a level in integers.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_fdp_definition {

namespace {

namespace ct = ctrex::utils::types;
namespace fdp = ctrex::ctrex_selector_methods::ad::utils::fdp;
namespace rnd = ctrex::utils::random;

constexpr int K = 20;       // random experiments
constexpr int levels = 10;  // the voting grid 0.5, 0.55, ..., 0.95: the levels (K + 2 v) / (2 K)
constexpr double target = 0.2;

/** @brief Drawn vote counts of p variables at T stopping times and deflated shares for them. */
struct Table {
    Eigen::MatrixXi votes;    ///< T x p
    ct::MatrixXd phi_prime;   ///< T x p

    /** @brief Returns whether variable @p j has more votes at T = @p t + 1 than level @p v asks for. */
    bool above(Eigen::Index t, Eigen::Index j, int v) const { return 2 * votes(t, j) > K + 2 * v; }
};

/** @brief Draws a table: every third variable has many votes and a deflated share near them, the others have fewer. In
 *  every fifth table no cell meets the target: variable 0 has all votes, and every deflated share is small. */
Table drawn_table(std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    const auto p = static_cast<Eigen::Index>(6 + rnd::uniform_index(gen, 20));
    const auto T = static_cast<Eigen::Index>(1 + rnd::uniform_index(gen, 5));
    const bool no_cell = seed % 5 == 0;
    Table table{Eigen::MatrixXi(T, p), ct::MatrixXd(T, p)};
    for (Eigen::Index t = 0; t < T; ++t) {
        for (Eigen::Index j = 0; j < p; ++j) {
            const bool strong = j % 3 == 0;
            std::size_t votes = strong ? 14 + rnd::uniform_index(gen, 7) : rnd::uniform_index(gen, 19);
            double weight = strong ? rnd::uniform_real(gen, 0.8, 1.1) : rnd::uniform_real(gen, -1.0, 1.0);
            if (no_cell) {
                if (j == 0) { votes = K; }
                weight *= 0.5;
            }
            table.votes(t, j) = static_cast<int>(votes);
            table.phi_prime(t, j) = weight * static_cast<double>(votes) / K;
        }
    }
    return table;
}

}  // namespace

/** @brief On 300 drawn tables the estimate of every level is the mean of 1 - Phi' over the variables above the level,
 *  in [0, 1] and 0 without a variable. The count matrix holds their number, without the last stopping time. The
 *  selection is taken at the largest count within the target, at a tie at the highest level and then the latest T. */
TEST(CTRexFdpByDefinition, TheEstimateTheCountsAndTheSelectionOnTheWholeVotingGrid) {
    ct::VectorXd grid(levels);
    for (int v = 0; v < levels; ++v) { grid(v) = static_cast<double>(K + 2 * v) / (2 * K); }

    int empty_levels = 0, clamped = 0, without_a_cell = 0, ties = 0, at_the_threshold = 0;
    for (std::uint64_t seed = 1; seed <= 300; ++seed) {
        SCOPED_TRACE("seed " + std::to_string(seed));
        const Table table = drawn_table(seed);
        const Eigen::Index T = table.votes.rows(), p = table.votes.cols();
        const ct::MatrixXd Phi = table.votes.cast<double>() / static_cast<double>(K);

        // The estimate, one call per stopping time for the whole grid
        ct::MatrixXd estimate(T, levels), expected_estimate(T, levels), counts(T, levels);
        for (Eigen::Index t = 0; t < T; ++t) {
            estimate.row(t) =
                fdp::compute_FDP_hat(grid, Phi.row(t).transpose(), table.phi_prime.row(t).transpose()).transpose();
            for (int v = 0; v < levels; ++v) {
                int count = 0;
                double null_mass = 0.0;
                for (Eigen::Index j = 0; j < p; ++j) {
                    if (table.above(t, j, v)) {
                        ++count;
                        null_mass += 1.0 - table.phi_prime(t, j);
                    }
                }
                counts(t, v) = count;
                expected_estimate(t, v) = count == 0 ? 0.0 : std::clamp(null_mass / count, 0.0, 1.0);
                empty_levels += count == 0 ? 1 : 0;
                clamped += null_mass < 0.0 || null_mass > count ? 1 : 0;
            }
        }
        ASSERT_LT((estimate - expected_estimate).norm(), 1e-12);

        // The best cell, searched from the highest level and the latest stopping time downwards
        const Eigen::Index rows = T > 1 ? T - 1 : 1;
        Eigen::Index best_t = -1;
        int best_v = -1, cells_with_the_best_count = 0;
        for (int v = levels - 1; v >= 0; --v) {
            for (Eigen::Index t = rows - 1; t >= 0; --t) {
                if (expected_estimate(t, v) > target) { continue; }
                if (best_t < 0 || counts(t, v) > counts(best_t, best_v)) {
                    best_t = t;
                    best_v = v;
                    cells_with_the_best_count = 0;
                }
                cells_with_the_best_count += counts(t, v) == counts(best_t, best_v) ? 1 : 0;
            }
        }
        ties += cells_with_the_best_count > 1 ? 1 : 0;

        const fdp::SelectVarResult result = fdp::selected_variables(p, target, T, expected_estimate, Phi, grid);
        ASSERT_EQ(result.R_mat.rows(), rows);
        ASSERT_EQ(result.R_mat.cols(), levels);
        EXPECT_TRUE(result.R_mat == counts.topRows(rows));
        EXPECT_EQ(result.T_star, static_cast<std::size_t>(best_t + 1));
        EXPECT_EQ(result.v_thresh, best_t < 0 ? 1.0 : grid(best_v));
        ASSERT_EQ(result.selected_var.size(), p);
        for (Eigen::Index j = 0; j < p; ++j) {
            const bool selected = best_t >= 0 && table.above(best_t, j, best_v);
            EXPECT_EQ(result.selected_var(j), selected ? 1 : 0) << "variable " << j;
            at_the_threshold += best_t >= 0 && 2 * table.votes(best_t, j) == K + 2 * best_v ? 1 : 0;
        }
        without_a_cell += best_t < 0 ? 1 : 0;
    }
    // The tables hold every case of the two rules
    EXPECT_GE(empty_levels, 20);
    EXPECT_GE(clamped, 20);
    EXPECT_GE(without_a_cell, 20);
    EXPECT_GE(ties, 20);
    EXPECT_GE(at_the_threshold, 20);
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::ctrex_fdp_definition
