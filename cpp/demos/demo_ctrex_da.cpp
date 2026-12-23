// ============================================================================
// demo_ctrex_da.cpp
// ============================================================================
/**
 * @file demo_ctrex_da.cpp
 *
 * @brief The plain Complex T-Rex selector against the dependency-aware one
 * (T-Rex+DA) on a strongly correlated, grouped complex design.
 *
 * @details Setup (defaults in brackets):
 * - Design: n [200] samples, p [60] complex predictors in p / group_size [12]
 *   groups of group_size [5] consecutive columns. Group g has a base column
 *   b_g; member j of the group is x_j = b_g exp(i theta_j) + f_j z_j, with
 *   b_g and z_j columns of i.i.d. CN(0, 1) entries, theta_j uniform in
 *   [0, 2 pi), and f_j = 0.1 for the first member of the group (the clean
 *   member) and f_j = 0.5 for the others (the shadows). Expected coherence
 *   |rho|: clean member to shadow 0.89, shadow to shadow 0.80, across groups 0.
 * - Support: the clean members of the first num_active_groups [3] groups
 *   (columns 0, 5, 10), each with the coefficient 1 + 1i.
 * - Response: y = X beta + e, e with i.i.d. CN(0, sigma^2) entries and
 *   sigma^2 = ||X beta||^2 / (8 n): a linear signal-to-noise ratio of 8.
 * - Selectors, each on its own copy of X and y, all with K = 20 random
 *   experiments (voting grid 0.5, 0.55, ..., 0.95), the L-loop at its default
 *   (STANDARD, at most 10 p dummies), T_stop at most min(num_dummies,
 *   ceil(n / 2)), L2 scaling, no centering, the target FDR tFDR [0.2] and the
 *   selector seed s:
 *   1. CTRexSelector with CT-LARS (the plain selector).
 *   2. CTRexDASelector, method BT (single linkage, rho grid of min(20, p)
 *      points), with CT-LARS.
 *   3. The same with CT-OMP, the exchangeable tie band 0.25 and the T-loop
 *      stagnation stop at its default (on for CT-OMP).
 * - Seeding: seed s [99] draws the base columns (generate_dummies, seed s) and
 *   the columns z (seed s + 1). One std::mt19937 seeded with s + 2 draws the
 *   phases, then the response noise, through the portable transforms, so the
 *   data agree on every platform up to the last bits of std::log, std::cos and
 *   std::sin.
 *
 * Usage: demo_ctrex_da [n] [p] [group_size] [num_active_groups] [tFDR] [seed]
 * - n: number of samples, >= 1.
 * - p: number of predictors, a multiple of group_size.
 * - group_size: columns per group, >= 2.
 * - num_active_groups: groups whose clean member is active, in [1, p / group_size].
 * - tFDR: target FDR in [0, 1].
 * - seed: seed s of the data and of the three selectors, >= 0.
 *
 * Output: per selector the number selected, the FDP, the TPP, the run time
 * (construction and select()) and its false discoveries, split into shadows of
 * an active clean member and columns of inactive groups. Below the table the
 * true support and the columns each selector selected.
 *
 * What the demo shows, measured over the seeds 1 to 100 at the other defaults
 * (Release and Debug identical run by run):
 *
 *     Selector               mean FDP   FDP > 0.2   mean TPP   full support
 *     T-Rex, CT-LARS            0.481    97 / 100      1.000       100 / 100
 *     T-Rex+DA BT, CT-LARS      0.021     5 / 100      0.573        27 / 100
 *     T-Rex+DA BT, CT-OMP       0.021     8 / 100      0.967        96 / 100
 *
 * The plain selector exceeds the target. Of its false discoveries 296 of 333
 * are shadows of the active members. T-Rex+DA holds the target and selects no
 * such shadow. With CT-LARS it pays in TPP, with CT-OMP and the tie band it
 * keeps the support.
 */
// ============================================================================

// std includes
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ctrex_da/ctrex_da.hpp>

// utils includes
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/eval_metrics/utils_eval_rates.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

namespace core = ctrex::ctrex_selector_methods::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ctrex_da;
namespace sd = ctrex::ctrex_selector_methods::ctrex_utils::solver_dispatch;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace rates = ctrex::ctrex_utils::eval::rates;
namespace rnd = ctrex::ctrex_utils::random;
namespace ct = ctrex::ctrex_utils::types;

namespace {

/** @brief Noise fraction f of the first (clean) member of each group. */
constexpr double cleanNoise = 0.1;

/** @brief Noise fraction f of the other members of each group (the shadows). */
constexpr double shadowNoise = 0.5;

/** @brief Linear signal-to-noise ratio of the response. */
constexpr double signalToNoise = 8.0;

/** @brief Number of random experiments K of every selector. */
constexpr int numExperiments = 20;

/** @brief Width of the exchangeable tie band of the CT-OMP selector. */
constexpr double exchangeableTieBand = 0.25;

/** @brief Usage line of the demo. */
constexpr const char* usage =
    "Usage: demo_ctrex_da [n] [p] [group_size] [num_active_groups] [tFDR] [seed]";

/** @brief Returns command-line argument i as an integer, or fallback when it is absent. */
long long integerArgument(int argc, char** argv, int i, long long fallback) {
    return (argc > i) ? std::stoll(argv[i]) : fallback;
}

/** @brief Returns command-line argument i as a real number, or fallback when it is absent. */
double realArgument(int argc, char** argv, int i, double fallback) {
    return (argc > i) ? std::stod(argv[i]) : fallback;
}

/** @brief Selected columns (0-based, ascending) and run time of one selector. */
struct SelectorRun {
    /** @brief Name of the selector in the output table. */
    std::string name;
    /** @brief Selected columns, 0-based and ascending. */
    std::vector<std::size_t> selected;
    /** @brief Seconds for construction and select(). */
    double seconds = 0.0;
};

/** @brief Returns the 0-based columns whose indicator is 1. */
std::vector<std::size_t> selectedColumns(const ct::VectorXi& indicator) {
    std::vector<std::size_t> columns;
    for (Eigen::Index j = 0; j < indicator.size(); ++j) {
        if (indicator(j) == 1) { columns.push_back(static_cast<std::size_t>(j)); }
    }
    return columns;
}

/** @brief Returns the run of the plain selector with CT-LARS on its own copy of X and y. */
SelectorRun runPlain(ct::MatrixXcd X, ct::VectorXcd y, double tFDR, std::int64_t seed) {
    const auto start = std::chrono::steady_clock::now();
    core::CTRexControlParameter ctrl;
    ctrl.K = numExperiments;
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
    core::CTRexSelector selector(Xm, ym, tFDR, ctrl, seed, /*verbose=*/false);
    const auto result = selector.select();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return {"T-Rex, CT-LARS", selectedColumns(result.selected_var), seconds};
}

/**
 * @brief Returns the run of T-Rex+DA with BT on its own copy of X and y: with
 * CT-LARS, or with CT-OMP and the exchangeable tie band (stagnation stop at its
 * default).
 */
SelectorRun runDA(ct::MatrixXcd X, ct::VectorXcd y, double tFDR, std::int64_t seed, bool omp) {
    const auto start = std::chrono::steady_clock::now();
    da::CTRexDAControlParameter ctrl;
    ctrl.ctrex_ctrl.K = numExperiments;
    ctrl.method = da::DAMethod::BT;
    if (omp) {
        ctrl.ctrex_ctrl.solver_type = sd::SolverTypeForCTRex::CTOMP;
        ctrl.ctrex_ctrl.solver_params.exch_tie_alpha = exchangeableTieBand;
    }
    Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
    da::CTRexDASelector selector(Xm, ym, tFDR, ctrl, seed, /*verbose=*/false);
    selector.select();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return {omp ? "T-Rex+DA BT, CT-OMP" : "T-Rex+DA BT, CT-LARS",
            selectedColumns(selector.getDAResult().selected_var), seconds};
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Eigen::Index n = integerArgument(argc, argv, 1, 200);
        const Eigen::Index p = integerArgument(argc, argv, 2, 60);
        const Eigen::Index group_size = integerArgument(argc, argv, 3, 5);
        const Eigen::Index num_active_groups = integerArgument(argc, argv, 4, 3);
        const double tFDR = realArgument(argc, argv, 5, 0.2);
        const long long seed = integerArgument(argc, argv, 6, 99);

        if (n < 1 || group_size < 2 || p < group_size || p % group_size != 0 ||
            num_active_groups < 1 || num_active_groups > p / group_size || seed < 0) {
            throw std::invalid_argument(
                "n >= 1, group_size >= 2, p a multiple of group_size, num_active_groups in "
                "[1, p / group_size] and seed >= 0 are required.");
        }
        const Eigen::Index num_groups = p / group_size;

        std::cout << "Complex T-Rex against T-Rex+DA: n = " << n << ", p = " << p
                  << ", group_size = " << group_size << ", groups = " << num_groups
                  << ", active_groups = " << num_active_groups
                  << ", tFDR = " << tFDR << ", seed = " << seed << "\n\n";

        // 1. Correlated grouped design: member j of group g is
        //    b_g exp(i theta_j) + f_j z_j (f_j = cleanNoise for the first member).
        ct::MatrixXcd base(n, num_groups);
        ct::MatrixXcd noise(n, p);
        dg::generate_dummies(base, static_cast<std::size_t>(n),
                             static_cast<std::size_t>(num_groups),
                             static_cast<std::uint64_t>(seed));
        dg::generate_dummies(noise, static_cast<std::size_t>(n),
                             static_cast<std::size_t>(p),
                             static_cast<std::uint64_t>(seed) + 1u);

        std::mt19937 gen(static_cast<std::uint32_t>(seed) + 2u);
        ct::MatrixXcd X(n, p);
        for (Eigen::Index j = 0; j < p; ++j) {
            const double theta = rnd::uniformReal(gen, 0.0, 2.0 * std::numbers::pi);
            const double noise_fraction = (j % group_size == 0) ? cleanNoise : shadowNoise;
            X.col(j) = base.col(j / group_size) * ct::Scalar(std::cos(theta), std::sin(theta)) +
                       noise_fraction * noise.col(j);
        }

        // 2. Response: the clean members of the first groups with 1 + 1i, and
        //    complex Gaussian noise at the signal-to-noise ratio.
        std::vector<std::size_t> support;
        ct::VectorXcd y_true = ct::VectorXcd::Zero(n);
        for (Eigen::Index g = 0; g < num_active_groups; ++g) {
            const Eigen::Index j = g * group_size;
            support.push_back(static_cast<std::size_t>(j));
            y_true += ct::Scalar(1.0, 1.0) * X.col(j);
        }
        const double noise_power =
            y_true.squaredNorm() / static_cast<double>(n) / signalToNoise;
        const double noise_sd = std::sqrt(noise_power / 2.0);
        ct::VectorXcd y(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            const auto [re, im] = rnd::normalPair(gen);
            y(i) = y_true(i) + ct::Scalar(noise_sd * re, noise_sd * im);
        }

        // 3. Three selectors on the same data, each on its own copy of X and y.
        const std::int64_t selector_seed = seed;
        const std::vector<SelectorRun> runs = {
            runPlain(X, y, tFDR, selector_seed),
            runDA(X, y, tFDR, selector_seed, /*omp=*/false),
            runDA(X, y, tFDR, selector_seed, /*omp=*/true)};

        // 4. One row per selector; a false discovery is a shadow of an active
        //    clean member or a column of an inactive group.
        std::cout << std::left << std::setw(22) << "Selector" << std::right
                  << std::setw(9) << "selected" << std::setw(7) << "FDP"
                  << std::setw(7) << "TPP" << std::setw(10) << "time [s]"
                  << std::setw(13) << "FD shadows" << std::setw(13) << "FD inactive" << "\n";
        for (const auto& run : runs) {
            std::size_t shadows = 0;
            std::size_t inactive = 0;
            for (const auto j : run.selected) {
                const auto g = static_cast<Eigen::Index>(j) / group_size;
                if (g >= num_active_groups) {
                    ++inactive;
                } else if (static_cast<Eigen::Index>(j) % group_size != 0) {
                    ++shadows;
                }
            }
            std::cout << std::left << std::setw(22) << run.name << std::right
                      << std::setw(9) << run.selected.size() << std::fixed
                      << std::setprecision(3) << std::setw(7)
                      << rates::compute_fdp(run.selected, support) << std::setw(7)
                      << rates::compute_tpp(run.selected, support) << std::setw(10)
                      << run.seconds << std::setw(13) << shadows << std::setw(13) << inactive
                      << "\n";
        }

        std::cout << "\n" << std::left << std::setw(22) << "True support" << ":";
        for (const auto j : support) { std::cout << " " << j; }
        for (const auto& run : runs) {
            std::cout << "\n" << std::setw(22) << run.name << ":";
            for (const auto j : run.selected) { std::cout << " " << j; }
        }
        std::cout << "\n";
    } catch (const std::exception& error) {
        std::cerr << "demo_ctrex_da: " << error.what() << "\n" << usage << "\n";
        return 1;
    }
    return 0;
}
