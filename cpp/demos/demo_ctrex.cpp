// ============================================================================
// demo_ctrex.cpp
// ============================================================================
/**
 * @file demo_ctrex.cpp
 *
 * @brief End-to-end demo of the Complex T-Rex selector, reproducing the
 * setting of the CTrex R reference Demo_ctrex.R: n = 1000 samples, p = 1500
 * complex predictors, 10 active coefficients (1 + 1i), linear SNR 2,
 * tFDR = 0.1, K = 20 random experiments.
 *
 * Usage: demo_ctrex [n] [p] [num_actives] [snr] [tFDR] [seed]
 */
// ============================================================================

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include <ctrex_utils/datageneration/utils_datagen.hpp>
#include <ctrex_utils/eval_metrics/utils_eval_rates.hpp>
#include <ctrex_selector_methods/ctrex_core/ctrex.hpp>

namespace tc = ctrex::ctrex_selector_methods::ctrex_core;
namespace datagen = ctrex::ctrex_utils::datageneration::datagen;
namespace rates = ctrex::ctrex_utils::eval::rates;

int main(int argc, char** argv) {
    const Eigen::Index n = (argc > 1) ? std::atoll(argv[1]) : 1000;
    const Eigen::Index p = (argc > 2) ? std::atoll(argv[2]) : 1500;
    const std::size_t num_actives = (argc > 3)
        ? static_cast<std::size_t>(std::atoll(argv[3])) : 10;
    const double snr = (argc > 4) ? std::atof(argv[4]) : 2.0;
    const double tFDR = (argc > 5) ? std::atof(argv[5]) : 0.1;
    const std::int64_t seed = (argc > 6) ? std::atoll(argv[6]) : 42;

    std::cout << "Complex T-Rex demo: n = " << n << ", p = " << p
              << ", actives = " << num_actives << ", SNR = " << snr
              << ", tFDR = " << tFDR << ", seed = " << seed << "\n";

    // 1. Synthetic WCCCG regression problem (ctlars::generate_ccg_data port)
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = num_actives;
    config.snr_linear = snr;
    auto data = datagen::generate_ccg_data(
        n, p, static_cast<unsigned int>(seed), config);

    // 2. Run the Complex T-Rex selector
    tc::CTRexControlParameter ctrl;
    ctrl.K = 20;
    ctrl.max_dummy_multiplier = 10;

    Eigen::Map<Eigen::MatrixXcd> Xm(data.X.data(), n, p);
    Eigen::Map<Eigen::VectorXcd> ym(data.y.data(), n);
    tc::CTRexSelector selector(Xm, ym, tFDR, ctrl, seed, /*verbose=*/true);

    const auto start = std::chrono::steady_clock::now();
    const auto result = selector.select();
    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    // 3. Evaluate against the known support
    std::vector<std::size_t> selected;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (result.selected_var(j) == 1) {
            selected.push_back(static_cast<std::size_t>(j));
        }
    }

    std::cout << "\nSelected " << selected.size() << " variables in "
              << elapsed << " s (T_stop = " << result.T_stop
              << ", num_dummies = " << result.num_dummies
              << ", v_thresh = " << result.v_thresh << ")\n";
    std::cout << "Selected (0-based): ";
    for (auto idx : selected) { std::cout << idx << " "; }
    std::cout << "\nTrue support      : ";
    for (auto idx : data.support) { std::cout << idx << " "; }
    std::cout << "\nFDP = " << rates::compute_fdp(selected, data.support)
              << ", TPP = " << rates::compute_tpp(selected, data.support)
              << "\n";
    return 0;
}
