// ============================================================================
// demo_ctrex.cpp
// ============================================================================
/**
 * @file demo_ctrex.cpp
 *
 * @brief End-to-end demo of the Complex T-Rex selector: n = 1000 samples, p = 1500
 * complex predictors, 10 active coefficients (1 + 1i), linear SNR 2,
 * tFDR = 0.1, K = 20 random experiments.
 *
 * Usage: demo_ctrex [n] [p] [n_actives] [snr] [tFDR] [seed]
 * - n, p: number of samples and of predictors, >= 1.
 * - n_actives: number of active coefficients, in [1, p].
 * - snr: linear SNR, > 0.
 * - tFDR: target FDR in [0, 1].
 * - seed: seed of the data and of the selector, >= 0.
 */
// ============================================================================

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cmetrics/metrics.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace datagen = ctrex::utils::datageneration::datagen;
namespace metrics = ctrex::metrics;

namespace {

/** @brief Usage line of the demo. */
constexpr const char* usage = "Usage: demo_ctrex [n] [p] [n_actives] [snr] [tFDR] [seed]";

/** @brief Returns command-line argument i as an integer, or fallback when it is absent. */
long long integer_argument(int argc, char** argv, int i, long long fallback) {
    return (argc > i) ? std::stoll(argv[i]) : fallback;
}

/** @brief Returns command-line argument i as a real number, or fallback when it is absent. */
double real_argument(int argc, char** argv, int i, double fallback) {
    return (argc > i) ? std::stod(argv[i]) : fallback;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Eigen::Index n = integer_argument(argc, argv, 1, 1000);
        const Eigen::Index p = integer_argument(argc, argv, 2, 1500);
        const Eigen::Index n_actives = integer_argument(argc, argv, 3, 10);
        const double snr = real_argument(argc, argv, 4, 2.0);
        const double tFDR = real_argument(argc, argv, 5, 0.1);
        const std::int64_t seed = integer_argument(argc, argv, 6, 42);

        if (n < 1 || p < 1 || n_actives < 1 || n_actives > p || seed < 0) {
            throw std::invalid_argument("n >= 1, p >= 1, n_actives in [1, p] and seed >= 0 are required.");
        }

        std::cout << "Complex T-Rex demo: n = " << n << ", p = " << p
                  << ", actives = " << n_actives << ", SNR = " << snr
                  << ", tFDR = " << tFDR << ", seed = " << seed << "\n";

        // 1. Synthetic regression problem, X white and circularly-symmetric complex Gaussian
        datagen::SyntheticDataConfig config;
        config.n_actives = static_cast<std::size_t>(n_actives);
        config.snr = snr;
        auto data = datagen::generate_data(
            n, p, static_cast<unsigned int>(seed), config);

        // 2. Run the Complex T-Rex selector
        tc::CTRexControl control;
        control.K = 20;
        control.max_dummy_multiplier = 10;
        control.seed = seed;
        control.verbose = true;

        Eigen::Map<ct::MatrixXcd> X_map(data.X.data(), n, p);
        Eigen::Map<ct::VectorXcd> y_map(data.y.data(), n);
        tc::CTRexSelector selector(X_map, y_map, tFDR, control);

        const auto start = std::chrono::steady_clock::now();
        const auto result = selector.select();
        const auto elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();

        // 3. Evaluate against the known support
        const std::vector<std::size_t>& selected = result.selected_indices;

        std::cout << "\nSelected " << selected.size() << " variables in "
                  << elapsed << " s (T_stop = " << result.T_stop
                  << ", num_dummies = " << result.num_dummies
                  << ", v_thresh = " << result.v_thresh << ")\n";
        std::cout << "Selected (0-based): ";
        for (auto j : selected) { std::cout << j << " "; }
        std::cout << "\nTrue support      : ";
        for (auto j : data.support) { std::cout << j << " "; }
        std::cout << "\nFDP = " << metrics::fdp(selected, data.support)
                  << ", TPP = " << metrics::tpp(selected, data.support)
                  << "\n";
    } catch (const std::exception& error) {
        std::cerr << "demo_ctrex: " << error.what() << "\n" << usage << "\n";
        return 1;
    }
    return 0;
}
