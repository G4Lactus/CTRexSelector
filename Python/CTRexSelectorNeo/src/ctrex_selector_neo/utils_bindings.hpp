// ============================================================================
// utils_bindings.hpp
// ============================================================================
/**
 * @file utils_bindings.hpp
 *
 * @brief pybind11 bindings for the ctrex_utils layer: synthetic data
 * generation, dummy generation, evaluation metrics, and OpenMP control.
 */
// ============================================================================
#ifndef CTREX_PYTHON_UTILS_BINDINGS_HPP
#define CTREX_PYTHON_UTILS_BINDINGS_HPP

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_utils/datageneration/utils_datagen.hpp>
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/eval_metrics/utils_eval_rates.hpp>
#include <ctrex_utils/openmp/utils_openmp.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

namespace py = pybind11;

inline void bind_utils_module(py::module& m) {
    namespace datagen = ctrex::ctrex_utils::datageneration::datagen;
    namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
    namespace rates = ctrex::ctrex_utils::eval::rates;
    namespace ct = ctrex::ctrex_utils::types;

    // ------------------------------------------------------------------
    // Synthetic complex regression data (WCCCG, generate_ccg_data.R port)
    // ------------------------------------------------------------------
    py::class_<datagen::SyntheticCCGConfig>(m, "SyntheticCCGConfig",
            "Configuration of the synthetic WCCCG regression generator.")
        .def(py::init<>())
        .def_readwrite("sd_xr", &datagen::SyntheticCCGConfig::sd_xr,
                       "SD of the real predictor component.")
        .def_readwrite("sd_xi", &datagen::SyntheticCCGConfig::sd_xi,
                       "SD of the imaginary predictor component.")
        .def_readwrite("beta_cardinality",
                       &datagen::SyntheticCCGConfig::beta_cardinality,
                       "Number of active (non-zero) coefficients.")
        .def_readwrite("beta_value", &datagen::SyntheticCCGConfig::beta_value,
                       "Complex value assigned to active coefficients.")
        .def_readwrite("set_snr", &datagen::SyntheticCCGConfig::set_snr,
                       "Derive noise power from the target SNR.")
        .def_readwrite("snr_linear", &datagen::SyntheticCCGConfig::snr_linear,
                       "Target linear SNR (used when set_snr is True).")
        .def_readwrite("noise_power", &datagen::SyntheticCCGConfig::noise_power,
                       "Explicit noise power (used when set_snr is False).");

    py::class_<datagen::SyntheticCCGData>(m, "SyntheticCCGData",
            "Synthetic complex regression problem (X, y, truth).")
        .def_readonly("X", &datagen::SyntheticCCGData::X,
                      "Complex design matrix (n x p).")
        .def_readonly("y", &datagen::SyntheticCCGData::y,
                      "Noisy complex response (n).")
        .def_readonly("y_true", &datagen::SyntheticCCGData::y_true,
                      "Noise-free response X @ beta (n).")
        .def_readonly("beta", &datagen::SyntheticCCGData::beta,
                      "True complex coefficient vector (p).")
        .def_readonly("support", &datagen::SyntheticCCGData::support,
                      "0-based indices of the true support.")
        .def_readonly("snr_linear", &datagen::SyntheticCCGData::snr_linear,
                      "Realized linear SNR.")
        .def_readonly("noise_power", &datagen::SyntheticCCGData::noise_power,
                      "Noise power used.");

    m.def("generate_ccg_data", &datagen::generate_ccg_data,
          py::arg("n"), py::arg("p"), py::arg("seed"),
          py::arg("config") = datagen::SyntheticCCGConfig(),
          "Generate a synthetic complex-valued sparse regression problem "
          "(port of ctlars::generate_ccg_data).");

    // ------------------------------------------------------------------
    // Complex dummy generation
    // ------------------------------------------------------------------
    m.def("generate_dummies",
          [](Eigen::Index n, Eigen::Index p, std::uint64_t seed,
             const dg::Distribution& dist, std::size_t col_offset) {
              ct::MatrixXcd D(n, p);
              dg::generate_dummies(D, static_cast<std::size_t>(n),
                                   static_cast<std::size_t>(p), seed, dist,
                                   col_offset);
              return D;
          },
          py::arg("n"), py::arg("p"), py::arg("seed"),
          py::arg("distribution") = dg::Distribution(),
          py::arg("col_offset") = 0,
          "Generate an (n x p) complex dummy matrix with per-column hashed "
          "64-bit seeding (CN(0,1) or circular-uniform). col_offset places "
          "the block at a global column index within the seed's domain "
          "(prefix-stable incremental growth).");

    m.def("mix_seed", &dg::mix_seed, py::arg("base"), py::arg("index"),
          "Deterministic per-index seed derivation (MurmurHash3 finalizer, "
          "32-bit).");

    m.def("mix_seed64", &dg::mix_seed64, py::arg("base"), py::arg("index"),
          "Deterministic per-index seed derivation (splitmix64 finalizer, "
          "64-bit; injective in the index for a fixed base).");

    // ------------------------------------------------------------------
    // Evaluation metrics
    // ------------------------------------------------------------------
    m.def("compute_fdp",
          static_cast<double (*)(const std::vector<std::size_t>&,
                                 const std::vector<std::size_t>&)>(
              &rates::compute_fdp),
          py::arg("selected_indices"), py::arg("true_support"),
          "False discovery proportion from index sets.");

    m.def("compute_tpp",
          static_cast<double (*)(const std::vector<std::size_t>&,
                                 const std::vector<std::size_t>&)>(
              &rates::compute_tpp),
          py::arg("selected_indices"), py::arg("true_support"),
          "True positive proportion from index sets.");

    m.def("compute_fdp_dense",
          [](const ct::VectorXcd& beta_hat, const ct::VectorXcd& beta_true,
             double eps) {
              return rates::compute_fdp(beta_hat, beta_true, eps);
          },
          py::arg("beta_hat"), py::arg("beta_true"), py::arg("eps") = 1e-15,
          "FDP from dense complex coefficient vectors (|beta| > eps).");

    m.def("compute_tpp_dense",
          [](const ct::VectorXcd& beta_hat, const ct::VectorXcd& beta_true,
             double eps) {
              return rates::compute_tpp(beta_hat, beta_true, eps);
          },
          py::arg("beta_hat"), py::arg("beta_true"), py::arg("eps") = 1e-15,
          "TPP from dense complex coefficient vectors (|beta| > eps).");

    // ------------------------------------------------------------------
    // OpenMP control
    // ------------------------------------------------------------------
    m.def("get_max_threads", &ctrex::ctrex_utils::openmp::get_max_threads,
          "Maximum number of OpenMP threads (1 without OpenMP).");
    m.def("set_num_threads", &ctrex::ctrex_utils::openmp::set_num_threads,
          py::arg("num_threads"),
          "Set the number of OpenMP threads (no-op without OpenMP).");
}

#endif /* CTREX_PYTHON_UTILS_BINDINGS_HPP */
