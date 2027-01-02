// ============================================================================
// utils_bindings.hpp
// ============================================================================
/**
 * @file utils_bindings.hpp
 *
 * @brief pybind11 bindings for the cutils layer: synthetic data generation,
 * dummy generation, and the thread budget.
 */
// ============================================================================
#ifndef CTREX_PYTHON_UTILS_BINDINGS_HPP
#define CTREX_PYTHON_UTILS_BINDINGS_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "binding_helpers.hpp"

namespace py = pybind11;

namespace ctrex_py {

/** @brief Refuses a negative size and a product n * p beyond the index type. Eigen checks both in a build with
 *  assertions alone, and a wrapped product would give a matrix that is smaller than the loops over it.
 *  @throws pybind11::value_error that names the function @p name. */
inline void check_sizes(Eigen::Index n, Eigen::Index p, const char* name) {
    const std::string got = " Got: n = " + std::to_string(n) + ", p = " + std::to_string(p) + ".";
    if (n < 0 || p < 0) {
        throw py::value_error(std::string(name) + ": n and p must be >= 0." + got);
    }
    if (p > 0 && n > std::numeric_limits<Eigen::Index>::max() / p) {
        throw py::value_error(std::string(name) + ": n * p must fit into the index type of a matrix." + got);
    }
}

}  // namespace ctrex_py

inline void bind_utils_module(py::module& m) {
    namespace datagen = ctrex::utils::datageneration::datagen;
    namespace dummygen = ctrex::utils::datageneration::dummygen;
    namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;
    namespace ct = ctrex::utils::types;
    namespace openmp = ctrex::utils::openmp;

    // ------------------------------------------------------------------
    // Synthetic complex regression data (white circular complex Gaussian X, WCCCG)
    // ------------------------------------------------------------------
    py::class_<datagen::SyntheticDataConfig>(m, "SyntheticDataConfig",
            "Configuration of the synthetic WCCCG regression generator.")
        .def(py::init<>())
        .def_property("sd_X_real", ctrex_py::number_getter(&datagen::SyntheticDataConfig::sd_X_real),
                      ctrex_py::number_setter(&datagen::SyntheticDataConfig::sd_X_real),
                      "SD of the real predictor component, finite and >= 0.")
        .def_property("sd_X_imag", ctrex_py::number_getter(&datagen::SyntheticDataConfig::sd_X_imag),
                      ctrex_py::number_setter(&datagen::SyntheticDataConfig::sd_X_imag),
                      "SD of the imaginary predictor component, finite and "
                      ">= 0.")
        .def_property("n_actives", ctrex_py::number_getter(&datagen::SyntheticDataConfig::n_actives),
                      ctrex_py::number_setter(&datagen::SyntheticDataConfig::n_actives),
                      "Number of active (non-zero) coefficients.")
        .def_property("beta_value", ctrex_py::number_getter(&datagen::SyntheticDataConfig::beta_value),
                      ctrex_py::number_setter(&datagen::SyntheticDataConfig::beta_value),
                      "Complex value assigned to active coefficients.")
        .def_property("snr", ctrex_py::number_getter(&datagen::SyntheticDataConfig::snr),
                      ctrex_py::number_setter(&datagen::SyntheticDataConfig::snr),
                      "Target linear SNR, which sets the noise when "
                      "noise_power is None.")
        .def_property("noise_power", ctrex_py::number_getter(&datagen::SyntheticDataConfig::noise_power),
                      ctrex_py::number_setter(&datagen::SyntheticDataConfig::noise_power),
                      "Noise power E[|z|^2], finite and >= 0, or None "
                      "(default). With a value it sets the noise, and "
                      "snr is not read. "
                      "A model without a signal has no SNR and needs a "
                      "value.");

    py::class_<datagen::SyntheticData>(m, "SyntheticData",
            "Synthetic complex regression problem (X, y, truth).")
        .def_readonly("X", &datagen::SyntheticData::X,
                      "Complex design matrix (n x p).")
        .def_readonly("y", &datagen::SyntheticData::y,
                      "Noisy complex response (n).")
        .def_readonly("y_true", &datagen::SyntheticData::y_true,
                      "Noise-free response X @ beta (n).")
        .def_readonly("beta", &datagen::SyntheticData::beta,
                      "True complex coefficient vector (p).")
        .def_readonly("support", &datagen::SyntheticData::support,
                      "0-based indices of the true support.")
        .def_readonly("snr", &datagen::SyntheticData::snr,
                      "Linear SNR of the model, the power of y_true over "
                      "noise_power. The noise as drawn has another power, so "
                      "the SNR of the sample differs from it.")
        .def_readonly("noise_power", &datagen::SyntheticData::noise_power,
                      "Noise power of the model, the variance E[|z|^2] with "
                      "which the noise is drawn.");

    m.def("generate_data", ctrex_py::strict(&datagen::generate_data),
          py::arg("n"), py::arg("p"), py::arg("seed"),
          py::arg("config") = datagen::SyntheticDataConfig(),
          "Generate a synthetic complex-valued sparse regression problem: a "
          "complex Gaussian X, equal coefficients on a random support and "
          "proper complex Gaussian noise.");

    // ------------------------------------------------------------------
    // Complex dummy generation
    // ------------------------------------------------------------------
    m.def("generate_dummies",
          ctrex_py::strict([](Eigen::Index n, Eigen::Index p, std::uint64_t base_seed,
                              const dummygen::DummyDistribution& dist, std::size_t col_offset,
                              std::optional<int> n_threads) {
              ctrex_py::check_sizes(n, p, "generate_dummies");
              ct::MatrixXcd D(n, p);
              dummygen::generate_dummies(D, static_cast<std::size_t>(n),
                                   static_cast<std::size_t>(p), base_seed,
                                   dist, col_offset,
                                   n_threads.value_or(openmp::get_num_threads()));
              return D;
          }),
          py::arg("n"), py::arg("p"), py::arg("base_seed"),
          py::arg("dist") = dummygen::DummyDistribution::complex_gaussian(),
          py::arg("col_offset") = 0, py::arg("n_threads") = py::none(),
          "Generate an (n x p) complex dummy matrix with per-column hashed "
          "64-bit seeding. dist is COMPLEX_GAUSSIAN (the default here). "
          "MATCHED is refused, because it needs the quotients "
          "(generate_matched_dummies()). col_offset places the block at a "
          "global column index within the seed's domain (prefix-stable "
          "incremental growth). n_threads: None = the budget of the library. "
          "The draws do not depend on it.");

    m.def("circularity_quotients",
          ctrex_py::strict([](const ctrex_py::ComplexArray& X, std::optional<int> n_threads) {
              return dn::circularity_quotients(ctrex_py::matrix_map(X, "X"),
                                               n_threads.value_or(openmp::get_num_threads()));
          }),
          py::arg("X"), py::arg("n_threads") = py::none(),
          "Circularity quotient of each column of X, sum c^2 / sum |c|^2 with "
          "c the column minus its mean: 1 for a real column, -1 for a purely "
          "imaginary one, near 0 for a proper one, of modulus at most 1. 0 "
          "for a zero column and for a constant one. "
          "generate_matched_dummies() takes them. n_threads: None = the "
          "budget of the library.");

    m.def("generate_matched_dummies",
          ctrex_py::strict([](Eigen::Index n, Eigen::Index p, std::uint64_t base_seed,
                              const ctrex_py::ComplexArray& quotients, std::size_t col_offset,
                              std::optional<int> n_threads) {
              ctrex_py::check_sizes(n, p, "generate_matched_dummies");
              ct::MatrixXcd D(n, p);
              dummygen::generate_matched_dummies(D, static_cast<std::size_t>(n),
                                           static_cast<std::size_t>(p),
                                           base_seed, ctrex_py::vector_map(quotients, "quotients"), col_offset,
                                           n_threads.value_or(openmp::get_num_threads()));
              return D;
          }),
          py::arg("n"), py::arg("p"), py::arg("base_seed"),
          py::arg("quotients"), py::arg("col_offset") = 0,
          py::arg("n_threads") = py::none(),
          "Generate an (n x p) matrix of dummies that hold given circularity "
          "quotients: column j takes quotients[(col_offset + j) % "
          "len(quotients)], of modulus at most 1. Minus its mean the column "
          "has norm 1 and sum c^2 / sum |c|^2 is the quotient.");

    m.def("mix_seed", ctrex_py::strict(&dummygen::mix_seed), py::arg("base"), py::arg("index"),
          "Deterministic per-index seed derivation (MurmurHash3 finalizer, "
          "32-bit).");

    m.def("mix_seed64", ctrex_py::strict(&dummygen::mix_seed64), py::arg("base"), py::arg("index"),
          "Deterministic per-index seed derivation (splitmix64 finalizer, "
          "64-bit; injective in the index for a fixed base).");

    // ------------------------------------------------------------------
    // Thread budget
    // ------------------------------------------------------------------
    m.def("get_num_threads", &openmp::get_num_threads,
          "Default thread budget of the library, 1 at the start.");
    m.def("set_num_threads",
          ctrex_py::strict([](int n_threads) { return openmp::set_num_threads(n_threads); }),
          py::arg("n_threads"),
          "Set the default thread budget of the library, at least 1, and "
          "return the former one. The thread count of the process stays as it "
          "is.");
    m.def("get_max_threads", &openmp::get_max_threads,
          "Number of threads that the OpenMP runtime can run here (1 without "
          "OpenMP). An upper bound for a budget, not the budget.");
}

#endif /* CTREX_PYTHON_UTILS_BINDINGS_HPP */
