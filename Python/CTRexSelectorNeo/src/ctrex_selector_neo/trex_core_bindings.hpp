// ============================================================================
// trex_core_bindings.hpp
// ============================================================================
/**
 * @file trex_core_bindings.hpp
 *
 * @brief pybind11 bindings for the base Complex T-Rex selector: enums,
 * control parameters, SelectionResult, and the CTRexSelector wrapper.
 *
 * @details The C++ CTRexSelector copies and standardizes X internally (the
 * caller's buffer is never modified), so the NumPy buffers only need to
 * outlive the constructor; the keep_alive policies keep them safe regardless.
 */
// ============================================================================
#ifndef CTREX_PYTHON_TREX_CORE_BINDINGS_HPP
#define CTREX_PYTHON_TREX_CORE_BINDINGS_HPP

#include <memory>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <trex_selector_methods/trex_core/trex.hpp>
#include <utils/datageneration/utils_dummygen.hpp>

namespace py = pybind11;

namespace tc_bind {
namespace tc = ctrex::trex_selector_methods::trex_core;
namespace dg = ctrex::utils::datageneration::dummygen;
}  // namespace tc_bind

// ============================================================================
// Wrapper: builds the Eigen::Map views the C++ selector constructor expects
// ============================================================================
class PyCTRexSelector {
protected:
    PyCTRexSelector() = default;

    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> X_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXcd>> y_map_;
    std::unique_ptr<tc_bind::tc::CTRexSelector> selector_;

    void makeMaps(Eigen::Ref<Eigen::MatrixXcd> X,
                  Eigen::Ref<Eigen::VectorXcd> y) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXcd>>(
            X.data(), X.rows(), X.cols());
        y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXcd>>(
            y.data(), y.size());
    }

public:
    virtual ~PyCTRexSelector() = default;

    PyCTRexSelector(Eigen::Ref<Eigen::MatrixXcd> X,
                    Eigen::Ref<Eigen::VectorXcd> y,
                    double tFDR,
                    const tc_bind::tc::CTRexControlParameter& ctrl,
                    long seed,
                    bool verbose) {
        makeMaps(X, y);
        selector_ = std::make_unique<tc_bind::tc::CTRexSelector>(
            *X_map_, *y_map_, tFDR, ctrl, seed, verbose);
    }

    tc_bind::tc::SelectionResult select() { return selector_->select(); }
};


inline void bind_trex_core(py::module& m) {
    namespace tc = tc_bind::tc;
    namespace dg = tc_bind::dg;

    // ------------------------------------------------------------------
    // Enums and dummy distribution
    // ------------------------------------------------------------------
    py::enum_<tc::LLoopStrategy>(m, "LLoopStrategy",
            "Strategy of the L-loop (dummy-count calibration).")
        .value("SKIPL", tc::LLoopStrategy::SKIPL,
               "Skip the L-loop: fixed dummies = max_dummy_multiplier * p.")
        .value("STANDARD", tc::LLoopStrategy::STANDARD,
               "Fresh dummies at each L iteration (R reference).")
        .value("HCONCAT", tc::LLoopStrategy::HCONCAT,
               "Horizontally expand the dummy matrices (reuses draws).")
        .export_values();

    py::class_<dg::Distribution> dummy_dist(m, "DummyDistribution",
            "Complex dummy-variable distribution configuration.");
    // NOTE: no export_values() — the values would collide with the static
    // factory methods of the same names on DummyDistribution itself.
    py::enum_<dg::Distribution::Type>(dummy_dist, "Type",
            "Dummy distribution type enumeration.")
        .value("ComplexGaussian", dg::Distribution::Type::ComplexGaussian,
               "Circularly-symmetric complex Gaussian CN(0, 1).")
        .value("ComplexCircularUniform",
               dg::Distribution::Type::ComplexCircularUniform,
               "Unit-modulus uniform phase exp(i U(0, 2 pi)).");
    dummy_dist
        .def(py::init<>())
        .def(py::init<dg::Distribution::Type>(), py::arg("type"))
        .def_static("ComplexGaussian", &dg::Distribution::ComplexGaussian,
                    "CN(0, 1) dummies (R 'Complex Gaussian').")
        .def_static("ComplexCircularUniform",
                    &dg::Distribution::ComplexCircularUniform,
                    "exp(i U(0, 2 pi)) dummies (R 'Complex Circular Uniform').")
        .def("get_type", &dg::Distribution::get_type);

    // ------------------------------------------------------------------
    // Control parameters
    // ------------------------------------------------------------------
    py::class_<tc::CTRexControlParameter>(m, "CTRexControlParameter",
            "Control parameters of the Complex T-Rex selector.")
        .def(py::init<>())
        .def_readwrite("K", &tc::CTRexControlParameter::K,
                       "Number of random experiments (default 20).")
        .def_readwrite("max_dummy_multiplier",
                       &tc::CTRexControlParameter::max_dummy_multiplier,
                       "Maximum dummy multiplier (default 10).")
        .def_readwrite("use_max_T_stop",
                       &tc::CTRexControlParameter::use_max_T_stop,
                       "Cap T_stop at min(num_dummies, ceil(n/2)).")
        .def_readwrite("opt_threshold",
                       &tc::CTRexControlParameter::opt_threshold,
                       "L-loop FDP voting level (default 0.75).")
        .def_readwrite("dummy_distribution",
                       &tc::CTRexControlParameter::dummy_distribution,
                       "Complex dummy distribution.")
        .def_readwrite("lloop_strategy",
                       &tc::CTRexControlParameter::lloop_strategy,
                       "L-loop strategy (default STANDARD).")
        .def_readwrite("parallel_rnd_experiments",
                       &tc::CTRexControlParameter::parallel_rnd_experiments,
                       "Run the K experiments OpenMP-parallel.")
        .def_readwrite("eps", &tc::CTRexControlParameter::eps,
                       "Numerical zero threshold.");

    // ------------------------------------------------------------------
    // SelectionResult
    // ------------------------------------------------------------------
    py::class_<tc::SelectionResult>(m, "SelectionResult",
            "Return value of CTRexSelector.select().")
        .def_readonly("selected_var", &tc::SelectionResult::selected_var,
                      "0/1 selection indicator over the p original variables.")
        .def_readonly("v_thresh", &tc::SelectionResult::v_thresh,
                      "Winning voting threshold.")
        .def_readonly("r_mat", &tc::SelectionResult::R_mat,
                      "Number of selected variables per (T, V) cell.")
        .def_readonly("T_stop", &tc::SelectionResult::T_stop,
                      "Final T_stop reached by the T-loop.")
        .def_readonly("num_dummies", &tc::SelectionResult::num_dummies,
                      "Calibrated number of dummies.")
        .def_readonly("dummy_factor_L", &tc::SelectionResult::dummy_factor_L,
                      "Calibrated dummy factor L (num_dummies / p).")
        .def_readonly("fdp_hat_mat", &tc::SelectionResult::FDP_hat_mat,
                      "Estimated FDP per (T, V) cell.")
        .def_readonly("phi_mat", &tc::SelectionResult::Phi_mat,
                      "Relative occurrences per T (T_stop x p).")
        .def_readonly("phi_prime", &tc::SelectionResult::Phi_prime,
                      "Deflated occurrences at the final T (p).")
        .def_readonly("voting_grid", &tc::SelectionResult::voting_grid,
                      "Voting grid.");

    // ------------------------------------------------------------------
    // Selector
    // ------------------------------------------------------------------
    py::class_<PyCTRexSelector>(m, "CTRexSelector",
            "Complex T-Rex selector: FDR-controlled variable selection for "
            "high-dimensional complex-valued linear regression. X and y are "
            "copied and standardized internally (the caller's buffers are "
            "not modified).")
        .def(py::init<Eigen::Ref<Eigen::MatrixXcd>, Eigen::Ref<Eigen::VectorXcd>,
                      double, const tc_bind::tc::CTRexControlParameter&, long,
                      bool>(),
             py::arg("X"), py::arg("y"), py::arg("tFDR") = 0.1,
             py::arg("ctrl") = tc_bind::tc::CTRexControlParameter(),
             py::arg("seed") = -1, py::arg("verbose") = true,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("select", &PyCTRexSelector::select,
             py::call_guard<py::gil_scoped_release>(),
             "Run the full selection (L-loop, T-loop, voting); returns a "
             "SelectionResult. Releases the GIL so the C++ OpenMP "
             "parallelism can run.");
}

#endif /* CTREX_PYTHON_TREX_CORE_BINDINGS_HPP */
