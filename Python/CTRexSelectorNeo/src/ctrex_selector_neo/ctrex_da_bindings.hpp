// ============================================================================
// ctrex_da_bindings.hpp
// ============================================================================
/**
 * @file ctrex_da_bindings.hpp
 *
 * @brief pybind11 bindings for the dependency-aware Complex T-Rex selector:
 * enums, control parameters, DASelectionResult, and the wrapper.
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTREX_DA_BINDINGS_HPP
#define CTREX_PYTHON_CTREX_DA_BINDINGS_HPP

#include <memory>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_selector_methods/ctrex_da/ctrex_da.hpp>

#include "ctrex_core_bindings.hpp"

namespace py = pybind11;

// ============================================================================
// Wrapper: merges the separate ctrex_control into the nested ctrex_ctrl field
// ============================================================================
class PyCTRexDASelector : public PyCTRexSelector {
public:
    PyCTRexDASelector(
        Eigen::Ref<Eigen::MatrixXcd> X,
        Eigen::Ref<Eigen::VectorXcd> y,
        double tFDR,
        const ctrex::ctrex_selector_methods::ctrex_da::CTRexDAControlParameter&
            da_control,
        const tc_bind::tc::CTRexControlParameter& ctrex_control,
        long seed,
        bool verbose) {
        makeMaps(X, y);
        auto da_ctrl = da_control;
        da_ctrl.ctrex_ctrl = ctrex_control;
        selector_ = std::make_unique<
            ctrex::ctrex_selector_methods::ctrex_da::CTRexDASelector>(
            *X_map_, *y_map_, tFDR, da_ctrl, seed, verbose);
    }

    const ctrex::ctrex_selector_methods::ctrex_da::DASelectionResult&
    getDAResult() const {
        return static_cast<
                   const ctrex::ctrex_selector_methods::ctrex_da::CTRexDASelector*>(
                   selector_.get())
            ->getDAResult();
    }
};


inline void bind_ctrex_da(py::module& m) {
    namespace da = ctrex::ctrex_selector_methods::ctrex_da;
    namespace tc = tc_bind::tc;

    // ------------------------------------------------------------------
    // Enums
    // ------------------------------------------------------------------
    py::enum_<da::DAMethod>(m, "DAMethod",
            "Neighbor-definition method for the dependency-aware deflation.")
        .value("AR1", da::DAMethod::AR1,
               "Windowed deflation over ordered predictors (AR(1) model).")
        .value("EQUI", da::DAMethod::EQUI,
               "Global equicorrelation (all-vs-all).")
        .value("BT", da::DAMethod::BT,
               "Binary-tree dendrogram cut over a rho grid.")
        .value("NN", da::DAMethod::NN,
               "Nearest-neighbor correlation threshold sweep.")
        .value("PRIOR_GROUPS", da::DAMethod::PRIOR_GROUPS,
               "User-supplied group labels per hierarchy level.")
        .export_values();

    py::enum_<da::BTSelectionMode>(m, "BTSelectionMode",
            "Cell-selection policy for BT-style 3-D selection.")
        .value("FeasibleOnly", da::BTSelectionMode::FeasibleOnly,
               "FDR-safe: winners restricted to FDP-feasible cells (default).")
        .value("RFaithful", da::BTSelectionMode::RFaithful,
               "Reproduces the R reference whole-array scan.")
        .export_values();

    // ------------------------------------------------------------------
    // Control parameters
    // ------------------------------------------------------------------
    py::class_<da::CTRexDAControlParameter>(m, "CTRexDAControlParameter",
            "Control parameters of the dependency-aware selector (the "
            "nested base control is supplied separately at construction).")
        .def(py::init<>())
        .def_readwrite("method", &da::CTRexDAControlParameter::method,
                       "Neighbor-definition method (default BT; ignored if "
                       "prior_groups is set).")
        .def_readwrite("cor_coef", &da::CTRexDAControlParameter::cor_coef,
                       "AR1/EQUI correlation; -2.0 = auto-estimate.")
        .def_readwrite("rho_thr_DA", &da::CTRexDAControlParameter::rho_thr_DA,
                       "Skip threshold (EQUI) / AR1 window input.")
        .def_readwrite("hc_linkage", &da::CTRexDAControlParameter::hc_linkage,
                       "BT clustering linkage (default Single).")
        .def_readwrite("hc_grid_length",
                       &da::CTRexDAControlParameter::hc_grid_length,
                       "Rho-grid points for BT/NN (0 -> min(20, p)).")
        .def_readwrite("prior_groups",
                       &da::CTRexDAControlParameter::prior_groups,
                       "Prior group labels (L levels x p); non-empty forces "
                       "PRIOR_GROUPS.")
        .def_readwrite("rho_grid_labels",
                       &da::CTRexDAControlParameter::rho_grid_labels,
                       "Optional semantic rho labels per prior-group level.")
        .def_readwrite("bt_selection_mode",
                       &da::CTRexDAControlParameter::bt_selection_mode,
                       "BT cell-selection policy (default FeasibleOnly).");

    // ------------------------------------------------------------------
    // DASelectionResult (inherits the base SelectionResult in Python too)
    // ------------------------------------------------------------------
    py::class_<da::DASelectionResult, tc::SelectionResult>(m,
            "DASelectionResult",
            "Dependency-aware selection result (widens SelectionResult).")
        .def_readonly("rho_thresh", &da::DASelectionResult::rho_thresh,
                      "Winning rho threshold (correlation coefficient for "
                      "AR1/EQUI).")
        .def_readonly("rho_grid", &da::DASelectionResult::rho_grid,
                      "Rho calibration grid (empty for AR1/EQUI).")
        .def_readonly("method", &da::DASelectionResult::method,
                      "Neighbor-definition method used.")
        .def_readonly("cor_coef", &da::DASelectionResult::cor_coef,
                      "Correlation coefficient used (AR1/EQUI).")
        .def_readonly("fdp_hat_array_bt",
                      &da::DASelectionResult::FDP_hat_array_BT,
                      "Per-rho estimated FDP arrays (BT-style only).")
        .def_readonly("phi_array_bt", &da::DASelectionResult::Phi_array_BT,
                      "Per-rho relative-occurrence arrays (BT-style only).")
        .def_readonly("r_array_bt", &da::DASelectionResult::R_array_BT,
                      "Per-rho selection-count arrays (BT-style only).");

    // ------------------------------------------------------------------
    // Selector
    // ------------------------------------------------------------------
    py::class_<PyCTRexDASelector, PyCTRexSelector>(m, "CTRexDASelector",
            "Dependency-aware Complex T-Rex selector: deflates each "
            "variable's selection frequency by a penalty derived from its "
            "correlated neighbors.")
        .def(py::init<Eigen::Ref<Eigen::MatrixXcd>, Eigen::Ref<Eigen::VectorXcd>,
                      double, const da::CTRexDAControlParameter&,
                      const tc::CTRexControlParameter&, long, bool>(),
             py::arg("X"), py::arg("y"), py::arg("tFDR") = 0.1,
             py::arg("da_control") = da::CTRexDAControlParameter(),
             py::arg("ctrex_control") = tc_bind::tc::CTRexControlParameter(),
             py::arg("seed") = -1, py::arg("verbose") = true,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("getDAResult", &PyCTRexDASelector::getDAResult,
             py::return_value_policy::copy,
             "Dependency-aware selection result (valid after select()).");
}

#endif /* CTREX_PYTHON_CTREX_DA_BINDINGS_HPP */
