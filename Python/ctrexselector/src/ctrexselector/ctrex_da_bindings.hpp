// ============================================================================
// ctrex_da_bindings.hpp
// ============================================================================
/**
 * @file ctrex_da_bindings.hpp
 *
 * @brief pybind11 bindings for the dependency-aware Complex T-Rex selector:
 * the method enum, control, CTRexDAResult, and the wrapper.
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTREX_DA_BINDINGS_HPP
#define CTREX_PYTHON_CTREX_DA_BINDINGS_HPP

#include <memory>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "binding_helpers.hpp"
#include "ctrex_core_bindings.hpp"

namespace ct = ctrex::utils::types;

namespace py = pybind11;

// ============================================================================
// Wrapper
// ============================================================================
class PyCTRexDASelector : public PyCTRexSelector {
public:
    using Core = ctrex::ctrex_selector_methods::ad::ctrex_da::CTRexDASelector;
    using Control = ctrex::ctrex_selector_methods::ad::ctrex_da::CTRexDAControl;

    PyCTRexDASelector(Eigen::Ref<ct::MatrixXcd> X,
                      const Eigen::Ref<const ct::VectorXcd>& y,
                      double tFDR,
                      const Control& da_control)
        : PyCTRexSelector(X) {
        selector_ = std::make_unique<Core>(X_map_, ctrex_py::response_map(y), tFDR, da_control);
    }

    /** @brief Returns the C++ selector under its own type, whose getters are bound. */
    const Core& core() const { return static_cast<const Core&>(*selector_); }
};


inline void bind_ctrex_da(py::module& m) {
    namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
    namespace tc = tc_bind::tc;
    using ctrex_py::core_getter;

    m.attr("AUTO_ESTIMATE_CORRELATION") = tc::AUTO_ESTIMATE_CORRELATION;
    m.attr("NO_RHO_THRESH") = da::NO_RHO_THRESH;

    // ------------------------------------------------------------------
    // Enum
    // ------------------------------------------------------------------
    py::enum_<da::DAMethod>(m, "DAMethod",
            "Neighbor-definition method for the dependency-aware deflation.")
        .value("AR1", da::DAMethod::AR1,
               "Windowed deflation over ordered predictors (AR(1) model).")
        .value("BT", da::DAMethod::BT,
               "Binary-tree dendrogram cut over a rho grid (default).")
        .value("NN", da::DAMethod::NN,
               "Nearest-neighbor correlation threshold sweep.")
        .value("PRIOR_GROUPS", da::DAMethod::PRIOR_GROUPS,
               "Constrained sub-clustering within user-supplied groups.")
        .export_values();

    // ------------------------------------------------------------------
    // Control and result
    // ------------------------------------------------------------------
    py::class_<da::CTRexDAControl, tc::CTRexControl> control(m, "CTRexDAControl",
            "Control of the dependency-aware selector: the fields of "
            "CTRexControl and the dependency-aware ones. A fresh control has "
            "solver_params.exch_tie_alpha = 0.25, the tie band of CTOMP. A "
            "caller who replaces solver_params as a whole switches the band "
            "off again.");
    control
        .def_readwrite("da_method", &da::CTRexDAControl::da_method,
                       "Neighbor-definition method (default BT). PRIOR_GROUPS "
                       "replaces it if prior_groups is set.")
        .def_property("corr_coef", ctrex_py::number_getter(&da::CTRexDAControl::corr_coef),
                      ctrex_py::number_setter(&da::CTRexDAControl::corr_coef),
                      "AR1: correlation coefficient of neighboring columns in "
                      "[-1, 1], of which the magnitude counts. "
                      "AUTO_ESTIMATE_CORRELATION (default) requests the "
                      "estimate, the mean modulus of the coherence of "
                      "neighboring columns.")
        .def_property("rho_thresh_da", ctrex_py::number_getter(&da::CTRexDAControl::rho_thresh_da),
                      ctrex_py::number_setter(&da::CTRexDAControl::rho_thresh_da),
                      "Correlation threshold that sets the window of AR1, in "
                      "[0, 1) (default 0.02). The other methods do not read it "
                      "and refuse a value outside [0, 1].")
        .def_readwrite("hc_linkage", &da::CTRexDAControl::hc_linkage,
                       "BT/PRIOR_GROUPS clustering linkage: SINGLE (default), "
                       "COMPLETE, AVERAGE or WPGMA. WARD is refused.")
        .def_property("hc_grid_length", ctrex_py::number_getter(&da::CTRexDAControl::hc_grid_length),
                      ctrex_py::number_setter(&da::CTRexDAControl::hc_grid_length),
                      "Number of rho-grid points, in [2, p] for BT and "
                      "PRIOR_GROUPS and in [1, p] for NN. 0 (default) -> "
                      "min(20, p). One point is refused for BT and "
                      "PRIOR_GROUPS, because a variable without a "
                      "proportional column is then never selected.")
        .def_property("prior_groups", ctrex_py::number_getter(&da::CTRexDAControl::prior_groups),
                      ctrex_py::number_setter(&da::CTRexDAControl::prior_groups),
                      "Prior group labels (L levels x p, non-negative). "
                      "Non-empty forces PRIOR_GROUPS. Hard merge constraints "
                      "for the within-group sub-clustering, not deflation "
                      "neighborhoods. Without a group of two columns nothing "
                      "is selected, and select() warns. Reading the field "
                      "returns a copy, so a change needs an assignment.");
    ctrex_py::def_keyword_init<da::CTRexDAControl>(control, "CTRexDAControl");

    py::class_<da::CTRexDAResult, tc::CTRexResult>(m, "CTRexDAResult",
            "Result of the dependency-aware selection: the fields of "
            "CTRexResult and the dependency-aware ones. mean_FDP_hat and "
            "sd_FDP_hat belong to the deflated estimate of the selected cell.")
        .def_readonly("rho_thresh", &da::CTRexDAResult::rho_thresh,
                      "Correlation threshold of the selected cell of the grid "
                      "(BT, NN and PRIOR_GROUPS). NO_RHO_THRESH (-2) for AR1, "
                      "when no cell meets the target, and before a run.")
        .def_readonly("rho_grid", &da::CTRexDAResult::rho_grid,
                      "Grid of correlation thresholds, ascending (empty for "
                      "AR1).")
        .def_readonly("da_method_used", &da::CTRexDAResult::da_method_used,
                      "Dependency-aware method of the run.")
        .def_readonly("corr_coef_used", &da::CTRexDAResult::corr_coef_used,
                      "Correlation coefficient of AR1, as supplied or "
                      "estimated. 0 for the other methods.")
        .def_readonly("FDP_hat_array_bt", &da::CTRexDAResult::FDP_hat_array_bt,
                      "Per-rho estimated FDP arrays (BT, NN and "
                      "PRIOR_GROUPS).")
        .def_readonly("Phi_array_bt", &da::CTRexDAResult::Phi_array_bt,
                      "Per-rho relative-occurrence arrays (BT, NN and "
                      "PRIOR_GROUPS).")
        .def_readonly("R_array_bt", &da::CTRexDAResult::R_array_bt,
                      "Per-rho selection-count arrays (BT, NN and "
                      "PRIOR_GROUPS).");

    // ------------------------------------------------------------------
    // Selector
    // ------------------------------------------------------------------
    using Wrapper = PyCTRexDASelector;
    using Core = da::CTRexDASelector;

    py::class_<PyCTRexDASelector, PyCTRexSelector>(m, "CTRexDASelector",
            "Dependency-aware Complex T-Rex selector: deflates each "
            "variable's selection frequency by a penalty derived from its "
            "correlated neighbors. NN can exceed a small target on groups of "
            "columns at a correlation of about 0.8 with one active variable "
            "per group and weak signals, with CT-LARS as well as with CT-OMP "
            "(mean FDP 0.18 and 0.21 at a target of 0.1 in complex data, n = "
            "60, p = 150, 100 data sets each).")
        .def(py::init(ctrex_py::strict([](Eigen::Ref<ct::MatrixXcd> X, const ctrex_py::ComplexArray& y,
                                          double tFDR, const da::CTRexDAControl& da_control) {
                 return new PyCTRexDASelector(X, ctrex_py::vector_map(y, "y"), tFDR, da_control);
             })),
             py::arg("X"), py::arg("y"), py::arg("tFDR"),
             py::arg("da_control") = da::CTRexDAControl(),
             py::keep_alive<1, 2>(),
             "Construct the selector on X (n x p) and y (n) at the target FDR "
             "level tFDR in [0, 1]. The control is copied.")
        .def("get_result", core_getter<Wrapper, &Core::get_result>(),
             "The result of the run, as select() returned it and widened by "
             "the dependency-aware fields. Before select() it holds the "
             "defaults.")
        .def("get_da_method_used",
             core_getter<Wrapper, &Core::get_da_method_used>(),
             "Dependency-aware method of the run.")
        .def("get_corr_coef_used",
             core_getter<Wrapper, &Core::get_corr_coef_used>(),
             "Correlation coefficient of AR1 (0 for the other methods).")
        .def("get_rho_grid", core_getter<Wrapper, &Core::get_rho_grid>(),
             "Grid of correlation thresholds (empty for AR1).")
        .def("get_rho_thresh", core_getter<Wrapper, &Core::get_rho_thresh>(),
             "Correlation threshold of the selected cell, or NO_RHO_THRESH "
             "without one.")
        .def("get_FDP_hat_array_bt",
             core_getter<Wrapper, &Core::get_FDP_hat_array_bt>(),
             "FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per "
             "threshold.")
        .def("get_Phi_array_bt",
             core_getter<Wrapper, &Core::get_Phi_array_bt>(),
             "Deflated relative occurrences of BT, NN and PRIOR_GROUPS, one "
             "matrix per threshold.")
        .def("get_R_array_bt", core_getter<Wrapper, &Core::get_R_array_bt>(),
             "Numbers of selected variables of BT, NN and PRIOR_GROUPS, one "
             "matrix per threshold.");
}

#endif /* CTREX_PYTHON_CTREX_DA_BINDINGS_HPP */
