// ============================================================================
// ctrex_gvs_bindings.hpp
// ============================================================================
/**
 * @file ctrex_gvs_bindings.hpp
 *
 * @brief pybind11 bindings for the GVS (grouped variable selection) Complex
 * T-Rex selector: enums, control, CTRexGVSResult, and the wrapper.
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP
#define CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP

#include <memory>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>

#include "binding_helpers.hpp"
#include "ctrex_core_bindings.hpp"

namespace py = pybind11;

// ============================================================================
// Wrapper
// ============================================================================
class PyCTRexGVSSelector : public PyCTRexSelector {
public:
    using Core = ctrex::ctrex_selector_methods::ad::ctrex_gvs::CTRexGVSSelector;
    using Control = ctrex::ctrex_selector_methods::ad::ctrex_gvs::CTRexGVSControl;

    PyCTRexGVSSelector(Eigen::Ref<Eigen::MatrixXcd> X,
                       const Eigen::Ref<const Eigen::VectorXcd>& y,
                       double tFDR,
                       const Control& gvs_control)
        : PyCTRexSelector(X) {
        selector_ = std::make_unique<Core>(X_map_, ctrex_py::response_map(y), tFDR, gvs_control);
    }

    /** @brief Returns the C++ selector under its own type, whose getters are bound. */
    const Core& core() const { return static_cast<const Core&>(*selector_); }
};


inline void bind_ctrex_gvs(py::module& m) {
    namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
    namespace tc = tc_bind::tc;
    namespace ml_ms = ctrex::cml_methods::model_selection;
    using ctrex_py::core_getter;

    // ------------------------------------------------------------------
    // Enums
    // ------------------------------------------------------------------
    py::enum_<tg::GVSType>(m, "GVSType",
            "GVS penalty flavor. CTRexGVSControl.solver_type names the solver "
            "of the track.")
        .value("EN", tg::GVSType::EN,
               "Complex Elastic Net, ridge penalty in CTENET (default) or in "
               "its cross-check CTENET_AUG.")
        .value("IEN", tg::GVSType::IEN,
               "Complex Informed Elastic Net, group penalty in CTIENET "
               "(default) or in its cross-check CTIENET_AUG.")
        .export_values();

    py::enum_<tg::GVSLambda2Method>(m, "GVSLambda2Method",
            "Rule for lambda2 where the control gives no value (lambda2 < 0). "
            "The CV_*_IEN_CCD rules read the group structure and need "
            "gvs_type = IEN.")
        .value("CV_1SE_CCD", tg::GVSLambda2Method::CV_1SE_CCD,
               "Ridge CV lambda.1se over the scale of the response (made for "
               "the EN track).")
        .value("CV_1SE_IEN_CCD", tg::GVSLambda2Method::CV_1SE_IEN_CCD,
               "IEN-geometry 2D CCD CV lambda.1se, solver scale (IEN only).")
        .value("CV_MIN_IEN_CCD", tg::GVSLambda2Method::CV_MIN_IEN_CCD,
               "IEN-geometry 2D CCD CV lambda.min, solver scale (IEN only).")
        .value("AUTO", tg::GVSLambda2Method::AUTO,
               "Track default: EN -> the fixed "
               "CTRexGVSSelector.default_lambda2_en, IEN -> CV_1SE_IEN_CCD.")
        .export_values();

    // The enums LinkageMethod and SVDMethod of the control are bound in ml_methods.

    // ------------------------------------------------------------------
    // Control and result
    // ------------------------------------------------------------------
    py::class_<tg::CTRexGVSControl, tc::CTRexControl> control(m, "CTRexGVSControl",
            "Control of T-Rex+GVS: the fields of CTRexControl and the GVS "
            "ones. solver_type names the solver: CTENET (default) or "
            "CTENET_AUG with EN, CTIENET (which the default CTENET stands "
            "for) or CTIENET_AUG with IEN. Any other solver is refused.");
    control
        .def_readwrite("gvs_type", &tg::CTRexGVSControl::gvs_type,
                       "Penalty flavor (default EN).")
        .def_readwrite("prior_groups", &tg::CTRexGVSControl::prior_groups,
                       "Optional prior cluster assignment (length p, ids from "
                       "0 to M - 1 without gaps). Empty (default) = "
                       "auto-clustering (HAC). Reading the field returns a "
                       "copy, so a change needs an assignment.")
        .def_readwrite("group_labels", &tg::CTRexGVSControl::group_labels,
                       "Optional names of the groups of prior_groups, one per "
                       "group. Refused without prior_groups.")
        .def_readwrite("hc_linkage", &tg::CTRexGVSControl::hc_linkage,
                       "Clustering linkage (default SINGLE).")
        .def_readwrite("corr_max", &tg::CTRexGVSControl::corr_max,
                       "Correlation threshold in (0, 1): the tree is cut at "
                       "height 1 - corr_max (default 0.5).")
        .def_readwrite("lambda2", &tg::CTRexGVSControl::lambda2,
                       "L2 penalty, finite. Negative (default -1) = the "
                       "default of the track by lambda2_method. A value >= 0 "
                       "is read in the working column scale of scaling_mode, "
                       "and 0 switches the grouping effect of the solver off.")
        .def_readwrite("lambda2_method", &tg::CTRexGVSControl::lambda2_method,
                       "Rule read when lambda2 < 0 (default AUTO). A "
                       "CV_*_IEN_CCD rule with gvs_type = EN is refused at "
                       "construction.")
        .def_readwrite("cv_epsilon", &tg::CTRexGVSControl::cv_epsilon,
                       "Grid ratio of CV_1SE_CCD (default 1e-3).")
        .def_readwrite("cv_n_lambda", &tg::CTRexGVSControl::cv_n_lambda,
                       "Grid size of CV_1SE_CCD (default 100).")
        .def_readwrite("cv_n_folds", &tg::CTRexGVSControl::cv_n_folds,
                       "Folds of every lambda2 rule, in [2, n] (default 10).")
        .def_readwrite("cv_n_lambda2", &tg::CTRexGVSControl::cv_n_lambda2,
                       "CV_*_IEN_CCD only: lambda2 grid size of the 2D scan "
                       "(default 100).")
        .def_readwrite("cv_n_lambda1", &tg::CTRexGVSControl::cv_n_lambda1,
                       "CV_*_IEN_CCD only: nuisance lambda_1 path length "
                       "(default 40, profiled out).")
        .def_readwrite("cv_seed", &tg::CTRexGVSControl::cv_seed,
                       "Seed for the CV fold permutation. Negative (default "
                       "-1) = derived from the selector seed.")
        .def_readwrite("svd_method", &tg::CTRexGVSControl::svd_method,
                       "Algorithm of the SVD behind the factor of a MATCHED "
                       "cluster with fewer than n / 2 members (default "
                       "JACOBI). DIVIDE_AND_CONQUER is faster from about 20 "
                       "members on. COMPLEX_GAUSSIAN does not read the field.");
    ctrex_py::def_keyword_init<tg::CTRexGVSControl>(control, "CTRexGVSControl");

    py::class_<ml_ms::Lambda2CVDiagnostics>(m, "Lambda2CVDiagnostics",
            "What a lambda2 CV tuner did.")
        .def_readonly("ran", &ml_ms::Lambda2CVDiagnostics::ran,
                      "A CV tuner ran (False: lambda2 came from the caller or "
                      "is a fixed default).")
        .def_readonly("seconds", &ml_ms::Lambda2CVDiagnostics::seconds,
                      "Wall-clock seconds spent resolving lambda2.")
        .def_readonly("num_profile_at_edge",
                      &ml_ms::Lambda2CVDiagnostics::num_profile_at_edge,
                      "Number of lambda2 values whose profiled lambda_1 "
                      "optimum landed on a truncation edge (0 = healthy).")
        .def_readonly("support_cap", &ml_ms::Lambda2CVDiagnostics::support_cap,
                      "Support cap (glmnet dfmax) applied, or -1 when "
                      "disabled.")
        .def_readonly("low_dimensional",
                      &ml_ms::Lambda2CVDiagnostics::low_dimensional,
                      "p <= support_cap, or no cap: the cap cannot bind.");

    py::class_<tg::CTRexGVSResult, tc::CTRexResult>(m, "CTRexGVSResult",
            "Result of the GVS Complex T-Rex selection: the fields of "
            "CTRexResult and the grouping and lambda2 of the run.")
        .def_readonly("lambda2_used", &tg::CTRexGVSResult::lambda2_used,
                      "lambda2 of the run: the supplied value, the fixed "
                      "default of the EN track, or the pick of the rule "
                      "lambda2_method. -1 before a run.")
        .def_readonly("lambda2_cv_diagnostics",
                      &tg::CTRexGVSResult::lambda2_cv_diagnostics,
                      "What the lambda2 tuner did to arrive at lambda2_used.")
        .def_readonly("gvs_type", &tg::CTRexGVSResult::gvs_type,
                      "Penalty of the grouped selection that was applied.")
        .def_readonly("num_groups", &tg::CTRexGVSResult::num_groups,
                      "Number of groups M, supplied or found by the "
                      "clustering.")
        .def_readonly("hc_linkage_used", &tg::CTRexGVSResult::hc_linkage_used,
                      "Origin of the groups: 'prior' when they were supplied, "
                      "else the linkage: 'single', 'complete', 'average' or "
                      "'ward.D2'.")
        .def_readonly("assigned_groups", &tg::CTRexGVSResult::assigned_groups,
                      "0-based group id per variable (length p).")
        .def_readonly("group_labels", &tg::CTRexGVSResult::group_labels,
                      "Names of the groups, as supplied (empty when none "
                      "were).");

    // ------------------------------------------------------------------
    // Selector
    // ------------------------------------------------------------------
    using Wrapper = PyCTRexGVSSelector;
    using Core = tg::CTRexGVSSelector;

    py::class_<PyCTRexGVSSelector, PyCTRexSelector>(m, "CTRexGVSSelector",
            "Complex T-Rex selector with grouped variable selection "
            "(coherence clustering or prior groups, cluster dummies, and the "
            "EN or IEN penalty in the solver).")
        .def(py::init<Eigen::Ref<Eigen::MatrixXcd>,
                      const Eigen::Ref<const Eigen::VectorXcd>&, double,
                      const tg::CTRexGVSControl&>(),
             py::arg("X"), py::arg("y"), py::arg("tFDR"),
             py::arg("gvs_control") = tg::CTRexGVSControl(),
             py::keep_alive<1, 2>(),
             "Construct the selector on X (n x p) and y (n) at the target FDR "
             "level tFDR in [0, 1]. The control is copied.")
        .def_readonly_static("default_lambda2_en", &Core::default_lambda2_en,
                             "lambda2 of the EN track where the control gives "
                             "no value and no rule, for columns of norm 1.")
        .def("get_result", core_getter<Wrapper, &Core::get_result>(),
             "The result of the run, as select() returned it and widened by "
             "the GVS fields. Before select() it holds the defaults.")
        .def("get_gvs_type", core_getter<Wrapper, &Core::get_gvs_type>(),
             "Penalty of the grouped selection that was applied.")
        .def("get_lambda2_used",
             core_getter<Wrapper, &Core::get_lambda2_used>(),
             "lambda2 of the run (-1 before a run).")
        .def("get_num_groups", core_getter<Wrapper, &Core::get_num_groups>(),
             "Number of groups M.")
        .def("get_hc_linkage_used",
             core_getter<Wrapper, &Core::get_hc_linkage_used>(),
             "Origin of the groups: 'prior' or the name of the linkage.")
        .def("get_assigned_groups",
             core_getter<Wrapper, &Core::get_assigned_groups>(),
             "0-based group id per variable.")
        .def("get_group_labels",
             core_getter<Wrapper, &Core::get_group_labels>(),
             "Names of the groups, as supplied.")
        .def("get_lambda2_cv_diagnostics",
             core_getter<Wrapper, &Core::get_lambda2_cv_diagnostics>(),
             "Health record of the lambda2 CV tuner run. The structural "
             "fields are filled by the CV_*_IEN_CCD rules only.");
}

#endif /* CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP */
