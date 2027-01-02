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
#include <cutils/types/ctrex_types.hpp>

#include "binding_helpers.hpp"
#include "ctrex_core_bindings.hpp"

namespace ct = ctrex::utils::types;

namespace py = pybind11;

// ============================================================================
// Wrapper
// ============================================================================
class PyCTRexGVSSelector : public PyCTRexSelector {
public:
    using Core = ctrex::ctrex_selector_methods::ad::ctrex_gvs::CTRexGVSSelector;
    using Control = ctrex::ctrex_selector_methods::ad::ctrex_gvs::CTRexGVSControl;

    PyCTRexGVSSelector(Eigen::Ref<ct::MatrixXcd> X,
                       const Eigen::Ref<const ct::VectorXcd>& y,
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
    namespace ms = ctrex::ml_methods::model_selection;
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
            "Every rule returns lambda2 for columns of norm 1, and it fits an "
            "intercept exactly when center is set. The CV_*_IEN_CCD rules read "
            "the groups and need gvs_type = IEN. They cross-validate the "
            "informed elastic-net criterion by coordinate descent, over a grid "
            "of lambda2 and with the best lambda1 for each value. Their picks "
            "follow the units of y.")
        .value("CV_1SE_CCD", tg::GVSLambda2Method::CV_1SE_CCD,
               "One-standard-error value of a ridge regression of the response "
               "on X (made for the EN track). The response is divided by its "
               "root mean square first, so the rule does not depend on the "
               "units of y.")
        .value("CV_1SE_IEN_CCD", tg::GVSLambda2Method::CV_1SE_IEN_CCD,
               "One-standard-error value of the informed elastic net (IEN "
               "only).")
        .value("CV_MIN_IEN_CCD", tg::GVSLambda2Method::CV_MIN_IEN_CCD,
               "Value of the smallest error of the informed elastic net (IEN "
               "only).")
        .value("AUTO", tg::GVSLambda2Method::AUTO,
               "No rule: the fixed CTRexGVSSelector.default_lambda2 on both "
               "tracks (default).")
        .export_values();

    // LinkageMethod of the control is bound in ml_methods.clustering, and SVDMethod in ml_methods.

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
        .def_property("prior_groups", ctrex_py::number_getter(&tg::CTRexGVSControl::prior_groups),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::prior_groups),
                      "Optional prior cluster assignment (length p, ids from "
                      "0 to M - 1 without gaps). Empty (default) = "
                      "auto-clustering (HAC). Reading the field returns a "
                      "copy, so a change needs an assignment.")
        .def_readwrite("group_labels", &tg::CTRexGVSControl::group_labels,
                       "Optional names of the groups of prior_groups, one per "
                       "group. Refused without prior_groups.")
        .def_readwrite("hc_linkage", &tg::CTRexGVSControl::hc_linkage,
                       "Clustering linkage: SINGLE (default), COMPLETE, "
                       "AVERAGE or WPGMA. WARD is refused at construction, "
                       "also beside prior_groups, because its merge heights "
                       "are no coherence distances.")
        .def_property("corr_max", ctrex_py::number_getter(&tg::CTRexGVSControl::corr_max),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::corr_max),
                      "Correlation threshold in (0, 1): the tree is cut at "
                      "height 1 - corr_max (default 0.5).")
        .def_property("lambda2", ctrex_py::number_getter(&tg::CTRexGVSControl::lambda2),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::lambda2),
                      "L2 penalty, stated for columns of norm 1, as the "
                      "default and the pick of a rule are. The selector "
                      "applies it times 1 under L2, times n - 1 under ZSCORE, "
                      "and as it is under NONE. A value that is not finite, "
                      "also after this product, is refused at construction. "
                      "Negative (default -1) = the choice of lambda2_method. "
                      "0 switches the grouping effect of the solver off.")
        .def_readwrite("lambda2_method", &tg::CTRexGVSControl::lambda2_method,
                       "Read when lambda2 < 0. AUTO (default) stands for the "
                       "fixed CTRexGVSSelector.default_lambda2 on both tracks, "
                       "and every other value names a cross-validation rule. A "
                       "CV_*_IEN_CCD rule with gvs_type = EN is refused at "
                       "construction.")
        .def_property("cv_lambda_min_ratio", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_lambda_min_ratio),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_lambda_min_ratio),
                      "Grid ratio of CV_1SE_CCD, its smallest lambda over its "
                      "largest one (default 1e-3). A value outside (0, 1) is "
                      "refused at construction when this rule runs.")
        .def_property("cv_n_lambda", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_n_lambda),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_n_lambda),
                      "Grid size of CV_1SE_CCD, at least 2 (default 100).")
        .def_property("cv_n_folds", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_n_folds),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_n_folds),
                      "Folds of every lambda2 rule, in [2, n] (default 10). "
                      "The smallest training fold needs 2 rows, so 2 folds "
                      "need n >= 4.")
        .def_property("cv_n_lambda2", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_n_lambda2),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_n_lambda2),
                      "CV_*_IEN_CCD only: lambda2 grid size of the 2D scan, "
                      "at least 2 (default 100).")
        .def_property("cv_n_lambda1", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_n_lambda1),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_n_lambda1),
                      "CV_*_IEN_CCD only: nuisance lambda_1 path length, at "
                      "least 2 (default 40, profiled out).")
        .def_property("cv_dfmax_ratio", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_dfmax_ratio),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_dfmax_ratio),
                      "CV_*_IEN_CCD only: support cap of the lambda_1 paths "
                      "as a share of the rows of the smallest training fold, "
                      "finite (default 0.8). A path ends at its first point "
                      "with more nonzero coefficients. A value <= 0 switches "
                      "the cap off, and a larger one takes longer.")
        .def_property("cv_seed", ctrex_py::number_getter(&tg::CTRexGVSControl::cv_seed),
                      ctrex_py::number_setter(&tg::CTRexGVSControl::cv_seed),
                      "Seed for the CV fold permutation. Negative (default "
                      "-1) = derived from the selector seed. A rule reads only "
                      "the low 32 bits of either seed, so 5 and 5 + 2**32 give "
                      "the same folds.")
        .def_readwrite("svd_method", &tg::CTRexGVSControl::svd_method,
                       "Algorithm of the SVD behind the factor of a MATCHED "
                       "cluster with fewer than n / 2 members (default "
                       "JACOBI). DIVIDE_AND_CONQUER is faster from about 20 "
                       "members on. COMPLEX_GAUSSIAN does not read the field.");
    ctrex_py::def_keyword_init<tg::CTRexGVSControl>(control, "CTRexGVSControl");

    py::class_<ms::Lambda2CVDiagnostics>(m, "Lambda2CVDiagnostics",
            "What a lambda2 CV tuner did.")
        .def_readonly("ran", &ms::Lambda2CVDiagnostics::ran,
                      "A CV tuner ran (False: lambda2 came from the caller or "
                      "is a fixed default).")
        .def_readonly("seconds", &ms::Lambda2CVDiagnostics::seconds,
                      "Wall-clock seconds spent resolving lambda2.")
        .def_readonly("grid_index", &ms::Lambda2CVDiagnostics::grid_index,
                      "0-based index of the returned lambda2 on the grid of "
                      "the tuner, which descends for CV_1SE_CCD and ascends "
                      "for the CV_*_IEN_CCD rules. 0 beside a grid_size of 0 "
                      "when no tuner ran.")
        .def_readonly("grid_size", &ms::Lambda2CVDiagnostics::grid_size,
                      "Number of lambda2 values on the grid of the tuner (0: "
                      "no tuner ran).")
        .def_readonly("at_grid_edge",
                      &ms::Lambda2CVDiagnostics::at_grid_edge,
                      "The returned lambda2 is the first or the last value of "
                      "the grid, so it is an edge of the search and no optimum "
                      "of the cross-validation. The last value of a grid that "
                      "CV_1SE_CCD cut short does not count.")
        .def_readonly("num_nonconverged",
                      &ms::Lambda2CVDiagnostics::num_nonconverged,
                      "Number of fits of the cross-validation that stopped at "
                      "the limit of the sweeps without convergence (0 = "
                      "healthy).")
        .def_readonly("num_profile_at_edge",
                      &ms::Lambda2CVDiagnostics::num_profile_at_edge,
                      "Number of lambda2 values whose profiled lambda_1 "
                      "optimum landed on a truncation edge (0 = healthy).")
        .def_readonly("profile_at_edge",
                      &ms::Lambda2CVDiagnostics::profile_at_edge,
                      "The profiled lambda_1 optimum of the returned lambda2 "
                      "is the last fitted point of its lambda_1 path.")
        .def_readonly("profile_at_support_cap",
                      &ms::Lambda2CVDiagnostics::profile_at_support_cap,
                      "profile_at_edge, and the support cap ended that path. "
                      "A larger cv_dfmax_ratio moves this edge.")
        .def_readonly("support_cap", &ms::Lambda2CVDiagnostics::support_cap,
                      "Support cap (glmnet dfmax) applied, or -1 when "
                      "disabled.")
        .def_readonly("dfmax_ratio", &ms::Lambda2CVDiagnostics::dfmax_ratio,
                      "The cv_dfmax_ratio behind support_cap. 0 when no "
                      "CV_*_IEN_CCD rule ran.")
        .def_readonly("low_dimensional",
                      &ms::Lambda2CVDiagnostics::low_dimensional,
                      "p <= support_cap, or no cap: the cap cannot bind.");

    py::class_<tg::CTRexGVSResult, tc::CTRexResult>(m, "CTRexGVSResult",
            "Result of the GVS Complex T-Rex selection: the fields of "
            "CTRexResult and the grouping and lambda2 of the run.")
        .def_readonly("lambda2_used", &tg::CTRexGVSResult::lambda2_used,
                      "lambda2 of the run: the supplied value, the fixed "
                      "default, or the pick of the rule lambda2_method, for "
                      "columns of norm 1 in every scaling mode. -1 before a "
                      "run.")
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
                      "'wpgma'.")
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
        .def(py::init(ctrex_py::strict([](Eigen::Ref<ct::MatrixXcd> X, const ctrex_py::ComplexArray& y,
                                          double tFDR, const tg::CTRexGVSControl& gvs_control) {
                 return new PyCTRexGVSSelector(X, ctrex_py::vector_map(y, "y"), tFDR, gvs_control);
             })),
             py::arg("X"), py::arg("y"), py::arg("tFDR"),
             py::arg("gvs_control") = tg::CTRexGVSControl(),
             py::keep_alive<1, 2>(),
             "Construct the selector on X (n x p) and y (n) at the target FDR "
             "level tFDR in [0, 1]. The control is copied.")
        .def_readonly_static("default_lambda2", &Core::default_lambda2,
                             "lambda2 where the control gives no value and no "
                             "rule, on both tracks and for columns of norm 1.")
        .def("get_result", core_getter<Wrapper, &Core::get_result>(),
             "The result of the run, as select() returned it and widened by "
             "the GVS fields. Before select() it holds the defaults.")
        .def("get_gvs_type", core_getter<Wrapper, &Core::get_gvs_type>(),
             "Penalty of the grouped selection that was applied.")
        .def("get_lambda2_used",
             core_getter<Wrapper, &Core::get_lambda2_used>(),
             "lambda2 of the run, for columns of norm 1 (-1 before a run).")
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
             "Health record of the lambda2 CV tuner run. Every rule fills "
             "ran, seconds, grid_index, grid_size, at_grid_edge and "
             "num_nonconverged, and the CV_*_IEN_CCD rules alone fill the "
             "other fields.");
}

#endif /* CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP */
