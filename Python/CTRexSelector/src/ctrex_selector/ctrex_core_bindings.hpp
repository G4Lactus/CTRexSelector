// ============================================================================
// ctrex_core_bindings.hpp
// ============================================================================
/**
 * @file ctrex_core_bindings.hpp
 *
 * @brief pybind11 bindings for the base Complex T-Rex selector: enums,
 * control, CTRexResult, and the CTRexSelector wrapper.
 *
 * @details The C++ CTRexSelector operates on the NumPy buffer ZERO-COPY
 * through an Eigen::Map: X is normalized in place at construction and
 * restored at the end of select(), by restore(), or when the selector is
 * destroyed. The keep_alive policy pins the NumPy array of X for the
 * selector's lifetime so the restore always has a live buffer to write to.
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTREX_CORE_BINDINGS_HPP
#define CTREX_PYTHON_CTREX_CORE_BINDINGS_HPP

#include <memory>
#include <utility>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>

#include "binding_helpers.hpp"

namespace py = pybind11;

namespace tc_bind {
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace dg = ctrex::cutils::datageneration::dummygen;

/** @brief The control argument of the plain selector: a CTRexControl and no derived control. The C++ constructor
 *  refuses a derived one when the program compiles, because its own fields would be dropped. */
struct PlainControl {
    tc::CTRexControl value;
};
}  // namespace tc_bind

namespace pybind11::detail {

/** @brief Loads a PlainControl from an object of the class CTRexControl. A derived control raises TypeError. */
template <>
struct type_caster<tc_bind::PlainControl> {
    using ControlCaster = make_caster<tc_bind::tc::CTRexControl>;
    PYBIND11_TYPE_CASTER(tc_bind::PlainControl, ControlCaster::name);

    bool load(handle src, bool convert) {
        ControlCaster control;
        if (src.is_none() || !control.load(src, convert)) { return false; }
        if (!type::handle_of(src).is(type::of<tc_bind::tc::CTRexControl>())) {
            throw type_error("CTRexSelector takes a CTRexControl. A derived control, such as CTRexGVSControl, belongs "
                             "to its own selector, such as CTRexGVSSelector. Got: " +
                             std::string(str(type::handle_of(src).attr("__name__"))) + ".");
        }
        value.value = cast_op<const tc_bind::tc::CTRexControl&>(control);
        return true;
    }
};

}  // namespace pybind11::detail

// ============================================================================
// Wrapper: holds the Eigen::Map view that the C++ selector points to
// ============================================================================
class PyCTRexSelector {
protected:
    explicit PyCTRexSelector(Eigen::Ref<Eigen::MatrixXcd> X) : X_map_(ctrex_py::design_map(X)) {}

    Eigen::Map<Eigen::MatrixXcd> X_map_;
    std::unique_ptr<tc_bind::tc::CTRexSelector> selector_;

public:
    virtual ~PyCTRexSelector() = default;

    PyCTRexSelector(const PyCTRexSelector&) = delete;
    PyCTRexSelector& operator=(const PyCTRexSelector&) = delete;

    PyCTRexSelector(Eigen::Ref<Eigen::MatrixXcd> X,
                    const Eigen::Ref<const Eigen::VectorXcd>& y,
                    double tFDR,
                    const tc_bind::PlainControl& ctrex_control)
        : PyCTRexSelector(X) {
        selector_ = std::make_unique<tc_bind::tc::CTRexSelector>(
            X_map_, ctrex_py::response_map(y), tFDR, ctrex_control.value);
    }

    tc_bind::tc::CTRexResult select() { return selector_->select(); }

    void restore() { selector_->restore(); }

    /** @brief Returns the C++ selector, whose getters are bound. */
    const tc_bind::tc::CTRexSelector& core() const { return *selector_; }
};


inline void bind_ctrex_core(py::module& m) {
    namespace tc = tc_bind::tc;
    namespace dg = tc_bind::dg;
    using ctrex_py::core_getter;

    // ------------------------------------------------------------------
    // Enums and dummy distribution
    // ------------------------------------------------------------------
    py::enum_<tc::dn::ScalingMode>(m, "ScalingMode",
            "Column scaling convention applied to X (in place) and to the "
            "dummy blocks, after the optional centering.")
        .value("L2", tc::dn::ScalingMode::L2,
               "Divide each column by its L2 norm (default).")
        .value("ZSCORE", tc::dn::ScalingMode::ZSCORE,
               "Divide each column by its L2 norm over sqrt(n - 1), the "
               "sample SD of a centered column.")
        .value("NONE", tc::dn::ScalingMode::NONE,
               "Leave the design columns untouched (user-managed scaling). "
               "Contract: the design should be unit-L2-commensurate, because "
               "the dummy blocks follow the unit-L2 standard. A warning "
               "is given when column norms stray far from 1 (z-scored data "
               "should use ZSCORE instead).")
        .export_values();

    py::enum_<tc::LLoopStrategy>(m, "LLoopStrategy",
            "Strategy of the L-loop (dummy-count calibration).")
        .value("SKIPL", tc::LLoopStrategy::SKIPL,
               "Skip the L-loop: fixed dummies = max_dummy_multiplier * p.")
        .value("STANDARD", tc::LLoopStrategy::STANDARD,
               "Fresh dummies at each L iteration (default, R reference).")
        .value("HCONCAT", tc::LLoopStrategy::HCONCAT,
               "Horizontally expand the dummy matrices (reuses earlier draws).")
        .export_values();

    py::class_<dg::DummyDistribution> dummy_dist(m, "DummyDistribution",
            "The kind of the dummies that a selector draws (default MATCHED).");
    // The values stay in DummyDistribution.Type: a selector takes a DummyDistribution and not its type.
    py::enum_<dg::DummyDistribution::Type>(dummy_dist, "Type",
            "Dummy distribution type enumeration.")
        .value("MATCHED", dg::DummyDistribution::Type::MATCHED,
               "Each dummy holds the circularity quotient of a column of X "
               "exactly and is random otherwise. In T-Rex+GVS a Gaussian draw "
               "with the covariance and the pseudo-covariance of the cluster.")
        .value("COMPLEX_GAUSSIAN",
               dg::DummyDistribution::Type::COMPLEX_GAUSSIAN,
               "Proper (circularly-symmetric) complex Gaussian CN(0, 1), "
               "whatever X is. In T-Rex+GVS a proper draw with the covariance "
               "of the cluster.");
    dummy_dist
        .def(py::init<>(), "The default, MATCHED.")
        .def(py::init<dg::DummyDistribution::Type>(), py::arg("type"))
        .def_static("matched", &dg::DummyDistribution::matched,
                    "The matched type: a dummy follows a column of X, and in "
                    "T-Rex+GVS its cluster.")
        .def_static("complex_gaussian", &dg::DummyDistribution::complex_gaussian,
                    "CN(0, 1) dummies (R 'Complex Gaussian').")
        .def_readwrite("type", &dg::DummyDistribution::type,
                       "Distribution type (default MATCHED).")
        .def("get_type", &dg::DummyDistribution::get_type,
             "Distribution type.");

    // ------------------------------------------------------------------
    // Solver dispatch surface
    // ------------------------------------------------------------------
    namespace sd = tc::sd;

    py::enum_<sd::CTSolverType>(m, "CTSolverType",
            "Solver used for the K random experiments.")
        .value("CTLARS", sd::CTSolverType::CTLARS,
               "Complex terminating LARS (default of the plain selector and "
               "of T-Rex+DA).")
        .value("CTENET", sd::CTSolverType::CTENET,
               "Native Gram-modification complex elastic net (default of "
               "T-Rex+GVS).")
        .value("CTENET_AUG", sd::CTSolverType::CTENET_AUG,
               "Row-augmented complex elastic net (inner CT-LARS).")
        .value("CTIENET", sd::CTSolverType::CTIENET,
               "Native pathwise complex informed EN (T-Rex+GVS only).")
        .value("CTIENET_AUG", sd::CTSolverType::CTIENET_AUG,
               "Group-augmented complex informed EN (T-Rex+GVS only).")
        .value("CTOMP", sd::CTSolverType::CTOMP,
               "Complex terminating orthogonal matching pursuit.")
        .export_values();

    py::class_<sd::CTSolverParams> params(m, "CTSolverParams",
            "Solver-specific hyperparameters travelling alongside the type.");
    params
        .def_readwrite("lambda2", &sd::CTSolverParams::lambda2,
                       "Ridge or group penalty of the elastic-net solvers "
                       "(working column scale, default 0.1). T-Rex+GVS reads "
                       "the lambda2 of its own control and refuses any value "
                       "but the default here.")
        .def_readwrite("tol", &sd::CTSolverParams::tol,
                       "Numerical tolerance of the solver, positive and "
                       "finite (default machine epsilon).")
        .def_readwrite("exch_tie_alpha", &sd::CTSolverParams::exch_tie_alpha,
                       "Width of the exchangeable-tie band of CTOMP, finite "
                       "and >= 0 (default 0 = off, recommended for T-Rex+DA: "
                       "0.25). T-Rex+GVS refuses any value but the default.")
        .def_readwrite("exch_tie_floor", &sd::CTSolverParams::exch_tie_floor,
                       "Minimum |correlation| of an exchangeable-tie "
                       "candidate, in [0, 1) (default 0.5), read when "
                       "exch_tie_alpha > 0. "
                       "T-Rex+GVS refuses any value but the default.");
    ctrex_py::def_keyword_init<sd::CTSolverParams>(params, "CTSolverParams");

    // ------------------------------------------------------------------
    // Control
    // ------------------------------------------------------------------
    py::class_<tc::CTRexControl> control(m, "CTRexControl",
            "Control parameters of the Complex T-Rex selector.");
    control
        .def_readwrite("K", &tc::CTRexControl::K,
                       "Number of random experiments (default 20, at least 2).")
        .def_readwrite("max_dummy_multiplier",
                       &tc::CTRexControl::max_dummy_multiplier,
                       "Maximum dummy multiplier (default 10, at least 1).")
        .def_readwrite("use_max_T_stop", &tc::CTRexControl::use_max_T_stop,
                       "Cap T_stop at min(num_dummies, ceil(n / 2)) (default "
                       "True).")
        .def_readwrite("opt_thresh", &tc::CTRexControl::opt_thresh,
                       "Voting level of the L-loop FDP check, in [0, 1] "
                       "(default 0.75).")
        .def_readwrite("dummy_distribution",
                       &tc::CTRexControl::dummy_distribution,
                       "Kind of the dummies. MATCHED (default) gives each "
                       "dummy the circularity quotient of a column of X. "
                       "COMPLEX_GAUSSIAN is the proper complex Gaussian dummy "
                       "of the published selector. It holds the target FDR "
                       "for proper columns and can exceed it for others.")
        .def_readwrite("lloop_strategy", &tc::CTRexControl::lloop_strategy,
                       "L-loop strategy (default STANDARD).")
        .def_readwrite("parallel_rnd_experiments",
                       &tc::CTRexControl::parallel_rnd_experiments,
                       "Run the K random experiments in parallel (default "
                       "False: in sequence). It takes effect with "
                       "max_outer_threads above 1.")
        .def_readwrite("max_outer_threads",
                       &tc::CTRexControl::max_outer_threads,
                       "Threads of the parallel K-loop (default 1, at least "
                       "1), capped at K. Not read while "
                       "parallel_rnd_experiments is False.")
        .def_readwrite("max_inner_threads",
                       &tc::CTRexControl::max_inner_threads,
                       "Thread budget of the solvers and of the column passes "
                       "of the selector (default 1, at least 1).")
        .def_readwrite("center", &tc::CTRexControl::center,
                       "Center X and y before scaling (complex intercept "
                       "absorption). Default False: sensing models "
                       "(steering / Vandermonde / Fourier dictionaries) have "
                       "no intercept, and centering annihilates constant "
                       "atoms. Enable only when the model contains a complex "
                       "intercept. A dummy keeps the share of its mean that "
                       "the columns of X show, 0 under center.")
        .def_readwrite("scaling_mode", &tc::CTRexControl::scaling_mode,
                       "Column scaling convention (default L2). ZSCORE divides "
                       "by the sample SD instead of the norm: CTLARS and CTOMP "
                       "select the same under both, and CTENET and CTENET_AUG "
                       "select under ZSCORE with (n - 1) * "
                       "solver_params.lambda2 as under L2 with "
                       "solver_params.lambda2. NONE leaves the design columns "
                       "untouched, see ScalingMode.NONE.")
        .def_readwrite("solver_type", &tc::CTRexControl::solver_type,
                       "Solver of the K random experiments (default CTLARS, "
                       "in a CTRexGVSControl CTENET). The plain selector and "
                       "T-Rex+DA refuse CTIENET and CTIENET_AUG, which need "
                       "groups.")
        .def_readwrite("solver_params", &tc::CTRexControl::solver_params,
                       "Solver hyperparameters.")
        .def_readwrite("tloop_stagnation_stop",
                       &tc::CTRexControl::tloop_stagnation_stop,
                       "T-loop stagnation stop. None (default) = AUTO by "
                       "solver family: on for greedy solvers (CTOMP), off for "
                       "the path solvers.")
        .def_readwrite("tloop_max_stagnant_steps",
                       &tc::CTRexControl::tloop_max_stagnant_steps,
                       "Consecutive non-increasing T-loop iterations before "
                       "the stagnation stop fires (default 5, at least 1).")
        .def_readwrite("seed", &tc::CTRexControl::seed,
                       "Seed of the dummy generation, 64 bits wide. A seed "
                       ">= 0 makes the run reproducible, a negative seed "
                       "(default -1) draws from the hardware entropy source.")
        .def_readwrite("verbose", &tc::CTRexControl::verbose,
                       "Verbose progress output (default True).");
    ctrex_py::def_keyword_init<tc::CTRexControl>(control, "CTRexControl");

    // ------------------------------------------------------------------
    // CTRexResult
    // ------------------------------------------------------------------
    py::class_<tc::CTRexResult>(m, "CTRexResult",
            "Result of the Complex T-Rex selection.")
        .def_readonly("selected_var", &tc::CTRexResult::selected_var,
                      "0/1 selection indicator over the p original variables.")
        .def_readonly("selected_indices", &tc::CTRexResult::selected_indices,
                      "0-based indices of the selected variables, ascending.")
        .def_readonly("v_thresh", &tc::CTRexResult::v_thresh,
                      "Winning voting threshold, exactly 1.0 when no (T, V) "
                      "cell is feasible.")
        .def_readonly("R_mat", &tc::CTRexResult::R_mat,
                      "Number of selected variables per (T, V) cell. It has "
                      "T_stop - 1 rows when T_stop > 1, because the selection "
                      "leaves the final T out, else one row.")
        .def_readonly("T_stop", &tc::CTRexResult::T_stop,
                      "Final T_stop reached by the T-loop. The selection is "
                      "taken at T_star.")
        .def_readonly("T_star", &tc::CTRexResult::T_star,
                      "Stopping time of the selection: the selected variables "
                      "are those whose relative occurrence at T_star dummies "
                      "exceeds v_thresh. 0 when no (T, V) cell is feasible.")
        .def_readonly("num_dummies", &tc::CTRexResult::num_dummies,
                      "Calibrated number of dummies.")
        .def_readonly("dummy_multiplier_L",
                      &tc::CTRexResult::dummy_multiplier_L,
                      "Calibrated dummy factor L (num_dummies / p).")
        .def_readonly("FDP_hat_mat", &tc::CTRexResult::FDP_hat_mat,
                      "Estimated FDP per (T, V) cell (T_stop x V_len).")
        .def_readonly("Phi_mat", &tc::CTRexResult::Phi_mat,
                      "Relative occurrences per T (T_stop x p).")
        .def_readonly("Phi_prime", &tc::CTRexResult::Phi_prime,
                      "Deflated occurrences at the final T (p): capped at 1 "
                      "from above, negative values kept. For T_stop > 1 this is "
                      "not the step of the selection, which is taken at "
                      "T_star < T_stop.")
        .def_readonly("voting_grid", &tc::CTRexResult::voting_grid,
                      "Voting grid of the T-Rex paper: (K + 2i) / (2K) for "
                      "i = 0, 1, ... while below 1.");

    // ------------------------------------------------------------------
    // Selector
    // ------------------------------------------------------------------
    using Wrapper = PyCTRexSelector;
    using Core = tc::CTRexSelector;

    py::class_<PyCTRexSelector>(m, "CTRexSelector",
            "Complex T-Rex selector: FDR-controlled variable selection for "
            "high-dimensional complex-valued linear regression. X is accessed "
            "zero-copy: normalized IN PLACE at construction and restored to "
            "its original values up to rounding at the end of select(), by "
            "restore(), or when the selector is garbage-collected. "
            "Constructing a second live selector on the same buffer raises. y is copied, and the "
            "copy is centered only under CTRexControl.center.")
        .def(py::init<Eigen::Ref<Eigen::MatrixXcd>,
                      const Eigen::Ref<const Eigen::VectorXcd>&, double,
                      const tc_bind::PlainControl&>(),
             py::arg("X"), py::arg("y"), py::arg("tFDR"),
             py::arg("ctrex_control") = tc::CTRexControl(),
             py::keep_alive<1, 2>(),
             "Construct the selector on X (n x p) and y (n) at the target FDR "
             "level tFDR in [0, 1]. The control is copied. A derived control "
             "belongs to its own selector and raises TypeError.")
        .def("select", &PyCTRexSelector::select,
             py::call_guard<py::gil_scoped_release>(),
             "Run the full selection (L-loop, T-loop, voting) and return a "
             "CTRexResult. A selector runs once: a second call raises, and so "
             "does a call after restore(). Releases the GIL so the C++ OpenMP "
             "parallelism can run. No other thread may use the selector during "
             "the run.")
        .def("can_select", core_getter<Wrapper, &Core::can_select>(),
             "Whether select() can still run: True before a run, False after "
             "select() and after restore().")
        .def("get_result", core_getter<Wrapper, &Core::get_result>(),
             "The result of the run, as select() returned it. Before select() "
             "the matrices are empty and T_stop, T_star and v_thresh are 0.")
        .def("restore", &PyCTRexSelector::restore,
             "Give X back before select(): undo the in-place normalization "
             "and release the buffer claim. Idempotent, and a no-op after "
             "select(). A restored selector cannot run.")
        // The settings
        .def("get_tFDR", core_getter<Wrapper, &Core::get_tFDR>(),
             "Target FDR level.")
        .def("get_K", core_getter<Wrapper, &Core::get_K>(),
             "Number of random experiments.")
        .def("get_max_dummy_multiplier",
             core_getter<Wrapper, &Core::get_max_dummy_multiplier>(),
             "Maximum dummy multiplier.")
        .def("get_use_max_T_stop",
             core_getter<Wrapper, &Core::get_use_max_T_stop>(),
             "Whether T_stop is capped at min(num_dummies, ceil(n / 2)).")
        .def("get_tloop_stagnation_stop",
             core_getter<Wrapper, &Core::get_tloop_stagnation_stop>(),
             "The resolved stagnation-stop setting (AUTO already replaced by "
             "the default of the solver family).")
        // The normalization of the constructor
        .def("get_X_means", core_getter<Wrapper, &Core::get_X_means>(),
             "Column means removed from X (p, zero without centering).")
        .def("get_X_scales", core_getter<Wrapper, &Core::get_X_scales>(),
             "Column scales divided out of X (p, one under ScalingMode.NONE).")
        .def("get_y_mean", core_getter<Wrapper, &Core::get_y_mean>(),
             "Mean removed from y (zero without centering).")
        // The result, field by field
        .def("get_selected_var",
             core_getter<Wrapper, &Core::get_selected_var>(),
             "0/1 selection indicator (CTRexResult.selected_var).")
        .def("get_selected_indices",
             core_getter<Wrapper, &Core::get_selected_indices>(),
             "0-based indices of the selected variables, ascending.")
        .def("get_num_selected",
             core_getter<Wrapper, &Core::get_num_selected>(),
             "Number of selected variables.")
        .def("get_num_dummies", core_getter<Wrapper, &Core::get_num_dummies>(),
             "Calibrated number of dummies.")
        .def("get_dummy_multiplier_L",
             core_getter<Wrapper, &Core::get_dummy_multiplier_L>(),
             "Calibrated dummy factor L (num_dummies / p).")
        .def("get_T_stop", core_getter<Wrapper, &Core::get_T_stop>(),
             "Final T_stop of the T-loop.")
        .def("get_T_star", core_getter<Wrapper, &Core::get_T_star>(),
             "Stopping time of the selection (CTRexResult.T_star).")
        .def("get_voting_grid", core_getter<Wrapper, &Core::get_voting_grid>(),
             "Voting grid.")
        .def("get_v_thresh", core_getter<Wrapper, &Core::get_v_thresh>(),
             "Winning voting threshold.")
        .def("get_FDP_hat_mat", core_getter<Wrapper, &Core::get_FDP_hat_mat>(),
             "Estimated FDP per (T, V) cell.")
        .def("get_Phi_mat", core_getter<Wrapper, &Core::get_Phi_mat>(),
             "Relative occurrences per T.")
        .def("get_R_mat", core_getter<Wrapper, &Core::get_R_mat>(),
             "Number of selected variables per (T, V) cell.")
        .def("get_Phi_prime", core_getter<Wrapper, &Core::get_Phi_prime>(),
             "Deflated occurrences at the final T.");
}

#endif /* CTREX_PYTHON_CTREX_CORE_BINDINGS_HPP */
