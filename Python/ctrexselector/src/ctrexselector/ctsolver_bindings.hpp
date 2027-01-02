// ============================================================================
// ctsolver_bindings.hpp
// ============================================================================
/**
 * @file ctsolver_bindings.hpp
 *
 * @brief pybind11 bindings for the ctsolvers layer: CTSolverOptions and the
 * terminating complex solvers.
 *
 * @details A solver views X and D and copies y, so the wrapper holds the two
 * NumPy arrays. A writable complex128 array in column order is held as it is,
 * and any other array is converted once, so the array of the caller stays as it
 * is. With normalize or intercept the held arrays are standardized IN PLACE, and
 * restore() or the end of the solver undoes it.
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTSOLVER_BINDINGS_HPP
#define CTREX_PYTHON_CTSOLVER_BINDINGS_HPP

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "binding_helpers.hpp"

namespace ct = ctrex::utils::types;

namespace py = pybind11;

// ============================================================================
// Wrapper of one solver with the arrays that it views
// ============================================================================
template <typename Solver>
class PySolverWrapper {
public:
    /** @brief Constructs the solver on views of the held X and D. @p args are the arguments behind y: the options,
     *  for the informed elastic nets the groups before them. */
    template <typename... Args>
    PySolverWrapper(ctrex_py::ComplexArray X,
                    ctrex_py::ComplexArray D,
                    const ctrex_py::ComplexArray& y,
                    const Args&... args)
        : X_(ctrex_py::held_design(std::move(X), "X")), D_(ctrex_py::held_design(std::move(D), "D")) {
        auto X_map = ctrex_py::design_map(X_);
        auto D_map = ctrex_py::design_map(D_);
        auto y_map = ctrex_py::response_map(ctrex_py::vector_map(y, "y"));
        solver_ = std::make_unique<Solver>(X_map, D_map, y_map, args...);
    }

    /** @brief Returns the held design matrix. */
    const ctrex_py::ComplexArray& X() const { return X_; }

    /** @brief Returns the held dummies. */
    const ctrex_py::ComplexArray& D() const { return D_; }

    Solver& core() { return *solver_; }
    const Solver& core() const { return *solver_; }

private:
    // The solver goes first at the end of the wrapper: a writer writes X and D back into the arrays
    ctrex_py::ComplexArray X_;
    ctrex_py::ComplexArray D_;
    std::unique_ptr<Solver> solver_;
};


/** @brief Registers the methods of CTSolverBase on a solver binding. The setters go through the solver itself, so
 *  a solver by row augmentation hands them to its inner solver. */
template <typename Solver>
void add_standard_ctsolver_methods(py::class_<PySolverWrapper<Solver>>& cls) {
    using W = PySolverWrapper<Solver>;
    using Base = ctrex::ctsolvers::ad::CTSolverBase;
    using ctrex_py::core_getter;

    cls.def("execute_step",
            ctrex_py::strict([](W& w, std::size_t T_stop, bool early_stop) {
                w.core().execute_step(T_stop, early_stop);
            }),
            py::arg("T_stop") = 0, py::arg("early_stop") = true,
            py::call_guard<py::gil_scoped_release>(),
            "Run the solver, or continue an earlier run, until T_stop dummies "
            "are active. With T_stop = 0 or early_stop = False it runs until "
            "the active set is full, no column is left or the active columns "
            "fit the response. No other thread may use the solver during the "
            "run.")
        .def("restore", core_getter<W, &Base::restore>(),
             "Undo the in-place standardization of the held arrays, the "
             "attributes X and D. An array that was converted at the "
             "construction was never written, so there the held copy alone "
             "gets its values back. A no-op for a solver that did not "
             "standardize in place, which can run on. Any other one raises "
             "in execute_step() afterwards.")
        .def_property_readonly("X", &W::X,
             "The design matrix that the solver holds: the array of the "
             "caller when it is a writable complex128 array in column order, "
             "else the converted copy.")
        .def_property_readonly("D", &W::D,
             "The dummies that the solver holds, by the rule of X.")
        .def("holds_preprocessed", core_getter<W, &Base::holds_preprocessed>(),
             "Whether the solver holds X and D preprocessed in place.")
        .def("solver_type_to_string",
             core_getter<W, &Base::solver_type_to_string>(),
             "Name of the solver.")
        // The path
        .def("get_beta_path",
             [](const W& w) { return w.core().get_beta_path().dense(); },
             "Complex coefficient path on the original scale, dense "
             "(p_total x (steps + 1)).")
        .def("get_beta",
             ctrex_py::strict([](const W& w, int step) { return w.core().get_beta(step); }),
             py::arg("step") = -1,
             "Complex coefficients at a path step (-1 = last).")
        .def("get_intercept",
             ctrex_py::strict([](const W& w, int step) { return w.core().get_intercept(step); }),
             py::arg("step") = -1,
             "Complex intercept at a path step, 0 without an intercept.")
        .def("get_cp", [](const W& w) { return w.core().get_cp(); },
             "Estimated Mallow's Cp values at each step.")
        .def("get_cp",
             ctrex_py::strict([](const W& w, double sigma_hat_sq) {
                 return static_cast<const Base&>(w.core()).get_cp(sigma_hat_sq);
             }),
             py::arg("sigma_hat_sq"),
             "Estimated Mallow's Cp values at each step for a given noise "
             "variance.")
        .def("get_rss", core_getter<W, &Base::get_rss>(),
             "RSS (sum |r|^2) per step.")
        .def("get_r2", core_getter<W, &Base::get_r2>(), "R^2 per step.")
        .def("get_dof", core_getter<W, &Base::get_dof>(),
             "Degrees of freedom at each step.")
        .def("get_residuals", core_getter<W, &Base::get_residuals>(),
             "Complex residuals of the n data rows at the current step.")
        .def("get_actions", core_getter<W, &Base::get_actions>(),
             "Per-step signed 1-based actions: +(j + 1) is the entry of the "
             "0-based variable j, -(j + 1) its refusal as collinear.")
        .def("get_num_steps", core_getter<W, &Base::get_num_steps>(),
             "Number of path steps taken so far.")
        // The variables, 0-based in the unified index space (dummies >= p)
        .def("get_actives", core_getter<W, &Base::get_actives>(),
             "Active variable indices in the order of their entry (unified "
             "0-based, dummies >= p).")
        .def("get_inactives", core_getter<W, &Base::get_inactives>(),
             "Inactive variable indices (unified index space).")
        .def("get_dropped_indices",
             core_getter<W, &Base::get_dropped_indices>(),
             "Indices of the variables without variation and of those that "
             "were refused as collinear (unified index space).")
        .def("get_active_predictor_indices",
             core_getter<W, &Base::get_active_predictor_indices>(),
             "Active ORIGINAL predictor indices.")
        .def("get_active_dummy_indices",
             core_getter<W, &Base::get_active_dummy_indices>(),
             "Active DUMMY indices (unified index space).")
        .def("get_num_actives", core_getter<W, &Base::get_num_actives>(),
             "Number of active variables.")
        .def("get_num_active_dummies",
             core_getter<W, &Base::get_num_active_dummies>(),
             "Number of active dummies.")
        .def("get_dummy_start_index",
             core_getter<W, &Base::get_dummy_start_index>(),
             "Index of the first dummy (unified index space).")
        // Settings
        .def("set_tolerance",
             ctrex_py::strict([](W& w, double tol) { w.core().set_tolerance(tol); }),
             py::arg("tol"),
             "Set the numerical tolerance, positive and finite.")
        .def("set_tie_seed",
             ctrex_py::strict([](W& w, long long seed) { w.core().set_tie_seed(seed); }),
             py::arg("seed"),
             "Seed the tie-break engine, as CTSolverOptions.tie_seed: 0 to "
             "2^32 - 1 is a fixed seed, a negative one draws a seed, and a "
             "larger one is refused.")
        .def("set_exchangeable_tie",
             ctrex_py::strict([](W& w, double alpha, double floor) {
                 w.core().set_exchangeable_tie(alpha, floor);
             }),
             py::arg("alpha"), py::arg("floor") = 0.5,
             "Configure the exchangeable tie-break band of the greedy solvers: "
             "alpha finite and >= 0 (0 = off), floor in [0, 1).")
        .def("set_num_threads",
             ctrex_py::strict([](W& w, int n_threads) { w.core().set_num_threads(n_threads); }),
             py::arg("n_threads"),
             "Set the thread budget of the solver's own regions, at least 1.")
        .def("get_num_threads", core_getter<W, &Base::get_num_threads>(),
             "Thread budget of the solver's own regions.")
        .def("get_warnings", core_getter<W, &Base::get_warnings>(),
             "Recorded warnings (dropped columns, collinear refusals, "
             "numerical issues).")
        .def("clear_warnings", [](W& w) { w.core().clear_warnings(); },
             "Clear the recorded warnings.")
        .def_readonly_static("rank_tolerance_floor",
                             &Base::rank_tolerance_floor,
                             "Floor of the rank test of a new column, relative "
                             "to its squared norm.")
        .def_readonly_static("corr_tie_tolerance",
                             &Base::corr_tie_tolerance,
                             "Relative tolerance within which the path solvers "
                             "take two correlation moduli as tied.");
}


/** @brief Binds a solver that is constructed from X, D, y and the options. */
template <typename Solver>
py::class_<PySolverWrapper<Solver>> bind_standard_ctsolver(py::module& m, const char* name, const char* doc) {
    using W = PySolverWrapper<Solver>;
    using ctrex::ctsolvers::ad::CTSolverOptions;

    py::class_<W> cls(m, name, doc);
    cls.def(py::init<ctrex_py::ComplexArray, ctrex_py::ComplexArray,
                     const ctrex_py::ComplexArray&, const CTSolverOptions&>(),
            py::arg("X"), py::arg("D"), py::arg("y"),
            py::arg("options") = CTSolverOptions(),
            "Construct the solver over X (n x p), dummies D (n x "
            "num_dummies), and response y (n), complex or real. A writable "
            "complex128 array in column order is used without a copy, any "
            "other X or D is converted into one. Every other input is a field "
            "of the options.");
    add_standard_ctsolver_methods<Solver>(cls);
    return cls;
}


/** @brief Binds a solver that is constructed from X, D, y, the groups and the options. */
template <typename Solver>
py::class_<PySolverWrapper<Solver>> bind_groups_ctsolver(py::module& m, const char* name, const char* doc) {
    using W = PySolverWrapper<Solver>;
    using ctrex::ctsolvers::ad::CTSolverOptions;
    using ctrex_py::core_getter;

    py::class_<W> cls(m, name, doc);
    // A vector of int refuses float64 ids and ids out of range, which an Eigen vector would cut
    cls.def(py::init(ctrex_py::strict([](ctrex_py::ComplexArray X, ctrex_py::ComplexArray D,
                                         const ctrex_py::ComplexArray& y, const std::vector<int>& groups,
                                         const CTSolverOptions& options) {
                const ct::VectorXi ids =
                    Eigen::Map<const ct::VectorXi>(groups.data(), static_cast<Eigen::Index>(groups.size()));
                return std::make_unique<W>(std::move(X), std::move(D), y, ids, options);
            })),
            py::arg("X"), py::arg("D"), py::arg("y"), py::arg("groups"),
            py::arg("options") = CTSolverOptions(),
            "Construct the solver over X (n x p), dummies D (n x "
            "num_dummies), response y (n), complex or real, and the groups "
            "(one 0-based id per predictor, ids 0 to M - 1 without gaps). "
            "With lambda2 > 0 the number of dummies is a multiple of p. A "
            "writable complex128 array in column order is used without a "
            "copy, any other X or D is converted into one. Every other input "
            "is a field of the options.");
    add_standard_ctsolver_methods<Solver>(cls);
    cls.def("get_groups", core_getter<W, &Solver::get_groups>(),
            "Group assignment (0-based, length p).")
       .def("get_num_groups", core_getter<W, &Solver::get_num_groups>(),
            "Number of groups M.");
    return cls;
}


/** @brief Registers get_lambda(), which every LARS-based solver has. */
template <typename Solver>
void bind_get_lambda(py::class_<PySolverWrapper<Solver>>& cls) {
    cls.def("get_lambda", ctrex_py::core_getter<PySolverWrapper<Solver>, &Solver::get_lambda>(),
            "Level at the start of every step, the knots of the path: the "
            "modulus that the correlations of the active columns share, in the "
            "unit of the columns that the solver runs on. Under ZSCORE it is "
            "sqrt(n - 1) times the one under L2.");
}


/** @brief Binds CTSolverOptions, its fields and its constructor that takes them as keywords. */
inline void bind_solver_options(py::module& m) {
    namespace ts = ctrex::ctsolvers::ad;

    py::class_<ts::CTSolverOptions> options(m, "CTSolverOptions",
            "Every input of a T-solver except X, D, y and the groups of the "
            "informed elastic net. Each solver reads the fields of its "
            "family. The options hold at construction only. The defaults are "
            "those of a direct call. A selector sets other ones.");
    options
        .def("writes_design", &ts::CTSolverOptions::writes_design,
             "Whether a solver with these options writes into X and D.")
        .def_property("normalize", ctrex_py::switch_getter(&ts::CTSolverOptions::normalize),
                      ctrex_py::switch_setter(&ts::CTSolverOptions::normalize),
                      "Scale the columns of X and D in place (default True).")
        .def_property("intercept", ctrex_py::switch_getter(&ts::CTSolverOptions::intercept),
                      ctrex_py::switch_setter(&ts::CTSolverOptions::intercept),
                      "Center X and D in place and the solver's own copy of "
                      "y, and fit an intercept (default True).")
        .def_property("precentered", ctrex_py::switch_getter(&ts::CTSolverOptions::precentered),
                      ctrex_py::switch_setter(&ts::CTSolverOptions::precentered),
                      "The caller centered X, D and y: the solver counts the "
                      "intercept and touches no data (default False).")
        .def_readwrite("scaling_mode", &ts::CTSolverOptions::scaling_mode,
                       "Scaling of the columns when normalize is True "
                       "(default L2).")
        .def_property("verbose", ctrex_py::switch_getter(&ts::CTSolverOptions::verbose),
                      ctrex_py::switch_setter(&ts::CTSolverOptions::verbose),
                      "Print status and diagnostics (default False).")
        .def_property("n_threads", ctrex_py::number_getter(&ts::CTSolverOptions::n_threads),
                      ctrex_py::number_setter(&ts::CTSolverOptions::n_threads),
                      "Thread budget of the solver's own regions (default 1, "
                      "at least 1).")
        .def_property("tol", ctrex_py::number_getter(&ts::CTSolverOptions::tol),
                      ctrex_py::number_setter(&ts::CTSolverOptions::tol),
                      "Numerical tolerance, positive and finite (default "
                      "machine epsilon).")
        .def_property("tie_seed", ctrex_py::number_getter(&ts::CTSolverOptions::tie_seed),
                      ctrex_py::number_setter(&ts::CTSolverOptions::tie_seed),
                      "Seed of the tie-break engine. 0 (default) to "
                      "2^32 - 1: a fixed seed. < 0: from the hardware "
                      "entropy source. A larger seed is refused.")
        .def_property("exch_tie_alpha", ctrex_py::number_getter(&ts::CTSolverOptions::exch_tie_alpha),
                      ctrex_py::number_setter(&ts::CTSolverOptions::exch_tie_alpha),
                      "Width of the exchangeable-tie band of the greedy "
                      "solvers, finite and >= 0 (default 0 = off).")
        .def_property("exch_tie_floor", ctrex_py::number_getter(&ts::CTSolverOptions::exch_tie_floor),
                      ctrex_py::number_setter(&ts::CTSolverOptions::exch_tie_floor),
                      "Minimum |correlation| of an exchangeable-tie "
                      "candidate, in [0, 1) (default 0.5).")
        .def_property("lambda2", ctrex_py::number_getter(&ts::CTSolverOptions::lambda2),
                      ctrex_py::number_setter(&ts::CTSolverOptions::lambda2),
                      "L2 (ridge or group-ridge) penalty weight, finite and "
                      ">= 0 (default 0.1). Read by the elastic nets. It is "
                      "stated for columns of norm 1, and whoever scales the "
                      "columns converts it: a solver with normalize applies "
                      "it times 1 under L2 and times n - 1 under ZSCORE, and "
                      "refuses it when the product is not finite. With "
                      "normalize = False nothing is converted, and the "
                      "penalty acts relative to the squared norm of each "
                      "column.");
    ctrex_py::def_keyword_init<ts::CTSolverOptions>(options, "CTSolverOptions");
}


inline void bind_ctsolvers_module(py::module& m) {
    namespace ts = ctrex::ctsolvers::ad;
    using ctrex_py::core_getter;

    py::enum_<ts::CTSolverScalingMode>(m, "CTSolverScalingMode",
            "Scaling of the columns of a solver that normalizes.")
        .value("L2", ts::CTSolverScalingMode::L2,
               "Divide the columns by their L2 norm (default).")
        .value("ZSCORE", ts::CTSolverScalingMode::ZSCORE,
               "Divide the columns by their L2 norm over sqrt(n - 1), so their "
               "squared norm is n - 1. This is the sample SD of a centered "
               "column.")
        .export_values();

    bind_solver_options(m);

    // ------------------------------------------------------------------------
    // LARS-based solvers
    // ------------------------------------------------------------------------
    namespace lars = ts::linear_model::lars_based;
    namespace omp = ts::linear_model::omp_based;

    py::module m_lars = m.def_submodule("lars_based",
                                        "LARS-based terminating solvers");

    auto ctlars = bind_standard_ctsolver<lars::CTSolverLARS>(m_lars, "CTSolverLARS",
        "Terminating complex LARS solver (CT-LARS). With normalize or "
        "intercept the held X and D are standardized in place (see "
        "restore()). Warm-startable: repeated execute_step calls "
        "with growing T_stop continue the path.");
    bind_get_lambda<lars::CTSolverLARS>(ctlars);

    auto ctenet = bind_standard_ctsolver<lars::CTSolverENET>(m_lars, "CTSolverENET",
        "CT-ENET, a heuristic in the style of the elastic net, realized as a "
        "ridge-modified CT-LARS path. Variables only enter. It is no solver of "
        "the elastic-net criterion. The lambda2 penalty pulls strongly "
        "correlated variables, whether they are active or null. So a group of "
        "them that mixes actives and nulls cannot work. The coefficients are "
        "the naive ones times 1 + lambda2 when the solver scales its columns, "
        "and times 1 + lambda2 / ||x_j||^2 with normalize = False.");
    bind_get_lambda<lars::CTSolverENET>(ctenet);
    // Both elastic nets return the same number up to rounding
    const char* alpha_doc =
        "Level / (level + lambda2) with the current level, both for columns of "
        "norm 1, so L2 and ZSCORE give the same number. The level is the "
        "lambda1 of the elastic-net criterion only while one variable is "
        "active. 1 before the first step and without a penalty.";
    ctenet.def("get_alpha", core_getter<PySolverWrapper<lars::CTSolverENET>, &lars::CTSolverENET::get_alpha>(),
               alpha_doc)
          .def("get_lambda2", core_getter<PySolverWrapper<lars::CTSolverENET>, &lars::CTSolverENET::get_lambda2>(),
               "Ridge parameter as it was given, for columns of norm 1.");

    auto ctenet_aug = bind_standard_ctsolver<lars::CTSolverENETAug>(m_lars, "CTSolverENETAug",
        "The cross-check of CTSolverENET: CT-LARS on the ridge-augmented "
        "system. Its numbers are those of CTSolverENET up to rounding at the "
        "default tolerance. It works on copies of its own and never writes X "
        "or D.");
    bind_get_lambda<lars::CTSolverENETAug>(ctenet_aug);
    ctenet_aug.def("get_alpha",
                   core_getter<PySolverWrapper<lars::CTSolverENETAug>, &lars::CTSolverENETAug::get_alpha>(),
                   alpha_doc)
              .def("get_lambda2",
                   core_getter<PySolverWrapper<lars::CTSolverENETAug>, &lars::CTSolverENETAug::get_lambda2>(),
                   "Ridge parameter as it was given, for columns of norm 1.");

    auto ctienet = bind_groups_ctsolver<lars::CTSolverIENET>(m_lars, "CTSolverIENET",
        "CT-IENET, a heuristic in the style of the informed elastic net, "
        "realized as a CT-LARS path with the group penalty (lambda2 / 2) "
        "sum_m |1_m^H beta|^2 / p_m. Variables only enter. The penalty acts on "
        "the mean of the coefficients of a group. Where they are alike, it "
        "penalizes the direction that carries the signal, so the informed "
        "elastic net loses power on such groups. It is kept as the published "
        "method. The coefficients are the naive ones, without a correction for "
        "the penalty.");
    bind_get_lambda<lars::CTSolverIENET>(ctienet);
    ctienet.def("get_lambda2", core_getter<PySolverWrapper<lars::CTSolverIENET>, &lars::CTSolverIENET::get_lambda2>(),
                "Group-penalty parameter as it was given, for columns of norm 1.");

    auto ctienet_aug = bind_groups_ctsolver<lars::CTSolverIENETAug>(m_lars, "CTSolverIENETAug",
        "The cross-check of CTSolverIENET: CT-LARS on the group-augmented "
        "system [X; B] with B(m, j) = sqrt(lambda2 / p_m) for j in group m. "
        "Its numbers are those of CTSolverIENET up to rounding, without ties. "
        "It works on copies of its own and never writes X or D.");
    bind_get_lambda<lars::CTSolverIENETAug>(ctienet_aug);
    ctienet_aug.def("get_lambda2",
                    core_getter<PySolverWrapper<lars::CTSolverIENETAug>, &lars::CTSolverIENETAug::get_lambda2>(),
                    "Group-penalty parameter as it was given, for columns of norm 1.");

    // ------------------------------------------------------------------------
    // OMP-based solvers
    // ------------------------------------------------------------------------
    py::module m_omp = m.def_submodule("omp_based",
                                       "OMP-based terminating solvers");

    bind_standard_ctsolver<omp::CTSolverOMP>(m_omp, "CTSolverOMP",
        "Complex terminating orthogonal matching pursuit (CT-OMP), a step-wise "
        "solver without a continuous path that can be stopped after any step. "
        "The column with the largest |x^H r| joins, and the coefficients are "
        "refit by complex least squares in every step. It supports the "
        "exchangeable tie-break.");
}

#endif /* CTREX_PYTHON_CTSOLVER_BINDINGS_HPP */
