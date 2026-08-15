// ============================================================================
// ctsolver_bindings.hpp
// ============================================================================
/**
 * @file ctsolver_bindings.hpp
 *
 * @brief pybind11 bindings for the ctrex_ctsolvers layer: the terminating
 * complex LARS solver (CT-LARS).
 *
 * @details The solver holds non-owning Eigen::Map views of X, D, and y, so
 * the wrapper owns unique_ptr<Eigen::Map> members and the class binding uses
 * py::keep_alive to tie the NumPy buffers to the wrapper's lifetime
 * (zero-copy; with normalize=True the buffers are standardized IN PLACE,
 * restore() undoes it).
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTSOLVER_BINDINGS_HPP
#define CTREX_PYTHON_CTSOLVER_BINDINGS_HPP

#include <memory>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctsolvers/ctsolvers.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

namespace py = pybind11;

// ============================================================================
// Zero-copy wrapper: owns the Eigen::Map views over the NumPy buffers
// ============================================================================
class PyCTLARS_Solver {
public:
    PyCTLARS_Solver(Eigen::Ref<Eigen::MatrixXcd> X,
                    Eigen::Ref<Eigen::MatrixXcd> D,
                    Eigen::Ref<Eigen::VectorXcd> y,
                    bool normalize,
                    bool intercept,
                    bool verbose,
                    ctrex::ctsolvers::ScalingMode scaling_mode) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXcd>>(
            X.data(), X.rows(), X.cols());
        D_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXcd>>(
            D.data(), D.rows(), D.cols());
        y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXcd>>(
            y.data(), y.size());
        solver_ = std::make_unique<
            ctrex::ctsolvers::linear_model::lars_based::CTLARS_Solver>(
            *X_map_, *D_map_, *y_map_, normalize, intercept, verbose,
            scaling_mode);
    }

    void executeStep(std::size_t T_stop, bool early_stop) {
        solver_->executeStep(T_stop, early_stop);
    }

    // The C++ core stores the path sparsely; the numpy API keeps the dense
    // matrix shape, densified here at the binding boundary.
    Eigen::MatrixXcd getBetaPath() const {
        return solver_->getBetaPathSparse().dense();
    }
    Eigen::VectorXcd getBeta(int step) const { return solver_->getBeta(step); }
    ctrex::ctrex_utils::types::Scalar getIntercept(int step) const {
        return solver_->getIntercept(step);
    }
    const std::vector<double>& getLambda() const { return solver_->getLambda(); }
    const std::vector<double>& getRSS() const { return solver_->getRSS(); }
    const std::vector<double>& getR2() const { return solver_->getR2(); }
    Eigen::VectorXcd getResiduals() const { return solver_->getResiduals(); }
    const std::vector<std::size_t>& getActives() const {
        return solver_->getActives();
    }
    std::vector<std::size_t> getActivePredictorIndices() const {
        return solver_->getActivePredictorIndices();
    }
    std::vector<std::size_t> getActiveDummyIndices() const {
        return solver_->getActiveDummyIndices();
    }
    std::size_t getCountActiveDummies() const {
        return solver_->getCountActiveDummies();
    }
    std::size_t getNumSteps() const { return solver_->getNumSteps(); }
    const std::vector<std::string>& getWarnings() const {
        return solver_->getWarnings();
    }

    void restore(Eigen::Ref<Eigen::MatrixXcd> X, Eigen::Ref<Eigen::MatrixXcd> D,
                 Eigen::Ref<Eigen::VectorXcd> y) {
        Eigen::Map<Eigen::MatrixXcd> Xm(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::MatrixXcd> Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<Eigen::VectorXcd> ym(y.data(), y.size());
        solver_->restore(Xm, Dm, ym);
    }

private:
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> X_map_;
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> D_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXcd>> y_map_;
    std::unique_ptr<ctrex::ctsolvers::linear_model::lars_based::CTLARS_Solver>
        solver_;
};


// ============================================================================
// Generic zero-copy wrapper for the solver family (same ownership pattern
// as PyCTLARS_Solver; the concrete constructor is injected as a factory)
// ============================================================================
template <typename SolverT>
class PySolverWrap {
public:
    template <typename Factory>
    PySolverWrap(Eigen::Ref<Eigen::MatrixXcd> X,
                 Eigen::Ref<Eigen::MatrixXcd> D,
                 Eigen::Ref<Eigen::VectorXcd> y,
                 Factory&& make) {
        X_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXcd>>(
            X.data(), X.rows(), X.cols());
        D_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXcd>>(
            D.data(), D.rows(), D.cols());
        y_map_ = std::make_unique<Eigen::Map<Eigen::VectorXcd>>(
            y.data(), y.size());
        solver_ = make(*X_map_, *D_map_, *y_map_);
    }

    void executeStep(std::size_t T_stop, bool early_stop) {
        solver_->executeStep(T_stop, early_stop);
    }
    Eigen::MatrixXcd getBetaPath() const {
        return solver_->getBetaPathSparse().dense();
    }
    Eigen::VectorXcd getBeta(int step) const { return solver_->getBeta(step); }
    ctrex::ctrex_utils::types::Scalar getIntercept(int step) const {
        return solver_->getIntercept(step);
    }
    const std::vector<double>& getRSS() const { return solver_->getRSS(); }
    const std::vector<double>& getR2() const { return solver_->getR2(); }
    Eigen::VectorXcd getResiduals() const { return solver_->getResiduals(); }
    const std::vector<std::vector<int>>& getActions() const {
        return solver_->getActions();
    }
    const std::vector<std::size_t>& getActives() const {
        return solver_->getActives();
    }
    std::vector<std::size_t> getActivePredictorIndices() const {
        return solver_->getActivePredictorIndices();
    }
    std::vector<std::size_t> getActiveDummyIndices() const {
        return solver_->getActiveDummyIndices();
    }
    std::size_t getCountActiveDummies() const {
        return solver_->getCountActiveDummies();
    }
    std::size_t getNumSteps() const { return solver_->getNumSteps(); }
    const std::vector<std::string>& getWarnings() const {
        return solver_->getWarnings();
    }
    void setTieSeed(std::uint32_t seed) { solver_->setTieSeed(seed); }
    void setExchangeableTie(double alpha, double floor) {
        solver_->setExchangeableTie(alpha, floor);
    }

    SolverT& solver() { return *solver_; }
    const SolverT& solver() const { return *solver_; }

private:
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> X_map_;
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> D_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXcd>> y_map_;
    std::unique_ptr<SolverT> solver_;
};

/**
 * @brief Register the common method surface on a PySolverWrap binding.
 * (setTieSeed forwards through the CONCRETE wrapper member, so the AUG
 * wrappers' shadowed setter reaches the inner solver.)
 */
template <typename SolverT>
void bind_common_solver_defs(py::class_<PySolverWrap<SolverT>>& cls) {
    using W = PySolverWrap<SolverT>;
    cls.def("execute_step", &W::executeStep,
            py::arg("T_stop") = 0, py::arg("early_stop") = true,
            py::call_guard<py::gil_scoped_release>(),
            "Compute/continue the path, stopping after T_stop dummies "
            "entered (0 = full path).")
        .def("get_beta_path", &W::getBetaPath,
             "Complex coefficient path (p_total x steps).")
        .def("get_beta", &W::getBeta, py::arg("step") = -1,
             "Complex coefficients at a path step (-1 = last).")
        .def("get_intercept", &W::getIntercept, py::arg("step") = -1,
             "Complex intercept at a path step.")
        .def("get_rss", &W::getRSS, py::return_value_policy::copy,
             "RSS (sum |r|^2) per step.")
        .def("get_r2", &W::getR2, py::return_value_policy::copy,
             "R^2 per step.")
        .def("get_residuals", &W::getResiduals,
             "Complex residual vector at the current step.")
        .def("get_actions", &W::getActions, py::return_value_policy::copy,
             "Per-step signed 1-based actions (+j add, -j drop).")
        .def("get_actives", &W::getActives, py::return_value_policy::copy,
             "Active variable indices (unified 0-based; dummies >= p).")
        .def("get_active_predictor_indices", &W::getActivePredictorIndices,
             "Active ORIGINAL predictor indices.")
        .def("get_active_dummy_indices", &W::getActiveDummyIndices,
             "Active DUMMY indices (unified index space).")
        .def("get_count_active_dummies", &W::getCountActiveDummies,
             "Number of dummies in the active set.")
        .def("get_num_steps", &W::getNumSteps,
             "Number of path steps taken so far.")
        .def("get_warnings", &W::getWarnings, py::return_value_policy::copy,
             "Recorded warnings (dropped columns, numerical issues).")
        .def("set_tie_seed", &W::setTieSeed, py::arg("seed"),
             "Seed the tie-break RNG (AUG wrappers forward to their inner "
             "solver).")
        .def("set_exchangeable_tie", &W::setExchangeableTie,
             py::arg("alpha"), py::arg("floor") = 0.5,
             "Configure the exchangeable tie-break band (greedy solvers; "
             "0 = off).");
}


inline void bind_ctsolvers_module(py::module& m) {
    namespace ts = ctrex::ctsolvers;

    py::enum_<ts::ScalingMode>(m, "ScalingMode",
            "Column-scaling convention of the solver preprocessing.")
        .value("L2", ts::ScalingMode::L2,
               "Divide each centered column by its L2 norm.")
        .value("ZSCORE", ts::ScalingMode::ZSCORE,
               "Divide each centered column by the magnitude-based sample SD "
               "(ctlars R convention).")
        .export_values();

    py::module m_lars = m.def_submodule("lars_based",
                                        "LARS-based terminating solvers");

    py::class_<PyCTLARS_Solver>(m_lars, "CTLARS_Solver",
            "Terminating complex LARS solver (CT-LARS). X, D, y are accessed "
            "zero-copy via Eigen::Map; with normalize=True the buffers are "
            "standardized in place (see restore()). Warm-startable: repeated "
            "execute_step calls with growing T_stop continue the path.")
        .def(py::init<Eigen::Ref<Eigen::MatrixXcd>, Eigen::Ref<Eigen::MatrixXcd>,
                      Eigen::Ref<Eigen::VectorXcd>, bool, bool, bool,
                      ts::ScalingMode>(),
             py::arg("X"), py::arg("D"), py::arg("y"),
             py::arg("normalize") = true, py::arg("intercept") = false,
             py::arg("verbose") = false,
             py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
             py::keep_alive<1, 4>(),
             "Construct the solver over complex X (n x p), dummies D "
             "(n x num_dummies), and response y (n).")
        .def("execute_step", &PyCTLARS_Solver::executeStep,
             py::arg("T_stop") = 0, py::arg("early_stop") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Compute/continue the CT-LARS path, stopping after T_stop "
             "dummies entered (0 = full path).")
        .def("get_beta_path", &PyCTLARS_Solver::getBetaPath,
             "Complex coefficient path (p_total x steps).")
        .def("get_beta", &PyCTLARS_Solver::getBeta, py::arg("step") = -1,
             "Complex coefficients at a path step (-1 = last).")
        .def("get_intercept", &PyCTLARS_Solver::getIntercept,
             py::arg("step") = -1, "Complex intercept at a path step.")
        .def("get_lambda", &PyCTLARS_Solver::getLambda,
             py::return_value_policy::copy,
             "Max correlation modulus per step (regularization sequence).")
        .def("get_rss", &PyCTLARS_Solver::getRSS,
             py::return_value_policy::copy, "RSS (sum |r|^2) per step.")
        .def("get_r2", &PyCTLARS_Solver::getR2,
             py::return_value_policy::copy, "R^2 per step.")
        .def("get_residuals", &PyCTLARS_Solver::getResiduals,
             "Complex residual vector at the current step.")
        .def("get_actives", &PyCTLARS_Solver::getActives,
             py::return_value_policy::copy,
             "Active variable indices (unified 0-based; dummies >= p).")
        .def("get_active_predictor_indices",
             &PyCTLARS_Solver::getActivePredictorIndices,
             "Active ORIGINAL predictor indices.")
        .def("get_active_dummy_indices",
             &PyCTLARS_Solver::getActiveDummyIndices,
             "Active DUMMY indices (unified index space).")
        .def("get_count_active_dummies",
             &PyCTLARS_Solver::getCountActiveDummies,
             "Number of dummies in the active set.")
        .def("get_num_steps", &PyCTLARS_Solver::getNumSteps,
             "Number of path steps taken so far.")
        .def("get_warnings", &PyCTLARS_Solver::getWarnings,
             py::return_value_policy::copy,
             "Recorded warnings (dropped columns, numerical issues).")
        .def("restore", &PyCTLARS_Solver::restore,
             py::arg("X"), py::arg("D"), py::arg("y"),
             "Undo the in-place standardization of X and D.");

    // ------------------------------------------------------------------------
    // The solver family (zero-copy PySolverWrap instances; keep_alive ties
    // the NumPy buffers to the wrapper lifetime)
    // ------------------------------------------------------------------------
    namespace lars = ts::linear_model::lars_based;
    namespace omp = ts::linear_model::omp_based;

    // CTLASSO
    {
        using W = PySolverWrap<lars::CTLASSO_Solver>;
        py::class_<W> cls(m_lars, "CTLASSO_Solver",
            "Terminating complex LASSO (CT-LARS plus the complex "
            "modulus-minimum drop rule; supports variable cycling).");
        cls.def(py::init([](Eigen::Ref<Eigen::MatrixXcd> X,
                            Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y,
                            bool normalize, bool intercept, bool verbose,
                            ts::ScalingMode scaling_mode) {
                return new W(X, D, y, [&](auto& Xm, auto& Dm, auto& ym) {
                    return std::make_unique<lars::CTLASSO_Solver>(
                        Xm, Dm, ym, normalize, intercept, verbose,
                        scaling_mode);
                });
            }),
            py::arg("X"), py::arg("D"), py::arg("y"),
            py::arg("normalize") = true, py::arg("intercept") = false,
            py::arg("verbose") = false,
            py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
            py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>());
        bind_common_solver_defs<lars::CTLASSO_Solver>(cls);
        cls.def("get_num_removals",
                [](const W& w) { return w.solver().getNumRemovals(); },
                "Total number of variable removals (drops).")
           .def("get_cycling_ratio",
                [](const W& w) { return w.solver().getCyclingRatio(); },
                "Removals / additions ratio (cycling diagnostic).");
    }

    // CTENET (native Gram modification)
    {
        using W = PySolverWrap<lars::CTENET_Solver>;
        py::class_<W> cls(m_lars, "CTENET_Solver",
            "Native complex terminating elastic net (CT-LARS-EN with the "
            "Hermitian Gram modification; lambda2 >= 0, 0 = CT-LASSO).");
        cls.def(py::init([](Eigen::Ref<Eigen::MatrixXcd> X,
                            Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y, double lambda2,
                            bool normalize, bool intercept, bool verbose,
                            ts::ScalingMode scaling_mode) {
                return new W(X, D, y, [&](auto& Xm, auto& Dm, auto& ym) {
                    return std::make_unique<lars::CTENET_Solver>(
                        Xm, Dm, ym, lambda2, normalize, intercept, verbose,
                        scaling_mode);
                });
            }),
            py::arg("X"), py::arg("D"), py::arg("y"), py::arg("lambda2"),
            py::arg("normalize") = true, py::arg("intercept") = false,
            py::arg("verbose") = false,
            py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
            py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>());
        bind_common_solver_defs<lars::CTENET_Solver>(cls);
        cls.def("get_alpha",
                [](const W& w) { return w.solver().getAlpha(); },
                "EN mixing parameter lambda1 / (lambda1 + lambda2).")
           .def("get_l1_norm",
                [](const W& w) { return w.solver().getL1Norm(); },
                "L1 norm (sum of moduli) of the active coefficients.");
    }

    // CTENET_AUG (row-augmented wrapper)
    {
        using W = PySolverWrap<lars::CTENETAug_Solver>;
        py::class_<W> cls(m_lars, "CTENETAug_Solver",
            "Row-augmented complex elastic net (inner CT-LASSO on "
            "d2*[X; d1*I]); machine-precision equivalent to CTENET_Solver.");
        cls.def(py::init([](Eigen::Ref<Eigen::MatrixXcd> X,
                            Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y, double lambda2,
                            bool normalize, bool intercept, bool verbose,
                            ts::ScalingMode scaling_mode,
                            bool use_lars_inner) {
                return new W(X, D, y, [&](auto& Xm, auto& Dm, auto& ym) {
                    return std::make_unique<lars::CTENETAug_Solver>(
                        Xm, Dm, ym, lambda2, normalize, intercept, verbose,
                        scaling_mode, use_lars_inner);
                });
            }),
            py::arg("X"), py::arg("D"), py::arg("y"), py::arg("lambda2"),
            py::arg("normalize") = true, py::arg("intercept") = false,
            py::arg("verbose") = false,
            py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
            py::arg("use_lars_inner") = false,
            py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>());
        bind_common_solver_defs<lars::CTENETAug_Solver>(cls);
        cls.def("get_lambda2",
                [](const W& w) { return w.solver().getLambda2(); },
                "Ridge parameter of the augmentation.");
    }

    // CTIENET (native pathwise informed EN)
    {
        using W = PySolverWrap<lars::CTIENET_Solver>;
        py::class_<W> cls(m_lars, "CTIENET_Solver",
            "Native pathwise complex informed elastic net (group penalty "
            "(l2/2) sum_m |1_m^H beta|^2 / p_m; groups 0-based contiguous).");
        cls.def(py::init([](Eigen::Ref<Eigen::MatrixXcd> X,
                            Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y, double lambda2,
                            const Eigen::VectorXi& groups,
                            bool normalize, bool intercept, bool verbose,
                            ts::ScalingMode scaling_mode) {
                return new W(X, D, y, [&](auto& Xm, auto& Dm, auto& ym) {
                    return std::make_unique<lars::CTIENET_Solver>(
                        Xm, Dm, ym, lambda2, groups, normalize, intercept,
                        verbose, scaling_mode);
                });
            }),
            py::arg("X"), py::arg("D"), py::arg("y"), py::arg("lambda2"),
            py::arg("groups"),
            py::arg("normalize") = true, py::arg("intercept") = false,
            py::arg("verbose") = false,
            py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
            py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>());
        bind_common_solver_defs<lars::CTIENET_Solver>(cls);
        cls.def("get_lambda2",
                [](const W& w) { return w.solver().getLambda2(); },
                "Group-penalty parameter.")
           .def("get_groups",
                [](const W& w) { return w.solver().getGroups(); },
                "Group assignment (0-based, length p).");
    }

    // CTIENET_AUG (Theorem-1 group-augmented wrapper)
    {
        using W = PySolverWrap<lars::CTIENETAug_Solver>;
        py::class_<W> cls(m_lars, "CTIENETAug_Solver",
            "Group-augmented complex informed elastic net (inner CT-LASSO "
            "on [X; B], B(m,j) = sqrt(l2)/sqrt(p_m)); equivalent to "
            "CTIENET_Solver.");
        cls.def(py::init([](Eigen::Ref<Eigen::MatrixXcd> X,
                            Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y, double lambda2,
                            const Eigen::VectorXi& groups,
                            bool normalize, bool intercept, bool verbose,
                            ts::ScalingMode scaling_mode,
                            bool use_lars_inner) {
                return new W(X, D, y, [&](auto& Xm, auto& Dm, auto& ym) {
                    return std::make_unique<lars::CTIENETAug_Solver>(
                        Xm, Dm, ym, lambda2, groups, normalize, intercept,
                        verbose, scaling_mode, use_lars_inner);
                });
            }),
            py::arg("X"), py::arg("D"), py::arg("y"), py::arg("lambda2"),
            py::arg("groups"),
            py::arg("normalize") = true, py::arg("intercept") = false,
            py::arg("verbose") = false,
            py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
            py::arg("use_lars_inner") = false,
            py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>());
        bind_common_solver_defs<lars::CTIENETAug_Solver>(cls);
        cls.def("get_lambda2",
                [](const W& w) { return w.solver().getLambda2(); },
                "Group-penalty parameter.")
           .def("get_groups",
                [](const W& w) { return w.solver().getGroups(); },
                "Group assignment (0-based, length p).");
    }

    // CTOMP (greedy family, own submodule)
    py::module m_omp = m.def_submodule("omp_based",
                                       "OMP-based terminating solvers");
    {
        using W = PySolverWrap<omp::CTOMP_Solver>;
        py::class_<W> cls(m_omp, "CTOMP_Solver",
            "Complex terminating orthogonal matching pursuit (greedy "
            "selection by |x^H r|, full complex LS refit per step; "
            "exchangeable tie-break support).");
        cls.def(py::init([](Eigen::Ref<Eigen::MatrixXcd> X,
                            Eigen::Ref<Eigen::MatrixXcd> D,
                            Eigen::Ref<Eigen::VectorXcd> y,
                            bool normalize, bool intercept, bool verbose,
                            ts::ScalingMode scaling_mode) {
                return new W(X, D, y, [&](auto& Xm, auto& Dm, auto& ym) {
                    return std::make_unique<omp::CTOMP_Solver>(
                        Xm, Dm, ym, normalize, intercept, verbose,
                        omp::SolverTypeOMPBased::CTOMP, scaling_mode);
                });
            }),
            py::arg("X"), py::arg("D"), py::arg("y"),
            py::arg("normalize") = true, py::arg("intercept") = false,
            py::arg("verbose") = false,
            py::arg("scaling_mode") = ts::ScalingMode::ZSCORE,
            py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>());
        bind_common_solver_defs<omp::CTOMP_Solver>(cls);
    }
}

#endif /* CTREX_PYTHON_CTSOLVER_BINDINGS_HPP */
