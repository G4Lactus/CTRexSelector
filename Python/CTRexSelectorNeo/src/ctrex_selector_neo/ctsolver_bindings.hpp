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

#include <ctsolvers/linear_model/lars_based/ctlars_solver.hpp>
#include <ctsolvers/ctsolver_base.hpp>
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
}

#endif /* CTREX_PYTHON_CTSOLVER_BINDINGS_HPP */
