// ============================================================================
// ctrex_gvs_bindings.hpp
// ============================================================================
/**
 * @file ctrex_gvs_bindings.hpp
 *
 * @brief pybind11 bindings for the GVS (grouped variable selection) Complex
 * T-Rex selector: enums, control parameters, GVSInfo, and the wrapper.
 */
// ============================================================================
#ifndef CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP
#define CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP

#include <memory>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ctrex_selector_methods/ctrex_gvs/ctrex_gvs.hpp>

#include "ctrex_core_bindings.hpp"

namespace py = pybind11;

// ============================================================================
// Wrapper: merges the separate ctrex_control into the nested ctrex_ctrl field
// ============================================================================
class PyCTRexGVSSelector : public PyCTRexSelector {
public:
    PyCTRexGVSSelector(
        Eigen::Ref<Eigen::MatrixXcd> X,
        Eigen::Ref<Eigen::VectorXcd> y,
        double tFDR,
        const ctrex::ctrex_selector_methods::ctrex_gvs::CTRexGVSControlParameter&
            gvs_control,
        const tc_bind::tc::CTRexControlParameter& ctrex_control,
        long seed,
        bool verbose) {
        makeMaps(X, y);
        auto gvs_ctrl = gvs_control;
        gvs_ctrl.ctrex_ctrl = ctrex_control;
        selector_ = std::make_unique<
            ctrex::ctrex_selector_methods::ctrex_gvs::CTRexGVSSelector>(
            *X_map_, *y_map_, tFDR, gvs_ctrl, seed, verbose);
    }

    const ctrex::ctrex_selector_methods::ctrex_gvs::GVSInfo& getGVSInfo() const {
        return static_cast<
                   const ctrex::ctrex_selector_methods::ctrex_gvs::CTRexGVSSelector*>(
                   selector_.get())
            ->getGVSInfo();
    }
};


inline void bind_ctrex_gvs(py::module& m) {
    namespace tg = ctrex::ctrex_selector_methods::ctrex_gvs;
    namespace hac = ctrex::ctrex_ml_methods::clustering::hierarchical;

    // ------------------------------------------------------------------
    // Enums
    // ------------------------------------------------------------------
    py::enum_<tg::GVSType>(m, "GVSType", "GVS penalty flavor.")
        .value("cEN", tg::GVSType::cEN,
               "Complex Elastic Net (ridge penalty in the solver).")
        .value("cIEN", tg::GVSType::cIEN,
               "Complex Informed Elastic Net (group penalty in the solver).")
        .export_values();

    py::enum_<tg::ENSolverType>(m, "ENSolverType",
            "Solver realizing the cEN penalty.")
        .value("CTENET", tg::ENSolverType::CTENET,
               "Native Gram-modification CT-LARS-EN (default).")
        .value("CTENET_AUG", tg::ENSolverType::CTENET_AUG,
               "Row-augmented wrapper (inner CT-LASSO).")
        .export_values();

    py::enum_<tg::IENSolverType>(m, "IENSolverType",
            "Solver realizing the cIEN penalty.")
        .value("CTIENET", tg::IENSolverType::CTIENET,
               "Native pathwise CT-LARS-IEN.")
        .value("CTIENET_AUG", tg::IENSolverType::CTIENET_AUG,
               "Theorem-1 group-augmented wrapper (default).")
        .export_values();

    py::enum_<tg::LambdaSelectionMethod>(m, "LambdaSelectionMethod",
            "Oracle for the auto-selected L2 penalty lambda_2.")
        .value("RidgeCV_1SE", tg::LambdaSelectionMethod::RidgeCV_1SE,
               "Complex ridge CV lambda_1se (R CTrex default).")
        .value("EnetCCD_1SE", tg::LambdaSelectionMethod::EnetCCD_1SE,
               "Complex glmnet-CCD ridge CV lambda.1se, LARS-scaled by p/2.")
        .value("EnetCCD_min", tg::LambdaSelectionMethod::EnetCCD_min,
               "Complex glmnet-CCD ridge CV lambda.min, LARS-scaled by p/2.")
        .export_values();

    // NOTE: the clustering LinkageMethod enum is bound in ml_methods; the
    // control parameter below references it directly.

    // ------------------------------------------------------------------
    // Control parameters and GVSInfo
    // ------------------------------------------------------------------
    py::class_<tg::CTRexGVSControlParameter>(m, "CTRexGVSControlParameter",
            "Control parameters of the GVS Complex T-Rex selector (the "
            "nested base control is supplied separately at construction).")
        .def(py::init<>())
        .def_readwrite("gvs_type", &tg::CTRexGVSControlParameter::gvs_type,
                       "Penalty flavor (default cEN).")
        .def_readwrite("en_solver", &tg::CTRexGVSControlParameter::en_solver,
                       "cEN solver realization (default native CTENET).")
        .def_readwrite("ien_solver",
                       &tg::CTRexGVSControlParameter::ien_solver,
                       "cIEN solver realization (default CTIENET_AUG).")
        .def_readwrite("aug_use_lars_inner",
                       &tg::CTRexGVSControlParameter::aug_use_lars_inner,
                       "AUG wrappers: pure CT-LARS inner solver.")
        .def_readwrite("prior_groups",
                       &tg::CTRexGVSControlParameter::prior_groups,
                       "Optional flat prior cluster labels (length p, "
                       "0-based contiguous); empty = auto-cluster (HAC).")
        .def_readwrite("hc_linkage", &tg::CTRexGVSControlParameter::hc_linkage,
                       "Clustering linkage (default Single).")
        .def_readwrite("corr_max", &tg::CTRexGVSControlParameter::corr_max,
                       "Tree cut at height 1 - corr_max (default 0.5).")
        .def_readwrite("lambda_2", &tg::CTRexGVSControlParameter::lambda_2,
                       "L2 penalty; negative = auto via the lambda oracle.")
        .def_readwrite("lambda_method",
                       &tg::CTRexGVSControlParameter::lambda_method,
                       "Oracle used when lambda_2 < 0.")
        .def_readwrite("cv_epsilon", &tg::CTRexGVSControlParameter::cv_epsilon,
                       "Ridge CV grid ratio (default 1e-3).")
        .def_readwrite("cv_L", &tg::CTRexGVSControlParameter::cv_L,
                       "Ridge CV grid density (default 100).")
        .def_readwrite("cv_nfolds", &tg::CTRexGVSControlParameter::cv_nfolds,
                       "Ridge CV folds (default 10).")
        .def_readwrite("cv_seed", &tg::CTRexGVSControlParameter::cv_seed,
                       "Seed for the CV fold permutation; negative = derive "
                       "from the selector seed.");

    py::class_<tg::GVSInfo>(m, "GVSInfo",
            "GVS diagnostics (valid after select()).")
        .def_readonly("lambda2_used", &tg::GVSInfo::lambda2_used,
                      "L2 penalty actually used (given or CV-selected).")
        .def_readonly("max_clusters", &tg::GVSInfo::max_clusters,
                      "Number of clusters at the cut.")
        .def_readonly("cluster_sizes", &tg::GVSInfo::cluster_sizes,
                      "Cluster sizes (cluster order).")
        .def_readonly("cluster_labels", &tg::GVSInfo::cluster_labels,
                      "Per-variable cluster labels in [1, max_clusters].");

    // ------------------------------------------------------------------
    // Selector
    // ------------------------------------------------------------------
    py::class_<PyCTRexGVSSelector, PyCTRexSelector>(m, "CTRexGVSSelector",
            "Complex T-Rex selector with grouped variable selection "
            "(coherence clustering + cEN/cIEN row augmentation).")
        .def(py::init<Eigen::Ref<Eigen::MatrixXcd>, Eigen::Ref<Eigen::VectorXcd>,
                      double, const tg::CTRexGVSControlParameter&,
                      const tc_bind::tc::CTRexControlParameter&, long, bool>(),
             py::arg("X"), py::arg("y"), py::arg("tFDR") = 0.1,
             py::arg("gvs_control") = tg::CTRexGVSControlParameter(),
             py::arg("ctrex_control") = tc_bind::tc::CTRexControlParameter(),
             py::arg("seed") = -1, py::arg("verbose") = true,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("getGVSInfo", &PyCTRexGVSSelector::getGVSInfo,
             py::return_value_policy::copy,
             "GVS diagnostics (lambda_2 used, clusters).");
}

#endif /* CTREX_PYTHON_CTREX_GVS_BINDINGS_HPP */
