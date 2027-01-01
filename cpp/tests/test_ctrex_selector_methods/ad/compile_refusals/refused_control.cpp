// ===================================================================================
// refused_control.cpp
// ===================================================================================
/**
 * @file refused_control.cpp
 *
 * @brief Calls that must not compile: a derived control at the plain selector. CMake
 *        builds this file once per case (CTREX_REFUSAL_CASE 1 and 2) outside the
 *        default build, and the test of a case expects the text of the guard. Case 0
 *        holds the calls that compile and belongs to the default build.
 */
// ===================================================================================

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;

#ifndef CTREX_REFUSAL_CASE
    #error "CTREX_REFUSAL_CASE is not set"
#endif

int main() {
    ct::MatrixXcd X_data = ct::MatrixXcd::Ones(10, 4);
    ct::VectorXcd y_data = ct::VectorXcd::Ones(10);
    Eigen::Map<ct::MatrixXcd> X(X_data.data(), X_data.rows(), X_data.cols());
    const Eigen::Map<ct::VectorXcd> y(y_data.data(), y_data.size());
    const tg::CTRexGVSControl gvs_control;
    const da::CTRexDAControl da_control;

#if CTREX_REFUSAL_CASE == 0
    // The control of the class, the braces and the cast base part compile
    { const tc::CTRexSelector plain(X, y, 0.1, tc::CTRexControl()); }
    { const tc::CTRexSelector braces(X, y, 0.1, {}); }
    { const tc::CTRexSelector from_gvs(X, y, 0.1, static_cast<const tc::CTRexControl&>(gvs_control)); }
    { const tc::CTRexSelector from_da(X, y, 0.1, static_cast<const tc::CTRexControl&>(da_control)); }
#elif CTREX_REFUSAL_CASE == 1
    const tc::CTRexSelector refused(X, y, 0.1, gvs_control);
#elif CTREX_REFUSAL_CASE == 2
    const tc::CTRexSelector refused(X, y, 0.1, da_control);
#else
    #error "CTREX_REFUSAL_CASE names no case"
#endif
    return 0;
}
