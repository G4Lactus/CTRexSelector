// ===================================================================================
// smoke.cpp
// ===================================================================================
/** @file smoke.cpp
 *  @brief A consumer of the installed library: one header of each module and one selection.
 *  @details The check is structural: the run ends, and its results have the expected shapes. */
// ===================================================================================

// std includes
#include <cstdio>

// Eigen includes
#include <Eigen/Dense>

// CTRexSelector includes
#include <cmetrics/metrics.hpp>
#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/version.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

// ===================================================================================

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace datagen = ctrex::utils::datageneration::datagen;

int main() {
    constexpr Eigen::Index n = 80;
    constexpr Eigen::Index p = 20;

    datagen::SyntheticDataConfig config;
    config.n_actives = 3;
    config.snr = 5.0;
    auto data = datagen::generate_data(n, p, 42U, config);

    tc::CTRexControl control;
    control.K = 5;
    control.seed = 42;
    control.verbose = false;
    Eigen::Map<ct::MatrixXcd> X(data.X.data(), n, p);
    Eigen::Map<ct::VectorXcd> y(data.y.data(), n);
    tc::CTRexSelector selector(X, y, 0.2, control);
    const auto result = selector.select();

    const bool ok = result.T_stop >= 1 && result.selected_var.size() == p;
    std::printf("smoke: version %s, T_stop %zu, selected %zu of %td, %s\n", ctrex::utils::library_version().c_str(),
                static_cast<std::size_t>(result.T_stop), result.selected_indices.size(), p,
                ok ? "ok" : "WRONG SHAPE");
    return ok ? 0 : 1;
}
