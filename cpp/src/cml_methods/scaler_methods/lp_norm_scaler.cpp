// ===================================================================================
// lp_norm_scaler.cpp
// ===================================================================================
/**
 * @file lp_norm_scaler.cpp
 *
 * @brief The statistic of the Lp-norm scaler.
 */
// ===================================================================================

// std includes
#include <cmath>
#include <stdexcept>

// ml_methods includes
#include <cml_methods/scaler_methods/lp_norm_scaler.hpp>

// ===================================================================================

namespace ctrex::ml_methods::scaler_methods {

// ===================================================================================

LpNormScaler::LpNormScaler(NormType norm_type, bool center, bool scale, int n_threads)
    : DataTransformer("LpNormScaler", center, scale, n_threads), norm_type_(norm_type) {
    if (norm_type != NormType::L1 && norm_type != NormType::L2) {
        throw std::invalid_argument("LpNormScaler: unknown norm_type.");
    }
}


double LpNormScaler::compute_scale_stat(const Eigen::Ref<const ct::VectorXcd>& col, ct::Scalar center) const {
    const auto centered = (col.array() - center).matrix();
    if (norm_type_ == NormType::L1) { return centered.lpNorm<1>(); }
    const double squared_norm = centered.squaredNorm();
    if (is_squared_norm_accurate(squared_norm, col.size())) { return std::sqrt(squared_norm); }
    // The squares leave the range of a double for entries above about 1e154 or below about 1e-154
    return centered.stableNorm();
}

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */
