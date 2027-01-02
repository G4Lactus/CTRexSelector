// ===================================================================================
// z_score_scaler.cpp
// ===================================================================================
/**
 * @file z_score_scaler.cpp
 *
 * @brief The statistic of the z-score scaler and the number of rows that it needs.
 */
// ===================================================================================

// std includes
#include <cmath>
#include <stdexcept>

// ml_methods includes
#include <cml_methods/scaler_methods/z_score_scaler.hpp>

// ===================================================================================

namespace ctrex::ml_methods::scaler_methods {

// ===================================================================================

double ZScoreScaler::compute_scale_stat(const Eigen::Ref<const ct::VectorXcd>& col, ct::Scalar center) const {
    const auto centered = (col.array() - center).matrix();
    const auto denominator = static_cast<double>(col.size() - 1);
    const double squared_norm = centered.squaredNorm();
    if (is_squared_norm_accurate(squared_norm, col.size())) { return std::sqrt(squared_norm / denominator); }
    // The squares leave the range of a double for entries above about 1e154 or below about 1e-154
    return centered.stableNorm() / std::sqrt(denominator);
}


void ZScoreScaler::check_fit_preconditions(Eigen::Index n_rows) const {
    if (get_scale() && n_rows < 2) {
        throw std::invalid_argument(
            get_name() + ": fit(): the number of rows of X must be >= 2 with scale on, because the standard "
            "deviation divides by n - 1. Got: " + std::to_string(n_rows));
    }
}

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */
