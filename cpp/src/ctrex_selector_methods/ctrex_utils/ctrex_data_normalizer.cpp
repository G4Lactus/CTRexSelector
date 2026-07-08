// ===================================================================================
// ctrex_data_normalizer.cpp
// ===================================================================================
/**
 * @file ctrex_data_normalizer.cpp
 *
 * @brief Implementation of the in-place complex data normalization.
 */
// ===================================================================================

// std includes
#include <cmath>

// trex includes
#include <ctrex_selector_methods/ctrex_utils/ctrex_data_normalizer.hpp>

// utils includes
#include <ctrex_utils/logging/logger.hpp>
#include <ctrex_utils/openmp/utils_openmp.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer
namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer {

// ===================================================================================

namespace {

/** @brief z-score divides by sample SD = ||x_c|| / sqrt(n-1); L2 divides by
 *  the norm itself (factor 1). Falls back to L2 if n < 2. */
double sdFactor(Eigen::Index n, ScalingMode mode) {
    return (mode == ScalingMode::ZSCORE && n > 1)
        ? std::sqrt(static_cast<double>(n - 1))
        : 1.0;
}

} // namespace


void centerAndNormalizeX(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
                         NormalizationParams& params,
                         double eps,
                         bool verbose,
                         ScalingMode mode) {
    const Eigen::Index p = X.cols();
    const Eigen::Index n = X.rows();
    const double sd_factor = sdFactor(n, mode);

    params.X_means.resize(p);
    params.X_scales.resize(p);

    #pragma omp parallel for if (p > 100)
    for (Eigen::Index j = 0; j < p; ++j) {
        // Complex column mean, then center
        const ctrex::ctrex_utils::types::Scalar mean_j = X.col(j).mean();
        params.X_means(j) = mean_j;
        X.col(j).array() -= mean_j;

        // Scale divisor of the centered column:
        //   L2     -> ||x_c||
        //   ZSCORE -> ||x_c|| / sqrt(n-1)  (magnitude-based sample SD)
        double scale_j = std::sqrt(X.col(j).squaredNorm() / (sd_factor * sd_factor));

        if (scale_j < eps) {
            if (verbose) {
                #pragma omp critical
                {
                    CTREX_WARN("Column " << j << " has near-zero scale ("
                               << scale_j << "). Setting scale to 1.0 to "
                               "avoid division by zero.");
                }
            }
            scale_j = 1.0;
        }
        params.X_scales(j) = scale_j;

        X.col(j) /= scale_j;
    }
}


void centerAndNormalizeMatrix(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> M,
                              double eps,
                              bool verbose,
                              ScalingMode mode) {
    const Eigen::Index p = M.cols();
    const Eigen::Index n = M.rows();
    const double sd_factor = sdFactor(n, mode);

    #pragma omp parallel for if (p > 100)
    for (Eigen::Index j = 0; j < p; ++j) {
        M.col(j).array() -= M.col(j).mean();

        double scale_j = std::sqrt(M.col(j).squaredNorm() / (sd_factor * sd_factor));
        if (scale_j < eps) {
            if (verbose) {
                #pragma omp critical
                {
                    CTREX_WARN("Column " << j << " has near-zero scale. "
                               "Skipping normalization.");
                }
            }
            scale_j = 1.0;
        }
        M.col(j) /= scale_j;
    }
}


void denormalizeX(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
                  const NormalizationParams& params) {
    const Eigen::Index p = X.cols();

    #pragma omp parallel for schedule(static) if (p > 100)
    for (Eigen::Index j = 0; j < p; ++j) {
        X.col(j) *= params.X_scales(j);
        X.col(j).array() += params.X_means(j);
    }
}


void centerY(ctrex::ctrex_utils::types::VectorXcd& y, NormalizationParams& params) {
    const ctrex::ctrex_utils::types::Scalar y_mean = y.mean();
    params.y_mean = y_mean;
    y.array() -= y_mean;
}


void decenterY(ctrex::ctrex_utils::types::VectorXcd& y,
               const NormalizationParams& params) {
    y.array() += params.y_mean;
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer */
