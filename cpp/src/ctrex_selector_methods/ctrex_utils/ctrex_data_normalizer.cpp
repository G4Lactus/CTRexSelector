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


void normalizeX(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
                NormalizationParams& params,
                bool center,
                double eps,
                ScalingMode mode) {
    const Eigen::Index p = X.cols();
    const Eigen::Index n = X.rows();
    const double sd_factor = sdFactor(n, mode);

    params.X_means.resize(p);
    params.X_scales.resize(p);

    #pragma omp parallel for if (p > 100)
    for (Eigen::Index j = 0; j < p; ++j) {
        // Optional centering (intercept absorption); zero mean stored
        // otherwise so denormalizeX inverts both variants uniformly.
        if (center) {
            const ctrex::ctrex_utils::types::Scalar mean_j = X.col(j).mean();
            params.X_means(j) = mean_j;
            X.col(j).array() -= mean_j;
        } else {
            params.X_means(j) = ctrex::ctrex_utils::types::Scalar(0.0, 0.0);
        }

        // Scale divisor:
        //   L2     -> ||x||
        //   ZSCORE -> ||x|| / sqrt(n-1)  (magnitude-based sample SD)
        //   NONE   -> 1
        double scale_j = (mode == ScalingMode::NONE)
            ? 1.0
            : std::sqrt(X.col(j).squaredNorm() / (sd_factor * sd_factor));

        if (scale_j < eps) {
            // Deliberately NOT gated on verbose: a (near-)zero column is a
            // dead predictor — it can never be selected, and it is almost
            // always an upstream modeling accident (a constant atom killed
            // by centering, here or before the call).
            #pragma omp critical
            {
                CTREX_WARN("Column " << j << " has near-zero scale ("
                           << scale_j << "). Setting scale to 1.0 to "
                           "avoid division by zero; the column is a dead "
                           "predictor."
                           << (center ? " A constant column becomes zero "
                                        "under centering — is ctrl.center "
                                        "intended?" : ""));
            }
            scale_j = 1.0;
        }
        params.X_scales(j) = scale_j;

        X.col(j) /= scale_j;
    }
}


void normalizeMatrix(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> M,
                     bool center,
                     double eps,
                     bool verbose,
                     ScalingMode mode) {
    const Eigen::Index p = M.cols();
    const Eigen::Index n = M.rows();
    const double sd_factor = sdFactor(n, mode);

    #pragma omp parallel for if (p > 100)
    for (Eigen::Index j = 0; j < p; ++j) {
        if (center) {
            M.col(j).array() -= M.col(j).mean();
        }

        double scale_j = (mode == ScalingMode::NONE)
            ? 1.0
            : std::sqrt(M.col(j).squaredNorm() / (sd_factor * sd_factor));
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


void centerY(ctrex::ctrex_utils::types::VectorXcd& y, NormalizationParams& params,
             bool center) {
    if (!center) {
        params.y_mean = ctrex::ctrex_utils::types::Scalar(0.0, 0.0);
        return;
    }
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
