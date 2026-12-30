// =============================================================================
// solver_preprocessing.cpp
// =============================================================================
/**
 * @brief Implementation (.cpp) file for complex solver preprocessing utilities.
 */
// =============================================================================

// std includes
#include <algorithm>
#include <cmath>

// ctsolvers includes
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>

// =============================================================================

// Embedded into ctrex::ctsolvers::ad::solver_utils::preprocessing namespace
namespace ctrex::ctsolvers::ad::solver_utils::preprocessing {

// ============================================================================

namespace {

/** @brief The largest relative error of one rounded sum of doubles, half the machine epsilon. */
constexpr double rounding_unit = 0x1p-53;

}  // namespace

// Implementation of preprocessing functions

void preprocess_mat_statistics(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
    bool center,
    bool normalize,
    double eps,
    ctrex::cutils::types::VectorXcd& X_means,
    ctrex::cutils::types::VectorXd& X_scales,
    std::vector<std::size_t>& dropped_indices,
    CTSolverScalingMode mode,
    int n_threads
) {
    Eigen::Index nrows = X.rows();
    Eigen::Index pcols = X.cols();
    [[maybe_unused]] const int nt = n_threads > 1 ? n_threads : 1;

    if (center) X_means.resize(pcols);
    if (normalize) X_scales.resize(pcols);

    // For z-score scaling the column divisor is the magnitude-based sample
    // standard deviation (= L2-norm / sqrt(n - 1)); this factor is identical
    // for every column, so it is computed once. For unit-L2 scaling it is 1.
    const double sd_factor =
        (mode == CTSolverScalingMode::ZSCORE && nrows > 1)
            ? std::sqrt(static_cast<double>(nrows - 1))
            : 1.0;

    // Single parallel region to minimize thread-spawning overhead. The column
    // reductions and scalings inside never run on Eigen's own threads (Eigen
    // threads only its matrix products), so Eigen's process-wide thread count
    // is left alone: a write here would race when a caller's team runs this.
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        ctrex::cutils::openmp::team_probe::record();

        // --------------------------------------------------------------------
        // Phase 1: Centering (complex column means)
        // --------------------------------------------------------------------
        if (center) {
            #pragma omp for schedule(static)
            for (Eigen::Index j = 0; j < pcols; ++j) {
                X_means(j) = X.col(j).mean();
            }

            #pragma omp for schedule(static)
            for (Eigen::Index j = 0; j < pcols; ++j) {
                X.col(j).array() -= X_means(j);
            }
        }

        // --------------------------------------------------------------------
        // Phase 2: Test for variation, normalization (real magnitude-based divisors)
        // --------------------------------------------------------------------
        if (center || normalize) {
            // Thread-local buffer to avoid critical section bottleneck
            std::vector<std::size_t> thread_dropped;

            // NOTE: no `nowait` here — the implicit barrier guarantees that all
            // reads of dropped_indices (dedupe check below) complete before any
            // thread mutates it in the critical merge section.
            #pragma omp for schedule(static)
            for (Eigen::Index j = 0; j < pcols; ++j) {
                double norm_j = X.col(j).norm();  // sqrt(sum |x|^2)

                // Bound below which a column has no variation. Without centering that is a zero column.
                // After centering a constant column keeps the rounding error of its mean in every entry, up
                // to n * 2^-53 * |mean|, so its norm reaches n^1.5 * 2^-53 * |mean|. This bound does not
                // depend on the tolerance, which adds eps * n * |mean|.
                const double rows = static_cast<double>(nrows);
                double min_norm = eps * std::sqrt(rows);
                if (center) {
                    const double mean_modulus = std::abs(X_means(j));
                    min_norm = std::max({min_norm, eps * rows * mean_modulus,
                                         rounding_unit * rows * std::sqrt(rows) * mean_modulus});
                }

                // The drop test is on the raw L2-norm (variance proxy) and is
                // independent of the scaling mode. The stored divisor, however,
                // is expressed in the selected mode (norm for L2, SD for ZSCORE).
                double used_norm;
                if (norm_j < min_norm) {
                    used_norm = min_norm; // Prevent division by zero

                    // Only add to dropped if it isn't already there
                    // (useful if called multiple times or pre-populated)
                    if (std::ranges::find(dropped_indices, j) == dropped_indices.end()) {
                        thread_dropped.push_back(static_cast<std::size_t>(j));
                    }
                } else {
                    used_norm = norm_j;
                }

                // Scale column (real divisor on complex column)
                if (normalize) {
                    X_scales(j) = used_norm / sd_factor;
                    X.col(j) /= X_scales(j);
                }
            }

            // Merge thread-local drops safely
            if (!thread_dropped.empty()) {
                #pragma omp critical
                {
                    dropped_indices.insert(
                        dropped_indices.end(),
                        thread_dropped.begin(),
                        thread_dropped.end()
                    );
                }
            }
        }
    } // End of #pragma omp parallel

    // Ensure dropped indices are sorted for consistent downstream logic (C++20)
    if ((center || normalize) && !dropped_indices.empty()) {
        std::ranges::sort(dropped_indices);
    }
}


void restore_mat_statistics(
    Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
    bool centered,
    const ctrex::cutils::types::VectorXcd& X_means,
    bool normalized,
    const ctrex::cutils::types::VectorXd& X_scales,
    int n_threads
) {
    Eigen::Index pcols = X.cols();
    [[maybe_unused]] const int nt = n_threads > 1 ? n_threads : 1;

    // Un-scale
    if (normalized) {
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (Eigen::Index j = 0; j < pcols; ++j) {
            X.col(j) *= X_scales(j);
        }
    }

    // Un-center
    if (centered) {
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (Eigen::Index j = 0; j < pcols; ++j) {
            X.col(j).array() += X_means(j);
        }
    }
}


bool center_response(Eigen::Ref<ctrex::cutils::types::VectorXcd> y,
                     ctrex::cutils::types::Scalar& y_mean, double eps) {
    y_mean = y.mean();
    y.array() -= y_mean;

    // The bound of a column without variation in preprocess_mat_statistics(), without its absolute part
    const double rows = static_cast<double>(y.size());
    const double min_norm = std::max(eps * rows, rounding_unit * rows * std::sqrt(rows)) * std::abs(y_mean);
    if (y.norm() < min_norm) {
        y.setZero();
        return false;
    }
    return true;
}


void restore_response(Eigen::Ref<ctrex::cutils::types::VectorXcd> y,
                     ctrex::cutils::types::Scalar y_mean) {
    y.array() += y_mean;
}


// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::solver_utils::preprocessing */
