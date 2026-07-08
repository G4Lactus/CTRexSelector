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
#include <ctsolvers/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <ctrex_utils/openmp/utils_openmp.hpp>

// =============================================================================

// Embedded into ctrex::ctsolvers::solver_utils::preprocessing namespace
namespace ctrex::ctsolvers::solver_utils::preprocessing {

// ============================================================================

// Implementation of preprocessing functions

void preprocessMatStatistics(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    bool center,
    bool normalize,
    double eps,
    ctrex::ctrex_utils::types::VectorXcd& meansx,
    ctrex::ctrex_utils::types::VectorXd& normsx,
    std::vector<std::size_t>& dropped_indices,
    ScalingMode mode
) {
    Eigen::Index nrows = X.rows();
    Eigen::Index pcols = X.cols();

    if (center) meansx.resize(pcols);
    if (normalize) normsx.resize(pcols);

    // For z-score scaling the column divisor is the magnitude-based sample
    // standard deviation (= L2-norm / sqrt(n - 1)); this factor is identical
    // for every column, so it is computed once. For unit-L2 scaling it is 1.
    const double sd_factor =
        (mode == ScalingMode::ZSCORE && nrows > 1)
            ? std::sqrt(static_cast<double>(nrows - 1))
            : 1.0;

    // Force Eigen single-threaded inside the OpenMP region below and restore
    // the previous global setting on exit (must not leak into the host process).
    const int prev_eigen_threads = Eigen::nbThreads();
    Eigen::setNbThreads(1);

    // Single parallel region to minimize thread-spawning overhead
    #pragma omp parallel
    {

        // --------------------------------------------------------------------
        // Phase 1: Centering (complex column means)
        // --------------------------------------------------------------------
        if (center) {
            #pragma omp for schedule(static)
            for (Eigen::Index j = 0; j < pcols; ++j) {
                meansx(j) = X.col(j).mean();
            }

            #pragma omp for schedule(static)
            for (Eigen::Index j = 0; j < pcols; ++j) {
                X.col(j).array() -= meansx(j);
            }
        }

        // --------------------------------------------------------------------
        // Phase 2: Normalization (real magnitude-based divisors)
        // --------------------------------------------------------------------
        if (normalize) {
            // Thread-local buffer to avoid critical section bottleneck
            std::vector<std::size_t> thread_dropped;

            // NOTE: no `nowait` here — the implicit barrier guarantees that all
            // reads of dropped_indices (dedupe check below) complete before any
            // thread mutates it in the critical merge section.
            #pragma omp for schedule(static)
            for (Eigen::Index j = 0; j < pcols; ++j) {
                double norm_j = X.col(j).norm();  // sqrt(sum |x|^2)

                // Scale-aware degeneracy threshold: after centering, a
                // numerically constant column keeps only rounding residue of
                // order |mean| * eps per entry; the factor nrows gives
                // headroom for error accumulation in the mean computation.
                // Without centering, the absolute floor suffices (only truly
                // zero columns are degenerate).
                double min_norm = eps * std::sqrt(static_cast<double>(nrows));
                if (center) {
                    min_norm = std::max(
                        min_norm,
                        eps * static_cast<double>(nrows) * std::abs(meansx(j)));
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

                normsx(j) = used_norm / sd_factor;

                // Scale column (real divisor on complex column)
                X.col(j) /= normsx(j);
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

    Eigen::setNbThreads(prev_eigen_threads);

    // Ensure dropped indices are sorted for consistent downstream logic (C++20)
    if (normalize && !dropped_indices.empty()) {
        std::ranges::sort(dropped_indices);
    }
}


void restoreMatStatistics(
    Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
    bool centered,
    const ctrex::ctrex_utils::types::VectorXcd& meansx,
    bool normalized,
    const ctrex::ctrex_utils::types::VectorXd& normsx
) {
    Eigen::Index pcols = X.cols();

    // Un-scale
    if (normalized) {
        #pragma omp parallel for schedule(static)
        for (Eigen::Index j = 0; j < pcols; ++j) {
            X.col(j) *= normsx(j);
        }
    }

    // Un-center
    if (centered) {
        #pragma omp parallel for schedule(static)
        for (Eigen::Index j = 0; j < pcols; ++j) {
            X.col(j).array() += meansx(j);
        }
    }
}


void centerResponse(Eigen::Ref<ctrex::ctrex_utils::types::VectorXcd> y,
                    ctrex::ctrex_utils::types::Scalar& mu_y) {
    mu_y = y.mean();
    y.array() -= mu_y;
}


void restoreResponse(Eigen::Ref<ctrex::ctrex_utils::types::VectorXcd> y,
                     ctrex::ctrex_utils::types::Scalar mu_y) {
    y.array() += mu_y;
}


// ============================================================================
} /* End of namespace ctrex::ctsolvers::solver_utils::preprocessing */
