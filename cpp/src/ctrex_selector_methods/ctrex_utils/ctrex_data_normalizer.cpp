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
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

// trex includes
#include <ctrex_selector_methods/ctrex_utils/ctrex_data_normalizer.hpp>

// utils includes
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/logging/logger.hpp>
#include <ctrex_utils/openmp/utils_openmp.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer
namespace ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer {

// ===================================================================================

namespace {

namespace fpc = ctrex::ctrex_utils::fp_classify;

/** @brief z-score divides by sample SD = ||x_c|| / sqrt(n-1); L2 divides by
 *  the norm itself (factor 1). Falls back to L2 if n < 2. */
double sdFactor(Eigen::Index n, ScalingMode mode) {
    return (mode == ScalingMode::ZSCORE && n > 1)
        ? std::sqrt(static_cast<double>(n - 1))
        : 1.0;
}

/** @brief Returns the first row whose real or imaginary part is not finite,
 *  or -1 when every entry is finite (bit-based test, safe under fast-math). */
template <typename Column>
Eigen::Index firstNonFinite(const Column& col) {
    for (Eigen::Index i = 0; i < col.size(); ++i) {
        if (!fpc::isfinite(col(i))) { return i; }
    }
    return -1;
}

} // namespace


Eigen::Index validateX(const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
                       bool center,
                       double eps,
                       ScalingMode mode,
                       const char* owner) {
    const Eigen::Index p = X.cols();
    const Eigen::Index n = X.rows();
    const double sd_factor = sdFactor(n, mode);

    // The lowest failing column wins, so the message does not depend on the
    // thread schedule. ScalingMode::NONE also counts the columns whose norm
    // leaves the loose unit-L2 band [0.25, 4] (z-scored or raw-amplitude data).
    Eigen::Index bad_col = -1;
    Eigen::Index bad_row = -1;
    Eigen::Index dead_col = -1;
    double dead_value = 0.0;
    Eigen::Index stray_columns = 0;

    #pragma omp parallel for if (p > 100) reduction(+ : stray_columns)
    for (Eigen::Index j = 0; j < p; ++j) {
        const auto col = X.col(j);
        const Eigen::Index row = firstNonFinite(col);
        if (row >= 0) {
            #pragma omp critical(ctrex_validate_x)
            {
                if (bad_col < 0 || j < bad_col) { bad_col = j; bad_row = row; }
            }
            continue;
        }

        // Working norm: of the centered column when centering is on, of the
        // raw column otherwise; the dead test reads the scale divisor (the
        // norm itself under NONE, where the divisor is 1).
        const ctrex::ctrex_utils::types::Scalar mean_j =
            center ? col.mean() : ctrex::ctrex_utils::types::Scalar(0.0, 0.0);
        const double norm_j = std::sqrt((col.array() - mean_j).abs2().sum());
        const double dead_j = (mode == ScalingMode::NONE) ? norm_j : norm_j / sd_factor;
        if (dead_j < eps) {
            #pragma omp critical(ctrex_validate_x)
            {
                if (dead_col < 0 || j < dead_col) { dead_col = j; dead_value = dead_j; }
            }
        } else if (mode == ScalingMode::NONE && (norm_j < 0.25 || norm_j > 4.0)) {
            ++stray_columns;
        }
    }

    if (bad_col >= 0) {
        std::ostringstream msg;
        msg.imbue(std::locale::classic());
        msg << owner << ": X(" << bad_row << ", " << bad_col
            << ") is not finite (NaN or Inf in the real or imaginary part; 0-based indices). "
               "The design matrix must be finite: clean or impute column " << bad_col << ".";
        throw std::invalid_argument(msg.str());
    }
    if (dead_col >= 0) {
        const char* quantity = (mode == ScalingMode::ZSCORE) ? "sample SD" : "L2 norm";
        std::ostringstream msg;
        msg.imbue(std::locale::classic());
        if (center) {
            msg << owner << ": column " << dead_col << " (0-based) of X is constant: centering "
                   "(ctrl.center = true) annihilates it (centered " << quantity << " " << dead_value
                << " < eps " << eps << "), and a zero column cannot be selected. Remove it from X, or "
                   "keep ctrl.center = false for an intercept-free model, where a constant atom is a "
                   "legitimate column.";
        } else {
            msg << owner << ": column " << dead_col << " (0-based) of X is zero (" << quantity << " "
                << dead_value << " < eps " << eps << "), and a zero column cannot be selected. "
                   "Remove it from X.";
        }
        throw std::invalid_argument(msg.str());
    }
    return stray_columns;
}


void normalizeX(Eigen::Ref<ctrex::ctrex_utils::types::MatrixXcd> X,
                NormalizationParams& params,
                bool center,
                double eps,
                ScalingMode mode,
                const char* owner) {
    // Pass 1: validation on the untouched matrix, so X keeps its bits when
    // it throws (non-finite entry or dead column).
    const Eigen::Index stray_columns = validateX(X, center, eps, mode, owner);

    const Eigen::Index p = X.cols();
    const Eigen::Index n = X.rows();
    const double sd_factor = sdFactor(n, mode);

    params.X_means.resize(p);
    params.X_scales.resize(p);

    // Pass 2: optional centering -> scale divisor -> divide. Pass 1 refused
    // every dead column, so every divisor is positive.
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
        //   NONE   -> 1  (columns untouched; contract check on ||x||)
        const double norm_j = std::sqrt(X.col(j).squaredNorm());
        const double scale_j =
            (mode == ScalingMode::NONE) ? 1.0 : norm_j / sd_factor;
        params.X_scales(j) = scale_j;

        X.col(j) /= scale_j;
    }

    // ScalingMode::NONE contract tripwire (user-managed scaling): the dummy
    // blocks follow the unit-L2 standard, so the design columns should be
    // unit-L2-commensurate.
    if (stray_columns > 0) {
        CTREX_WARN("ScalingMode::NONE: " << stray_columns << " of " << p
                   << " design columns have L2 norms outside [0.25, 4]. "
                   "The dummy blocks follow the unit-L2 standard, so the "
                   "user-managed design should be unit-L2-commensurate "
                   "(for z-scored data use ScalingMode::ZSCORE instead).");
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
             bool center, const char* owner) {
    const Eigen::Index row = firstNonFinite(y);
    if (row >= 0) {
        throw std::invalid_argument(
            std::string(owner) + ": y(" + std::to_string(row) +
            ") is not finite (NaN or Inf in the real or imaginary part; 0-based index).");
    }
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
