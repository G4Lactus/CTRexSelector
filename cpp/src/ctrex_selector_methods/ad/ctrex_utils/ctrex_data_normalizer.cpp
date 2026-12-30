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
#include <algorithm>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>

// ctsolvers includes
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/number_text.hpp>
#include <cutils/openmp/utils_openmp.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer
namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer {

// ===================================================================================

namespace {

namespace fpc = ctrex::cutils::fp_classify;

/** @brief z-score divides by sample SD = ||x_c|| / sqrt(n-1); L2 divides by
 *  the norm itself (factor 1). Falls back to L2 if n < 2. */
double sd_divisor(Eigen::Index n, ScalingMode mode) {
    return (mode == ScalingMode::ZSCORE && n > 1)
        ? std::sqrt(static_cast<double>(n - 1))
        : 1.0;
}

/** @brief Returns the first row whose real or imaginary part is not finite,
 *  or -1 when every entry is finite (bit-based test, safe under fast-math). */
template <typename Column>
Eigen::Index first_non_finite(const Column& col) {
    for (Eigen::Index i = 0; i < col.size(); ++i) {
        if (!fpc::isfinite(col(i))) { return i; }
    }
    return -1;
}

/** @brief Why a finite column of X cannot be normalized (none: it can). */
enum class ColumnDefect { NONE, ZERO, UNDERFLOW_ERROR, OVERFLOW_ERROR, CONSTANT };

/** @brief Result of the dead-column test of one finite column. */
struct ColumnCheck {
    /** @brief The defect found, none for a valid column. */
    ColumnDefect defect = ColumnDefect::NONE;
    /** @brief Centered norm over raw norm (centering only, else 0). */
    double ratio = 0.0;
    /** @brief Norm of the working column (centered when centering is on). */
    double working_norm = 0.0;
};

/** @brief Returns the dead-column test of a finite column: its squared norm
 *  must be positive and finite (else zero, underflow or overflow), and with
 *  centering the centered norm must exceed constant_column_ratio times the raw
 *  norm (else constant). Scale invariant: no absolute tolerance. */
template <typename Column>
ColumnCheck check_column(const Column& col, bool center) {
    using ctrex::cutils::types::Scalar;
    ColumnCheck check;
    const double raw_squared = col.squaredNorm();
    if (!fpc::isfinite(raw_squared)) {
        check.defect = ColumnDefect::OVERFLOW_ERROR;
        return check;
    }
    if (raw_squared == 0.0) {
        const bool all_zero = (col.array() == Scalar(0.0, 0.0)).all();
        check.defect = all_zero ? ColumnDefect::ZERO : ColumnDefect::UNDERFLOW_ERROR;
        return check;
    }
    const double raw_norm = std::sqrt(raw_squared);
    check.working_norm = raw_norm;
    if (center) {
        const Scalar mean = col.mean();
        const double centered_norm = std::sqrt((col.array() - mean).abs2().sum());
        check.ratio = centered_norm / raw_norm;
        check.working_norm = centered_norm;
        if (centered_norm <= constant_column_ratio * raw_norm) { check.defect = ColumnDefect::CONSTANT; }
    }
    return check;
}

} // namespace

static_assert(constant_column_ratio * constant_column_ratio == std::numeric_limits<double>::epsilon(),
              "constant_column_ratio is sqrt(machine epsilon)");


Eigen::Index validate_X(const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
                       bool center,
                       ScalingMode mode,
                       int n_threads,
                       const char* owner) {
    const Eigen::Index p = X.cols();

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(X.rows()) * static_cast<double>(p));

    // The lowest failing column wins, so the message does not depend on the
    // thread schedule. ScalingMode::NONE also counts the columns whose norm
    // leaves the loose unit-L2 band [0.25, 4] (z-scored or raw-amplitude data).
    Eigen::Index bad_col = -1;
    Eigen::Index bad_row = -1;
    Eigen::Index dead_col = -1;
    ColumnCheck dead_check;
    Eigen::Index stray_columns = 0;

    #pragma omp parallel for num_threads(nt) if (nt > 1) reduction(+ : stray_columns)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        const auto col = X.col(j);
        const Eigen::Index row = first_non_finite(col);
        if (row >= 0) {
            #pragma omp critical(ctrex_validate_x)
            {
                if (bad_col < 0 || j < bad_col) { bad_col = j; bad_row = row; }
            }
            continue;
        }

        const ColumnCheck check = check_column(col, center);
        if (check.defect != ColumnDefect::NONE) {
            #pragma omp critical(ctrex_validate_x)
            {
                if (dead_col < 0 || j < dead_col) { dead_col = j; dead_check = check; }
            }
        } else if (mode == ScalingMode::NONE &&
                   (check.working_norm < 0.25 || check.working_norm > 4.0)) {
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
        std::ostringstream msg;
        msg.imbue(std::locale::classic());
        switch (dead_check.defect) {
            case ColumnDefect::CONSTANT:
                msg << owner << ": column " << dead_col << " (0-based) of X is constant: centering "
                       "(center = true) annihilates it (centered norm / raw norm = "
                    << ctrex::cutils::text::number(dead_check.ratio) << ", at most sqrt(machine epsilon) = "
                    << ctrex::cutils::text::number(constant_column_ratio) << "), and a constant "
                       "column cannot be selected after centering. Remove it from X, or keep center = false "
                       "for an intercept-free model, where a constant atom is a legitimate column.";
                break;
            case ColumnDefect::UNDERFLOW_ERROR:
                msg << owner << ": the norm of column " << dead_col << " (0-based) of X underflows (its "
                       "squared norm rounds to 0 although the column has nonzero entries). Rescale the data: "
                       "multiply X by a constant.";
                break;
            case ColumnDefect::OVERFLOW_ERROR:
                msg << owner << ": the norm of column " << dead_col << " (0-based) of X overflows (its "
                       "squared norm is not finite). Rescale the data: divide X by a constant.";
                break;
            default:
                msg << owner << ": column " << dead_col << " (0-based) of X is zero (every entry is 0), "
                       "and a zero column cannot be selected. Remove it from X.";
                break;
        }
        throw std::invalid_argument(msg.str());
    }
    return stray_columns;
}


ctrex::cutils::types::VectorXcd relative_column_means(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
    int n_threads) {
    using ctrex::cutils::types::Scalar;
    const Eigen::Index p = X.cols();
    ctrex::cutils::types::VectorXcd means(p);

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(X.rows()) * static_cast<double>(p));

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        // n * mean is the column sum
        const double norm_j = std::sqrt(X.col(j).squaredNorm());
        means(j) = (norm_j > 0.0) ? Scalar(X.col(j).sum() / norm_j) : Scalar(0.0, 0.0);
    }
    return means;
}


ctrex::cutils::types::VectorXcd circularity_quotients(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
    int n_threads) {
    using ctrex::cutils::types::Scalar;
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    ctrex::cutils::types::VectorXcd quotients(p);

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(n) * static_cast<double>(p));

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        const auto col = X.col(j);

        // Three real sums over the centered column. They give a real column the quotient 1 exactly: the
        // numerator and the denominator are the same number then.
        const double mean_re = col.real().mean();
        const double mean_im = col.imag().mean();
        double sum_re_re = 0.0, sum_im_im = 0.0, sum_re_im = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double re = col(i).real() - mean_re;
            const double im = col(i).imag() - mean_im;
            sum_re_re += re * re;
            sum_im_im += im * im;
            sum_re_im += re * im;
        }

        // A zero or constant column has no pattern
        const double squared_norm = sum_re_re + sum_im_im;
        if (std::sqrt(squared_norm) <= constant_column_ratio * std::sqrt(col.squaredNorm())) {
            quotients(j) = Scalar(0.0, 0.0);
            continue;
        }
        Scalar quotient((sum_re_re - sum_im_im) / squared_norm, 2.0 * sum_re_im / squared_norm);
        const double modulus = std::sqrt(quotient.real() * quotient.real() + quotient.imag() * quotient.imag());
        if (modulus > 1.0) { quotient /= modulus; }  // rounding alone
        quotients(j) = quotient;
    }
    return quotients;
}


void shrink_column_means(Eigen::Ref<ctrex::cutils::types::MatrixXcd> M,
                        double share,
                        int n_threads) {
    if (share >= 1.0) { return; }
    const Eigen::Index p = M.cols();

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(M.rows()) * static_cast<double>(p));

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        const ctrex::cutils::types::Scalar removed = (1.0 - share) * M.col(j).mean();
        M.col(j).array() -= removed;
    }
}


void normalize_X(Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
                NormalizationParams& params,
                bool center,
                ScalingMode mode,
                int n_threads,
                const char* owner) {
    // Pass 1: validation on the untouched matrix, so X keeps its bits when
    // it throws (non-finite entry or dead column).
    const Eigen::Index stray_columns = validate_X(X, center, mode, n_threads, owner);

    const Eigen::Index p = X.cols();
    const Eigen::Index n = X.rows();
    const double sd_factor = sd_divisor(n, mode);

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(n) * static_cast<double>(p));

    params.X_means.resize(p);
    params.X_scales.resize(p);

    // Pass 2: optional centering -> scale divisor -> divide. Pass 1 refused
    // every dead column, so every divisor is positive.
    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();

        // Optional centering (intercept absorption); zero mean stored
        // otherwise so denormalize_X inverts both variants uniformly.
        if (center) {
            const ctrex::cutils::types::Scalar mean_j = X.col(j).mean();
            params.X_means(j) = mean_j;
            X.col(j).array() -= mean_j;
        } else {
            params.X_means(j) = ctrex::cutils::types::Scalar(0.0, 0.0);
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
        CTREX_WARN(owner << ": scaling_mode = NONE: " << stray_columns << " of " << p
                   << " columns of X have an L2 norm outside [0.25, 4]. The dummy blocks follow the unit-L2 "
                   "standard, so a design that the caller scales should have columns of about unit L2 norm. "
                   "For z-scored data use scaling_mode = ZSCORE.");
    }
}


void normalize_matrix(Eigen::Ref<ctrex::cutils::types::MatrixXcd> M,
                     bool center,
                     ScalingMode mode,
                     int n_threads) {
    const Eigen::Index p = M.cols();
    const Eigen::Index n = M.rows();
    const double sd_factor = sd_divisor(n, mode);

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(n) * static_cast<double>(p));

    // One flag per column, so the count does not depend on the team
    std::vector<char> without_scale(static_cast<std::size_t>(p), 0);

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        if (center) {
            M.col(j).array() -= M.col(j).mean();
        }

        double scale_j = (mode == ScalingMode::NONE)
            ? 1.0
            : std::sqrt(M.col(j).squaredNorm() / (sd_factor * sd_factor));
        if (scale_j == 0.0) {
            without_scale[static_cast<std::size_t>(j)] = 1;
            scale_j = 1.0;
        }
        M.col(j) /= scale_j;
    }

    const auto num_without = std::count(without_scale.begin(), without_scale.end(), char{1});
    if (num_without > 0) {
        const auto first = std::find(without_scale.begin(), without_scale.end(), char{1}) - without_scale.begin();
        CTREX_WARN("normalize_matrix: " << num_without << " of " << p << " columns have the norm zero and are "
                   "not scaled. The first is column " << first << " (0-based).");
    }
}


void denormalize_X(Eigen::Ref<ctrex::cutils::types::MatrixXcd> X,
                  const NormalizationParams& params,
                  int n_threads) {
    const Eigen::Index p = X.cols();

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::cutils::openmp::threads_for(
        n_threads, static_cast<double>(X.rows()) * static_cast<double>(p));

    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::cutils::openmp::team_probe::record();
        X.col(j) *= params.X_scales(j);
        X.col(j).array() += params.X_means(j);
    }
}


bool center_y(ctrex::cutils::types::VectorXcd& y, NormalizationParams& params,
              bool center, const char* owner) {
    const Eigen::Index row = first_non_finite(y);
    if (row >= 0) {
        throw std::invalid_argument(
            std::string(owner) + ": y(" + std::to_string(row) +
            ") is not finite (NaN or Inf in the real or imaginary part; 0-based index).");
    }
    if (!center) {
        params.y_mean = ctrex::cutils::types::Scalar(0.0, 0.0);
        return true;
    }
    // One rule with the solvers, at their default tolerance
    return ctrex::ctsolvers::ad::solver_utils::preprocessing::center_response(
        y, params.y_mean, std::numeric_limits<double>::epsilon());
}


void decenter_y(ctrex::cutils::types::VectorXcd& y,
               const NormalizationParams& params) {
    y.array() += params.y_mean;
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer */
