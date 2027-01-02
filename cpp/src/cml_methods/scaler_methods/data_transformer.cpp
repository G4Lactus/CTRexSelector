// ===================================================================================
// data_transformer.cpp
// ===================================================================================
/**
 * @file data_transformer.cpp
 *
 * @brief The fit and the column passes that every scaler shares.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

// ml_methods includes
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/data_transformer.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ===================================================================================

namespace ctrex::ml_methods::scaler_methods {

namespace fpc = ctrex::utils::fp_classify;

// ===================================================================================

namespace {

/** @brief What the column pass of fit() found in a column. LARGE is decided after the pass, in a smaller unit. */
enum class ColumnResult { ORDINARY, CONSTANT, NOT_FINITE, OUT_OF_RANGE, LARGE };

/** @brief Factor of the smaller unit in which a column with a statistic beyond the range is measured again. It is a
 *  power of two, so the entries keep their digits. */
constexpr double smaller_unit = 0x1p-64;

/** @brief Returns the first row of a column with a NaN or an infinity, or -1 without one. */
Eigen::Index first_non_finite(const Eigen::Ref<const ct::VectorXcd>& col) {
    for (Eigen::Index i = 0; i < col.size(); ++i) {
        if (!fpc::isfinite(col(i))) { return i; }
    }
    return -1;
}

/** @brief Returns whether every entry of a column minus @p center is finite. */
bool centered_entries_are_finite(const Eigen::Ref<const ct::VectorXcd>& col, ct::Scalar center) {
    for (Eigen::Index i = 0; i < col.size(); ++i) {
        if (!fpc::isfinite(col(i) - center)) { return false; }
    }
    return true;
}

}  // namespace

// ===================================================================================

DataTransformer::DataTransformer(bool center, bool scale, int n_threads)
    : center_(center), scale_(scale), n_threads_(n_threads) {
    // get_name() belongs to the derived class, which does not exist yet
    if (n_threads < 1) {
        throw std::invalid_argument("scaler: n_threads must be >= 1. Got: " + std::to_string(n_threads));
    }
}


void DataTransformer::set_num_threads(int n_threads) {
    if (n_threads < 1) {
        throw std::invalid_argument(get_name() + ": n_threads must be >= 1. Got: " + std::to_string(n_threads));
    }
    n_threads_ = n_threads;
}


DataTransformer& DataTransformer::fit(const Eigen::Ref<const ct::MatrixXcd>& X, double thresh) {
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    if (n < 1) {
        throw std::invalid_argument(get_name() + ": fit(): X must have at least one row. Got: 0 rows.");
    }
    if (p < 1) {
        throw std::invalid_argument(get_name() + ": fit(): X must have at least one column. Got: 0 columns.");
    }
    if (!fpc::isfinite(thresh) || thresh < 0.0 || thresh >= 1.0) {
        throw std::invalid_argument(get_name() + ": fit(): thresh must lie in [0, 1). Got: " +
                                    ctrex::utils::text::number(thresh));
    }
    check_fit_preconditions(n);

    // The members are set at the end, so an earlier fit stays when X is refused or memory runs out
    ct::VectorXcd centers = ct::VectorXcd::Zero(p);
    ct::VectorXd scales = ct::VectorXd::Ones(p);
    std::vector<ColumnResult> results(static_cast<std::size_t>(p), ColumnResult::ORDINARY);

    // Team of the column pass: the budget, or 1 below the work threshold
    [[maybe_unused]] const int nt = ctrex::utils::openmp::threads_for(
        n_threads_, static_cast<double>(n) * static_cast<double>(p));

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p; ++j) {
        ctrex::utils::openmp::team_probe::record();
        ColumnResult& result = results[static_cast<std::size_t>(j)];
        if (first_non_finite(X.col(j)) >= 0) {
            result = ColumnResult::NOT_FINITE;
            continue;
        }

        if (center_) {
            centers(j) = X.col(j).mean();
            // The sum of finite entries can leave the range although their mean lies within it
            if (!fpc::isfinite(centers(j))) { centers(j) = (X.col(j) / static_cast<double>(n)).sum(); }
        }
        if (!scale_) {
            // Centering alone: an entry minus the center can leave the range
            if (center_ && !centered_entries_are_finite(X.col(j), centers(j))) { result = ColumnResult::OUT_OF_RANGE; }
            continue;
        }

        const double stat = compute_scale_stat(X.col(j), centers(j));
        const double raw_stat = center_ ? compute_scale_stat(X.col(j), ct::Scalar(0.0, 0.0)) : stat;
        if (!fpc::isfinite(stat) || !fpc::isfinite(raw_stat)) {
            result = ColumnResult::LARGE;
        } else if (stat <= thresh * raw_stat) {
            result = ColumnResult::CONSTANT;
            scales(j) = raw_stat > 0.0 ? raw_stat : 1.0;
        } else {
            scales(j) = stat;
        }
    }

    // A statistic follows the unit of its column. A column with a statistic beyond the range is measured again in a
    // smaller unit, after the team because that takes memory. It is refused only when an entry minus the center, or
    // the scale that the column gets, is beyond the range.
    for (Eigen::Index j = 0; j < p; ++j) {
        ColumnResult& result = results[static_cast<std::size_t>(j)];
        if (result != ColumnResult::LARGE) { continue; }
        result = ColumnResult::OUT_OF_RANGE;
        if (!centered_entries_are_finite(X.col(j), centers(j))) { continue; }
        const ct::VectorXcd smaller = X.col(j) * smaller_unit;
        const double stat = compute_scale_stat(smaller, centers(j) * smaller_unit);
        const double raw_stat = center_ ? compute_scale_stat(smaller, ct::Scalar(0.0, 0.0)) : stat;
        const bool constant = stat <= thresh * raw_stat;
        const double scale = (constant ? raw_stat : stat) / smaller_unit;
        if (!fpc::isfinite(scale)) { continue; }
        scales(j) = scale;
        result = constant ? ColumnResult::CONSTANT : ColumnResult::ORDINARY;
    }

    // No exception leaves the team, so the refusals come here. They name the first column, whatever the budget is.
    const auto first_column = [&results](ColumnResult result) {
        return static_cast<Eigen::Index>(std::find(results.begin(), results.end(), result) - results.begin());
    };
    if (const Eigen::Index j = first_column(ColumnResult::NOT_FINITE); j < p) {
        throw std::invalid_argument(
            get_name() + ": fit(): X(" + std::to_string(first_non_finite(X.col(j))) + ", " + std::to_string(j) +
            ") is not finite (NaN or Inf in the real or imaginary part; 0-based index).");
    }
    if (const Eigen::Index j = first_column(ColumnResult::OUT_OF_RANGE); j < p) {
        throw std::invalid_argument(get_name() + ": fit(): the sum or the norm of column " + std::to_string(j) +
                                    " of X exceeds the range of a double. Scale X down.");
    }

    std::vector<std::size_t> dropped_indices;
    for (std::size_t j = 0; j < results.size(); ++j) {
        if (results[j] == ColumnResult::CONSTANT) { dropped_indices.push_back(j); }
    }

    centers_ = std::move(centers);
    scales_ = std::move(scales);
    dropped_indices_ = std::move(dropped_indices);
    fitted_ = true;
    return *this;
}


void DataTransformer::transform_inplace(Eigen::Ref<ct::MatrixXcd> X) const {
    check_transform("transform_inplace", "X", X.cols());
    detail::refuse_held_memory(X, get_name() + ": transform_inplace(): X");
    apply(X);
}


void DataTransformer::inverse_transform_inplace(Eigen::Ref<ct::MatrixXcd> X_scaled) const {
    check_transform("inverse_transform_inplace", "X_scaled", X_scaled.cols());
    detail::refuse_held_memory(X_scaled, get_name() + ": inverse_transform_inplace(): X_scaled");
    apply_inverse(X_scaled);
}


DataTransformer& DataTransformer::fit_transform_inplace(Eigen::Ref<ct::MatrixXcd> X, double thresh) {
    // The refusal comes before the fit, so an earlier fit stays
    detail::refuse_held_memory(X, get_name() + ": fit_transform_inplace(): X");
    fit(X, thresh);
    apply(X);
    return *this;
}


ct::MatrixXcd DataTransformer::transform(const Eigen::Ref<const ct::MatrixXcd>& X) const {
    check_transform("transform", "X", X.cols());
    ct::MatrixXcd X_scaled = X;
    apply(X_scaled);
    return X_scaled;
}


ct::MatrixXcd DataTransformer::inverse_transform(const Eigen::Ref<const ct::MatrixXcd>& X_scaled) const {
    check_transform("inverse_transform", "X_scaled", X_scaled.cols());
    ct::MatrixXcd X = X_scaled;
    apply_inverse(X);
    return X;
}


ct::MatrixXcd DataTransformer::fit_transform(const Eigen::Ref<const ct::MatrixXcd>& X, double thresh) {
    fit(X, thresh);
    return transform(X);
}


const ct::VectorXcd& DataTransformer::get_centers() const {
    require_fitted("get_centers");
    return centers_;
}


const ct::VectorXd& DataTransformer::get_scales() const {
    require_fitted("get_scales");
    return scales_;
}


const std::vector<std::size_t>& DataTransformer::get_dropped_indices() const {
    require_fitted("get_dropped_indices");
    return dropped_indices_;
}


void DataTransformer::check_fit_preconditions(Eigen::Index /* n_rows */) const {}


bool DataTransformer::is_squared_norm_accurate(double squared_norm, Eigen::Index n) noexcept {
    // Each of the 2n squares loses at most 2^-1075 by underflow, together at most 2^-53 of this bound
    const double smallest_accurate = 2.0 * static_cast<double>(n) * std::numeric_limits<double>::min();
    return fpc::isfinite(squared_norm) && squared_norm >= smallest_accurate;
}


void DataTransformer::require_fitted(const char* method) const {
    if (!fitted_) { throw std::logic_error(get_name() + ": " + method + "() called before fit()."); }
}


void DataTransformer::check_transform(const char* method, const char* name, Eigen::Index n_cols) const {
    require_fitted(method);
    if (n_cols != scales_.size()) {
        throw std::invalid_argument(
            get_name() + ": " + method + "(): " + name + " must have one column per column of the fit. Got: " +
            std::to_string(n_cols) + " columns and " + std::to_string(scales_.size()) + " in the fit.");
    }
}


void DataTransformer::apply(Eigen::Ref<ct::MatrixXcd> X) const {
    [[maybe_unused]] const int nt = ctrex::utils::openmp::threads_for(
        n_threads_, static_cast<double>(X.rows()) * static_cast<double>(X.cols()));

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        ctrex::utils::openmp::team_probe::record();
        if (center_) { X.col(j).array() -= centers_(j); }
        if (scale_) { X.col(j) /= scales_(j); }
    }
}


void DataTransformer::apply_inverse(Eigen::Ref<ct::MatrixXcd> X_scaled) const {
    [[maybe_unused]] const int nt = ctrex::utils::openmp::threads_for(
        n_threads_, static_cast<double>(X_scaled.rows()) * static_cast<double>(X_scaled.cols()));

    #pragma omp parallel for num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < X_scaled.cols(); ++j) {
        ctrex::utils::openmp::team_probe::record();
        if (scale_) { X_scaled.col(j) *= scales_(j); }
        if (center_) { X_scaled.col(j).array() += centers_(j); }
    }
}

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */
