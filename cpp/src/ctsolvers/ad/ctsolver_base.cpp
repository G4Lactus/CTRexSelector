// ===================================================================================
// ctsolver_base.cpp
// ===================================================================================
/**
 * @file ctsolver_base.cpp
 *
 * @brief Implementation file for the complex CTSolverBase class, providing
 * common functionality for all terminating variable selection solvers.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>

// ctsolvers includes
#include <ctsolvers/ad/ctsolver_base.hpp>
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <cutils/logging/logger.hpp>
#include <cutils/number_text.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/random/portable_distributions.hpp>

// ===================================================================================

// Embedded into ctrex::ctsolvers::ad namespace
namespace ctrex::ctsolvers::ad {

// ===================================================================================

// Alias namespaces
namespace su_preproc = ctrex::ctsolvers::ad::solver_utils::preprocessing;
namespace fpc = ctrex::cutils::fp_classify;
namespace bufreg = ctrex::cutils::buffer_registry;

// ===================================================================================

// ============================================================================
// Constructor
// ============================================================================

CTSolverBase::CTSolverBase(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    const CTSolverOptions& options
    )
    : X_(X), D_(D), y_(y), normalize_(options.normalize), scaling_mode_(options.scaling_mode),
      intercept_(options.intercept), precentered_(options.precentered), verbose_(options.verbose),
      is_connected_(true) {

    p_original_ = static_cast<std::size_t>(X.cols());
    num_dummies_ = static_cast<std::size_t>(D.cols());
    dummy_start_index_ = p_original_;

    // Validation
    validate_design(X, D, y, intercept_, shared_check_owner);

    // The tolerance (checked), the tie seed and the tie band of the options
    eps_ = valid_tolerance(options.tol, shared_check_owner);
    n_threads_ = resolve_thread_budget(options.n_threads, shared_check_owner);
    take_tie_seed(options.tie_seed, shared_check_owner);
    take_tie_band(options.exch_tie_alpha, options.exch_tie_floor, shared_check_owner);

    // Row bound of the active set and n of Cp: centered data (fitted intercept or centered by the caller)
    // have rank at most n - 1
    effective_n_ = static_cast<std::size_t>(X.rows()) - intercept_dof();
}


// ============================================================================
// Argument checks
// ============================================================================

void CTSolverBase::validate_design(const Eigen::Map<Eigen::MatrixXcd>& X,
                                   const Eigen::Map<Eigen::MatrixXcd>& D,
                                   const Eigen::Map<Eigen::VectorXcd>& y,
                                   bool intercept,
                                   const std::string& owner) const {
    if (X.rows() == 0 || X.cols() == 0) {
        throw std::invalid_argument(
            concat_msg(owner, ": X must have at least one row and one column. Got: ", X.rows(), " x ",
                      X.cols())
        );
    }
    if (X.rows() != y.size()) {
        throw std::invalid_argument(
            concat_msg(owner, ": y must have one entry per row of X. Got: ", y.size(), " entries and ", X.rows(),
                      " rows.")
        );
    }
    if (D.rows() != X.rows()) {
        throw std::invalid_argument(
            concat_msg(owner, ": D must have the rows of X. Got: ", D.rows(), " rows of D and ", X.rows(),
                      " rows of X.")
        );
    }
    if (X.rows() == 1 && intercept) {
        throw std::invalid_argument(
            concat_msg(owner, ": cannot fit intercept with only one sample.")
        );
    }
}


double CTSolverBase::valid_tolerance(double tol, const std::string& owner) const {
    if (!fpc::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument(
            concat_msg(owner, ": tol must be positive and finite. Got: ", ctrex::cutils::text::number(tol))
        );
    }
    return tol;
}


int CTSolverBase::resolve_thread_budget(int n_threads, const std::string& owner) const {
    if (n_threads < 1) {
        throw std::invalid_argument(concat_msg(owner, ": n_threads must be >= 1. Got: ", n_threads));
    }
    return n_threads;
}


void CTSolverBase::take_tie_band(double alpha, double floor, const std::string& owner) {
    if (!is_tie_alpha(alpha)) {
        throw std::invalid_argument(
            concat_msg(owner, ": exch_tie_alpha must be >= 0 and finite. Got: ", ctrex::cutils::text::number(alpha)));
    }
    if (!is_tie_floor(floor)) {
        throw std::invalid_argument(
            concat_msg(owner, ": exch_tie_floor must be in [0, 1). Got: ", ctrex::cutils::text::number(floor)));
    }
    exch_tie_alpha_ = alpha;
    exch_tie_floor_ = floor;
}


void CTSolverBase::take_tie_seed(long long tie_seed, const std::string& owner) {
    // The engine takes a seed of 32 bits
    constexpr long long largest = std::numeric_limits<std::uint32_t>::max();
    if (tie_seed > largest) {
        throw std::invalid_argument(concat_msg(owner, ": tie_seed must be <= ", largest, ". Got: ", tie_seed));
    }
    rng_.seed(tie_seed < 0 ? std::random_device{}() : static_cast<std::uint32_t>(tie_seed));
}


bool CTSolverBase::is_tie_alpha(double alpha) noexcept { return fpc::isfinite(alpha) && alpha >= 0.0; }


bool CTSolverBase::is_tie_floor(double floor) noexcept { return fpc::isfinite(floor) && floor >= 0.0 && floor < 1.0; }


double CTSolverBase::lambda2_on_the_columns(double lambda2) const {
    if (!normalize_) { return lambda2; }
    const auto n = static_cast<Eigen::Index>(effective_n_ + intercept_dof());
    const double converted = lambda2 * su_preproc::scaled_squared_norm(scaling_mode_, n);
    if (!fpc::isfinite(converted)) {
        throw std::invalid_argument(concat_msg(
            message_tag(), ": lambda2 must be finite, also times n - 1 under ZSCORE. Got: lambda2 = ",
            ctrex::cutils::text::number(lambda2), ", n = ", n));
    }
    return converted;
}


int CTSolverBase::threads_for(double work) const noexcept {
    return ctrex::cutils::openmp::threads_for(n_threads_, work);
}


void CTSolverBase::refuse_non_finite(const char* which, const Eigen::Ref<const Eigen::MatrixXcd>& M,
                                     bool on_a_copy) const {
    for (Eigen::Index j = 0; j < M.cols(); ++j) {
        for (Eigen::Index i = 0; i < M.rows(); ++i) {
            if (!fpc::isfinite(M(i, j))) {
                const std::string entry = concat_msg(
                    message_tag(), ": ", which, "(", i, ", ", j, ") is not finite (NaN or Inf in the real or "
                    "imaginary part; 0-based indices). Got: ", ctrex::cutils::text::number(M(i, j)), ". ");
                if (on_a_copy) {
                    throw std::invalid_argument(concat_msg(
                        entry, "The solver standardizes a copy of ", which,
                        ", which turns that column into NaN: clean or impute column ", j,
                        " before constructing the solver, or construct it with normalize = false and intercept = "
                        "false."));
                }
                throw std::invalid_argument(concat_msg(
                    entry, "A writer standardizes ", which,
                    " in place, which turns that column into NaN: clean or impute column ", j,
                    " before constructing the solver, or construct a reader (normalize = false, intercept = "
                    "false)."));
            }
        }
    }
}


void CTSolverBase::refuse_non_finite(const Eigen::Ref<const Eigen::VectorXcd>& y) const {
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        if (!fpc::isfinite(y(i))) {
            throw std::invalid_argument(concat_msg(
                message_tag(), ": y(", i, ") is not finite (NaN or Inf in the real or imaginary part; 0-based "
                "index). Got: ", ctrex::cutils::text::number(y(i)),
                ". Clean or impute this entry before constructing the solver."));
        }
    }
}


// ============================================================================
// Internal Tools & Utilities
// ============================================================================

void CTSolverBase::preprocess() {
    // A non-finite entry of X or D would turn its whole column into NaN under the in-place standardization
    // below, and one of y leaves no finite correlation, so each is refused before any write.
    refuse_non_finite("X", *X_);
    const bool with_dummies = num_dummies_ > 0;
    if (with_dummies) { refuse_non_finite("D", *D_); }
    refuse_non_finite(y_);

    // This solver is about to write into the caller's X and D, so it claims both ranges until restore()
    // or its destruction. A second writer on any of their bytes throws.
    const auto bytes_of = [](const Eigen::Map<Eigen::MatrixXcd>& M) {
        return static_cast<std::size_t>(M.size()) * sizeof(Scalar);
    };
    claim_x_ = bufreg::BufferClaim(X_->data(), bytes_of(*X_), writer_claim_message("X"));
    if (with_dummies) { claim_d_ = bufreg::BufferClaim(D_->data(), bytes_of(*D_), writer_claim_message("D")); }

    // intercept_ centers X, D and y, normalize_ scales the columns of X and D
    const bool center = intercept_;

    // The root mean square of every column as given, the measure for a mean that is zero already
    const auto rms_of = [center](const Eigen::Map<Eigen::MatrixXcd>& M) -> Eigen::VectorXd {
        if (!center) { return {}; }
        return M.colwise().norm().transpose() / std::sqrt(static_cast<double>(M.rows()));
    };
    const Eigen::VectorXd x_rms = rms_of(*X_);
    const Eigen::VectorXd d_rms = with_dummies ? rms_of(*D_) : Eigen::VectorXd();

    // The constructor bound both views, D also without a column
    standardize_blocks(*X_, *D_, y_);

    // From here on this object's preprocessing is in effect on the
    // caller's X and D: restore() or the destructor writes back, once.
    holds_preprocessed_.value = true;
    warn_if_already_preprocessed("X", X_means_, X_scales_, x_rms);
    if (with_dummies) { warn_if_already_preprocessed("D", D_means_, D_scales_, d_rms); }
    log_dropped_columns();
}


void CTSolverBase::standardize_blocks(Eigen::Ref<Eigen::MatrixXcd> X, Eigen::Ref<Eigen::MatrixXcd> D,
                                      Eigen::Ref<Eigen::VectorXcd> y) {
    const auto entries_of = [](const Eigen::Ref<Eigen::MatrixXcd>& M) {
        return static_cast<double>(M.rows()) * static_cast<double>(M.cols());
    };

    // 1. Preprocess original predictors X
    su_preproc::preprocess_mat_statistics(X, intercept_, normalize_,
        eps_, X_means_, X_scales_, dropped_indices_, scaling_mode_, threads_for(entries_of(X)));

    // 2. Preprocess dummy predictors D (Offset dropped indices)
    if (num_dummies_ > 0) {
        std::vector<std::size_t> d_dropped;
        su_preproc::preprocess_mat_statistics(D, intercept_, normalize_,
            eps_, D_means_, D_scales_, d_dropped, scaling_mode_, threads_for(entries_of(D)));

        // Map D drops into the unified index space
        for (std::size_t j : d_dropped) {
            dropped_indices_.push_back(j + dummy_start_index_);
        }
    }

    // 3. Center Response (mean-centered only, never scaled)
    if (intercept_ && !su_preproc::center_response(y, y_mean_, eps_)) {
        log_warning("the response has no variation, so it counts as zero and the path has no step.");
    }

    std::ranges::sort(dropped_indices_);
}


void CTSolverBase::log_dropped_columns() const {
    for (std::size_t j : dropped_indices_) {
        log_warning(concat_msg("column ", j, " (0-based) has a variance below the tolerance and was dropped."));
    }
}


void CTSolverBase::log_sequence_header() const {
    log_info(concat_msg(
            message_tag(), " sequence\n",
            "  Samples (n): ", effective_n_ + intercept_dof(), "\n",
            "  Features (p): ", p_original_ + num_dummies_, " (",
            p_original_, " real + ",
            num_dummies_, " dummies)\n"
    ));
}


void CTSolverBase::restore() const {

    // Idempotent, and a no-op for every object whose preprocessing is not in
    // effect: readers, the augmented wrappers, loaded and moved-from solvers.
    if (!holds_preprocessed_.value) { return; }

    // NOTE: y is NOT modified. The constructor copies the response into y_
    // and centers only the internal copy, so the caller's y buffer was never
    // preprocessed in place — adding y_mean_ back would corrupt it.
    write_back_owned_buffers();
    gave_back_ = true;
}


CTSolverBase::~CTSolverBase() {
    // A writer that was never restored gives X and D back here, also when a derived constructor threw
    // after this base had preprocessed them. Nothing happens for a reader.
    write_back_owned_buffers();
}


void CTSolverBase::write_back_owned_buffers() const noexcept {
    if (!holds_preprocessed_.value) { return; }
    try {
        // The stored views are the caller's writable buffers, the casts undo the constness of this method
        if (X_.has_value()) {
            Eigen::Map<Eigen::MatrixXcd> X(const_cast<Scalar*>(X_->data()), X_->rows(), X_->cols());
            su_preproc::restore_mat_statistics(
                X, intercept_, X_means_, normalize_, X_scales_,
                threads_for(static_cast<double>(X.rows()) * static_cast<double>(X.cols())));
        }
        if (num_dummies_ > 0) {
            Eigen::Map<Eigen::MatrixXcd> D(const_cast<Scalar*>(D_->data()), D_->rows(), D_->cols());
            su_preproc::restore_mat_statistics(
                D, intercept_, D_means_, normalize_, D_scales_,
                threads_for(static_cast<double>(D.rows()) * static_cast<double>(D.cols())));
        }
    } catch (...) {
        // Nothing leaves the destructor. The claims are released below.
    }
    // The buffers are in the caller's state again, so another writer may claim them
    claim_x_.release();
    claim_d_.release();
    holds_preprocessed_.value = false;
}


std::string CTSolverBase::writer_claim_message(const char* which) const {
    return concat_msg(
        message_tag(), ": the input matrix ", which, " is already held by another live CT-solver or CT-Rex "
        "selector, which preprocessed it in place, also through a view that shares its memory. A second "
        "in-place preprocessing is not idempotent (it moves the data by rounding) and would corrupt both. "
        "Standardize once in front and construct the solvers with normalize = false and intercept = false "
        "(a reader claims no buffer), or restore() the holder, or let it go out of scope first.");
}


void CTSolverBase::warn_if_already_preprocessed(const char* which, const Eigen::VectorXcd& means,
                                                const Eigen::VectorXd& scales,
                                                const Eigen::VectorXd& rms) const {
    constexpr double tolerance = 1e-10;
    if (intercept_) {
        // Relative to the column, so the test does not depend on the units of the data
        if (means.size() == 0 || (means.array().abs() > tolerance * rms.array()).any()) { return; }
    }
    if (normalize_) {
        if (scales.size() == 0 || ((scales.array() - 1.0).abs() > tolerance).any()) { return; }
    }
    log_warning(concat_msg(
        "the input matrix ", which, " was already ",
        (intercept_ && normalize_) ? "centered and at unit scale" : (intercept_ ? "centered" : "at unit scale"),
        " (every column within 1e-10) before this solver preprocessed it in place. The second transformation "
        "moves the data by rounding. If ", which, " was standardized in front, construct the solver with "
        "normalize = false and intercept = false, and with precentered = true for centered data. If another "
        "solver preprocessed it, call restore() on that solver first."));
}


void CTSolverBase::initialize_inactives() {
    inactives_.clear();
    std::size_t p_tot = p_original_ + num_dummies_;
    inactives_.reserve(p_tot - dropped_indices_.size());
    constexpr std::size_t hash_thresh{10};

    if (dropped_indices_.size() < hash_thresh) {
        for (std::size_t j = 0; j < p_tot; ++j) {
            if (std::ranges::find(dropped_indices_, j) == dropped_indices_.end())
                inactives_.push_back(j);
        }
    } else {
        std::unordered_set<std::size_t> dropped_set(
            dropped_indices_.begin(), dropped_indices_.end());
        for (std::size_t j = 0; j < p_tot; ++j) {
            if (dropped_set.find(j) == dropped_set.end())
                inactives_.push_back(j);
        }
    }
}

// ============================================================================
// Beta Path Storage (sparse)
// ============================================================================

void CTSolverBase::init_beta_path_storage() {
    clear_running_beta();
    beta_path_sparse_.clear();
    beta_path_sparse_.emplace_back();  // all-zero step 0
}


Scalar CTSolverBase::running_beta(std::size_t j) const {
    auto it = beta_pos_.find(j);
    return (it == beta_pos_.end()) ? Scalar(0.0, 0.0) : beta_val_[it->second];
}


Scalar& CTSolverBase::running_beta_ref(std::size_t j) {
    auto it = beta_pos_.find(j);
    if (it != beta_pos_.end()) { return beta_val_[it->second]; }

    beta_pos_[j] = beta_idx_.size();
    beta_idx_.push_back(j);
    beta_val_.emplace_back(0.0, 0.0);
    return beta_val_.back();
}


void CTSolverBase::clear_running_beta() {
    beta_idx_.clear();
    beta_val_.clear();
    beta_pos_.clear();
}


void CTSolverBase::set_running_beta(const std::vector<std::size_t>& idx,
                                   const Eigen::Ref<const Eigen::VectorXcd>& values) {
    clear_running_beta();
    beta_idx_ = idx;
    beta_val_.assign(values.data(), values.data() + values.size());
    beta_pos_.reserve(idx.size());
    for (std::size_t s = 0; s < idx.size(); ++s) {
        beta_pos_[idx[s]] = s;
    }
}


void CTSolverBase::record_beta_step() {
    SparseBetaStep step;
    step.idx = beta_idx_;
    step.val = beta_val_;
    beta_path_sparse_.push_back(std::move(step));
}


void CTSolverBase::scale_sparse_path(SparseBetaPath& path) const {
    if (!normalize_) { return; }
    for (SparseBetaStep& step : path.steps) {
        for (std::size_t k = 0; k < step.idx.size(); ++k) {
            const std::size_t j = step.idx[k];
            if (j < p_original_) {
                if (X_scales_.size() > 0) { step.val[k] /= X_scales_(static_cast<Eigen::Index>(j)); }
            } else if (D_scales_.size() > 0) {
                step.val[k] /= D_scales_(static_cast<Eigen::Index>(j - p_original_));
            }
        }
    }
}


void CTSolverBase::scale_coefficients(Eigen::VectorXcd& coef) const {
    if (normalize_) {
        if (X_scales_.size() > 0) coef.head(p_original_).array() /= X_scales_.array();
        if (D_scales_.size() > 0) coef.tail(num_dummies_).array() /= D_scales_.array();
    }
}


// ============================================================================
// Tools of the solvers by row augmentation
// ============================================================================

void CTSolverBase::mirror_diagnostics(const CTSolverBase& inner, std::size_t& warnings_taken) {
    dof_ = inner.dof_;
    actions_ = inner.actions_;
    actives_ = inner.actives_;
    inactives_ = inner.inactives_;
    dropped_indices_ = inner.dropped_indices_;
    r_ = inner.r_;
    current_step_ = inner.current_step_;
    num_active_dummies_ = inner.num_active_dummies_;
    is_connected_ = inner.is_connected_;

    // Each inner warning once: clear_warnings() clears the list of this solver alone
    const auto first_new = static_cast<std::ptrdiff_t>(std::min(warnings_taken, inner.warnings_.size()));
    warnings_.insert(warnings_.end(), inner.warnings_.begin() + first_new, inner.warnings_.end());
    warnings_taken = inner.warnings_.size();
}


std::runtime_error CTSolverBase::misfit(const char* field) const {
    return std::runtime_error(concat_msg("the field ", field, " holds a value that no solver with p = ", p_original_,
                                         " and L = ", num_dummies_, " writes."));
}


std::runtime_error CTSolverBase::foreign_file(const std::string& name) const {
    const auto is_a_sign_of_a_name = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (name.empty() || !std::ranges::all_of(name, is_a_sign_of_a_name)) {
        return std::runtime_error("the file names no solver.");
    }
    return std::runtime_error(
        concat_msg("the file was written by ", name, ", not by ", solver_type_to_string(), "."));
}


std::mt19937 CTSolverBase::engine_of(const std::string& text) const {
    std::mt19937 engine;
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    try {
        in >> engine;
    } catch (const std::exception&) {
        // A library that throws at a text has not read it, and the comparison below refuses the text
    }
    // An engine that was read completely writes the same text again
    if (concat_msg(engine) != text) {
        throw std::runtime_error("the field rng_ holds a text that no engine of this C++ standard library writes. "
                                 "The text of libstdc++ differs from the one of libc++ and MSVC.");
    }
    return engine;
}


void CTSolverBase::check_loaded_settings() const {
    if (!fpc::isfinite(eps_) || eps_ <= 0.0) { throw misfit("eps_"); }
    if (!is_tie_alpha(exch_tie_alpha_)) { throw misfit("exch_tie_alpha_"); }
    if (!is_tie_floor(exch_tie_floor_)) { throw misfit("exch_tie_floor_"); }
}


void CTSolverBase::check_loaded_standardization() const {
    const std::size_t p = p_original_;
    const std::size_t L = num_dummies_;
    check_loaded_settings();
    if (dummy_start_index_ != p) { throw misfit("dummy_start_index_"); }
    if (scaling_mode_ != CTSolverScalingMode::L2 && scaling_mode_ != CTSolverScalingMode::ZSCORE) {
        throw misfit("scaling_mode");
    }

    // intercept_ gives every column a mean, normalize_ a scale
    if (static_cast<std::size_t>(X_means_.size()) != (intercept_ ? p : 0)) { throw misfit("X_means_"); }
    if (static_cast<std::size_t>(D_means_.size()) != (intercept_ ? L : 0)) { throw misfit("D_means_"); }
    if (static_cast<std::size_t>(X_scales_.size()) != (normalize_ ? p : 0)) { throw misfit("X_scales_"); }
    if (static_cast<std::size_t>(D_scales_.size()) != (normalize_ ? L : 0)) { throw misfit("D_scales_"); }
}


void CTSolverBase::refuse_raw_columns(const Eigen::Map<Eigen::MatrixXcd>& X, const Eigen::Map<Eigen::MatrixXcd>& D,
                                      bool at_load) const {
    if (!normalize_ && !intercept_) { return; }
    constexpr double tolerance = 1e-6;
    const std::unordered_set<std::size_t> dropped(dropped_indices_.begin(), dropped_indices_.end());
    const double rows = static_cast<double>(X.rows());
    const double unit_norm = std::sqrt(su_preproc::scaled_squared_norm(scaling_mode_, X.rows()));

    const auto refuse = [&](const char* which, const Eigen::Map<Eigen::MatrixXcd>& M, std::size_t first,
                            const Eigen::VectorXcd& means, const Eigen::VectorXd& scales) {
        const auto raw_column = [&](Eigen::Index j, const std::string& what) {
            return std::invalid_argument(concat_msg(
                message_tag(), at_load ? ": load(): " : ": reconnect(): ", which,
                " must hold the columns as the solver standardized them", at_load ? " before save()" : "",
                ". Got: column ", j, " (0-based) with ", what));
        };
        for (Eigen::Index j = 0; j < M.cols(); ++j) {
            if (dropped.contains(first + static_cast<std::size_t>(j))) { continue; }
            const double norm = M.col(j).norm();
            if (normalize_) {
                const double scale = norm / unit_norm;
                if (!fpc::isfinite(scale) || std::abs(scale - 1.0) > tolerance) {
                    throw raw_column(j, "the scale " + ctrex::cutils::text::number(scale) + " instead of 1.");
                }
            }
            if (intercept_) {
                const double mean = std::abs(M.col(j).mean());
                const double rms = norm / std::sqrt(rows);
                // A large mean leaves its rounding behind when it is subtracted
                const double rounding = std::numeric_limits<double>::epsilon() * rows * std::abs(means(j)) /
                                        (normalize_ ? scales(j) : 1.0);
                if (!fpc::isfinite(mean) || mean > tolerance * rms + rounding) {
                    throw raw_column(j, "a mean of " + ctrex::cutils::text::number(mean / rms) +
                                            " times its root mean square instead of 0.");
                }
            }
        }
    };
    refuse("X", X, 0, X_means_, X_scales_);
    refuse("D", D, p_original_, D_means_, D_scales_);
}


void CTSolverBase::take_loaded_state(CTSolverBase& loaded) noexcept {
    // The fields of serialize_standardization()
    eps_ = loaded.eps_;
    exch_tie_alpha_ = loaded.exch_tie_alpha_;
    exch_tie_floor_ = loaded.exch_tie_floor_;
    p_original_ = loaded.p_original_;
    num_dummies_ = loaded.num_dummies_;
    dummy_start_index_ = loaded.dummy_start_index_;
    effective_n_ = loaded.effective_n_;
    normalize_ = loaded.normalize_;
    intercept_ = loaded.intercept_;
    precentered_ = loaded.precentered_;
    verbose_ = loaded.verbose_;
    scaling_mode_ = loaded.scaling_mode_;
    X_means_ = std::move(loaded.X_means_);
    X_scales_ = std::move(loaded.X_scales_);
    D_means_ = std::move(loaded.D_means_);
    D_scales_ = std::move(loaded.D_scales_);
    y_mean_ = loaded.y_mean_;
    dropped_indices_ = std::move(loaded.dropped_indices_);
    warnings_ = std::move(loaded.warnings_);
    rng_ = loaded.rng_;

    // The diagnostics
    rss_ = std::move(loaded.rss_);
    r2_ = std::move(loaded.r2_);
    dof_ = std::move(loaded.dof_);
    actions_ = std::move(loaded.actions_);
    actives_ = std::move(loaded.actives_);
    inactives_ = std::move(loaded.inactives_);
    r_ = std::move(loaded.r_);
    current_step_ = loaded.current_step_;
    num_active_dummies_ = loaded.num_active_dummies_;
    is_connected_ = loaded.is_connected_;
}


// ============================================================================
// Correlation Utilities
// ============================================================================

void CTSolverBase::initialize_correlations() {
    // setZero (not resize): entries of dropped columns are never written but
    // are serialized — leaving them uninitialized makes checkpoints
    // nondeterministic.
    correlations_.setZero(static_cast<Eigen::Index>(p_original_ + num_dummies_));
    [[maybe_unused]] const int nt =
        threads_for(static_cast<double>(X_->rows()) * static_cast<double>(inactives_.size()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t i = 0; i < inactives_.size(); ++i) {
        ctrex::cutils::openmp::team_probe::record();
        std::size_t j = inactives_[i];
        // Eigen's dot() conjugates the left factor: x_j^H y
        correlations_(static_cast<Eigen::Index>(j)) = get_column(j).dot(y_);
    }
}


std::pair<double, std::vector<std::size_t>>
CTSolverBase::find_tied_max_correlations() const {
    double Cmax = 0.0;
    std::vector<std::size_t> tied;
    tied.reserve(10);

    for (std::size_t j : inactives_) {
        double abs_corr = std::abs(correlations_(static_cast<Eigen::Index>(j)));
        // The band of a tie, relative to the maximum so far: a response in other units ties alike
        const double band = eps_ * Cmax;
        if (abs_corr > Cmax + band) {
            Cmax = abs_corr;
            tied.clear();
            tied.push_back(j);
        } else if (abs_corr >= Cmax - band) {
            tied.push_back(j);
        }
    }
    return {Cmax, tied};
}


void CTSolverBase::refresh_inactive_correlations() {
    [[maybe_unused]] const int nt =
        threads_for(static_cast<double>(X_->rows()) * static_cast<double>(inactives_.size()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t i = 0; i < inactives_.size(); ++i) {
        ctrex::cutils::openmp::team_probe::record();
        std::size_t j = inactives_[i];
        correlations_(static_cast<Eigen::Index>(j)) = get_column(j).dot(r_);
    }
}

// ============================================================================
// Hermitian Cholesky update
// ============================================================================

Eigen::MatrixXcd CTSolverBase::update_R(const Eigen::Ref<const Eigen::VectorXcd>& xnew, double eps) {
    std::size_t m = actives_.size();
    double xtx = xnew.squaredNorm();  // |x_new|^2, real

    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXcd new_R(1, 1);
        new_R(0, 0) = Scalar(std::sqrt(xtx), 0.0);
        last_update_R_rank_ = 1;
        return new_R;
    }

    // New Gram column: g_k = x_k^H x_new (Eigen dot conjugates the left factor)
    Eigen::VectorXcd cross_prod(m);
    for (std::size_t k = 0; k < m; ++k) {
        cross_prod(static_cast<Eigen::Index>(k)) = get_column(actives_[k]).dot(xnew);
    }

    // Solve R^H r = g; the new pivot is real: rpp^2 = |x_new|^2 - r^H r
    Eigen::VectorXcd r = backsolve_adjoint(R_, cross_prod);
    double rpp_sq = xtx - r.squaredNorm();

    if (depends_on_the_actives(rpp_sq, xtx, eps)) {
        // The column is refused: the factor and its rank stay
        last_update_R_rank_ = static_cast<int>(R_.rows());
        return R_;
    }

    Eigen::MatrixXcd new_R = Eigen::MatrixXcd::Zero(R_.rows() + 1, R_.cols() + 1);
    new_R.topLeftCorner(R_.rows(), R_.cols()) = R_;
    new_R.block(0, R_.cols(), R_.rows(), 1) = r;
    new_R(R_.rows(), R_.cols()) = Scalar(std::sqrt(rpp_sq), 0.0);

    last_update_R_rank_ = static_cast<int>(new_R.rows());
    return new_R;
}


// ============================================================================
// Triangular Solvers
// ============================================================================

Eigen::VectorXcd CTSolverBase::backsolve(
    const Eigen::Ref<const Eigen::MatrixXcd>& R,
    const Eigen::Ref<const Eigen::VectorXcd>& b
) {
    return R.triangularView<Eigen::Upper>().solve(b);
}


Eigen::VectorXcd CTSolverBase::backsolve_adjoint(
    const Eigen::Ref<const Eigen::MatrixXcd>& R,
    const Eigen::Ref<const Eigen::VectorXcd>& b
) {
    return R.adjoint().triangularView<Eigen::Lower>().solve(b);
}


// ============================================================================
// Tie Handling
// ============================================================================

void CTSolverBase::prune_tied_dummies(std::vector<std::size_t>& new_vars,
                                    std::size_t T_stop,
                                    bool early_stop
) {
    if (!early_stop || T_stop == 0 || new_vars.size() <= 1)  return;

    // Check before subtracting: the unsigned difference would wrap if the
    // budget were already exhausted, silently disabling the pruning below.
    if (num_active_dummies_ >= T_stop) {
        throw std::logic_error(concat_msg(
            message_tag(), ": T_stop must exceed the number of active dummies. Got: T_stop = ", T_stop,
            ", active dummies = ", num_active_dummies_));
    }
    std::size_t budget = T_stop - num_active_dummies_;

    std::vector<std::size_t> real_vars, dummy_vars;
    for (std::size_t j : new_vars) {
        (j >= dummy_start_index_ ? dummy_vars : real_vars).push_back(j);
    }

    if (dummy_vars.size() > budget) {
        // Portable shuffle (std::shuffle is implementation-defined)
        ctrex::cutils::random::shuffle(dummy_vars.begin(),
                                            dummy_vars.end(), rng_);
        dummy_vars.resize(budget);
        new_vars = std::move(real_vars);
        new_vars.insert(new_vars.end(), dummy_vars.begin(), dummy_vars.end());
    }
}


void CTSolverBase::apply_exchangeable_tie_break(std::vector<std::size_t>& new_vars) {
    if (exch_tie_alpha_ <= 0.0 || new_vars.empty()) { return; }

    // Top candidate among the step's proposed additions.
    std::size_t jstar = new_vars[0];
    double cmax = std::abs(correlations_(static_cast<Eigen::Index>(jstar)));
    for (std::size_t j : new_vars) {
        const double a = std::abs(correlations_(static_cast<Eigen::Index>(j)));
        if (a > cmax) { cmax = a; jstar = j; }
    }
    if (jstar >= dummy_start_index_) { return; }  // dummy pick stays deterministic

    // Pairwise ranking-noise scale: the gap |c_j*| - |c_k| has
    // sd ~ ||x_j* -/+ x_k|| * ||r|| / sqrt(n) under exchangeability. The
    // phase-matched distance nj2 + nk2 - 2|x_j^H x_k| covers arbitrarily
    // phase-rotated pairs (the |c| ranking is phase-blind — the complex
    // generalization of the reference's sign-blind |dot|).
    const Eigen::VectorXcd xj = get_column(jstar);
    const double nj2 = xj.squaredNorm();
    const double sig = r_.norm() /
        std::sqrt(static_cast<double>(std::max<Eigen::Index>(r_.size(), 1)));

    // An exact copy has a band of about 0, where rounding decides, so draw_among_copies() alone draws it
    const std::vector<std::size_t> copies = exact_copies_of(jstar);
    std::vector<std::size_t> tie_set{jstar};
    for (std::size_t k : inactives_) {
        if (k >= dummy_start_index_ || std::ranges::find(copies, k) != copies.end()) { continue; }
        const auto xk = get_column(k);
        const double nk2   = xk.squaredNorm();
        const double dot   = std::abs(xj.dot(xk));  // |x_j^H x_k|, modulus
        const double denom = std::sqrt(nj2 * nk2);
        if (denom <= eps_) { continue; }
        if (dot / denom < exch_tie_floor_) { continue; }
        const double band = exch_tie_alpha_ * sig *
            std::sqrt(std::max(0.0, nj2 + nk2 - 2.0 * dot));
        const double gap =
            cmax - std::abs(correlations_(static_cast<Eigen::Index>(k)));
        if (gap <= band) { tie_set.push_back(k); }
    }
    if (tie_set.size() <= 1) { return; }

    // Portable unbiased pick (std::uniform_int_distribution is
    // implementation-defined: libstdc++ and libc++ read different bits).
    const std::size_t pick =
        ctrex::cutils::random::uniform_index(rng_, tie_set.size());
    new_vars.assign(1, tie_set[pick]);
}


std::vector<std::size_t> CTSolverBase::exact_copies_of(std::size_t j) const {
    const auto x_j = get_column(j);
    const double xtx = x_j.squaredNorm();
    const double level = std::abs(correlations_(static_cast<Eigen::Index>(j)));
    // The correlations of two copies of one length differ by at most this much, so few columns need a product
    const double spread = std::sqrt(2.0 * std::max(eps_, rank_tolerance_floor) * xtx) * r_.norm();

    std::vector<std::size_t> copies;
    for (const std::size_t k : inactives_) {
        if (k >= dummy_start_index_) { continue; }
        if (k != j) {
            if (std::abs(std::abs(correlations_(static_cast<Eigen::Index>(k))) - level) > spread) { continue; }
            const auto x_k = get_column(k);
            if (!depends_on_the_actives(xtx - std::norm(x_k.dot(x_j)) / x_k.squaredNorm(), xtx, eps_)) { continue; }
        }
        copies.push_back(k);
    }
    return copies;
}


void CTSolverBase::draw_among_copies(std::vector<std::size_t>& new_vars) {
    std::vector<std::size_t> drawn;
    std::vector<std::size_t> settled;
    for (const std::size_t j : new_vars) {
        if (j >= dummy_start_index_) { drawn.push_back(j); continue; }
        if (std::ranges::find(settled, j) != settled.end()) { continue; }

        const std::vector<std::size_t> copies = exact_copies_of(j);
        if (copies.size() <= 1) { drawn.push_back(j); continue; }
        drawn.push_back(copies[ctrex::cutils::random::uniform_index(rng_, copies.size())]);
        settled.insert(settled.end(), copies.begin(), copies.end());
    }
    new_vars = std::move(drawn);
}


// ============================================================================
// Getters and Diagnostics
// ============================================================================

std::size_t CTSolverBase::checked_path_step(int step, const char* method) const {
    if (beta_path_sparse_.empty()) {
        throw std::logic_error(
            concat_msg(message_tag(), ": ", method, ": no path is available.")
        );
    }
    // -1 reads the last step; another negative step is no step of the path
    std::size_t use_step = (step < 0) ? beta_path_sparse_.size() - 1
                                      : static_cast<std::size_t>(step);
    if (step < -1 || use_step >= beta_path_sparse_.size()) {
        throw std::out_of_range(
            concat_msg(message_tag(), ": ", method, ": step must be in [0, ", beta_path_sparse_.size() - 1,
                      "], or -1 for the last step. Got: ", step)
        );
    }
    return use_step;
}


Eigen::VectorXcd CTSolverBase::get_beta(int step) const {
    const std::size_t use_step = checked_path_step(step, "get_beta()");

    Eigen::VectorXcd coef = Eigen::VectorXcd::Zero(
        static_cast<Eigen::Index>(p_original_ + num_dummies_));
    const SparseBetaStep& s = beta_path_sparse_[use_step];
    for (std::size_t k = 0; k < s.idx.size(); ++k) {
        coef(static_cast<Eigen::Index>(s.idx[k])) = s.val[k];
    }
    scale_coefficients(coef);
    return coef;
}


Scalar CTSolverBase::get_intercept(int step) const {
    if (!intercept_) return Scalar(0.0, 0.0);
    // Checked here first, so that a refusal names this method and not get_beta()
    checked_path_step(step, "get_intercept()");
    Eigen::VectorXcd beta_orig = get_beta(step);

    // Intercept = y_mean - sum_j mean_j * beta_j (plain product, no conjugate:
    // the prediction model is y_hat = X beta + intercept)
    Scalar intercept = y_mean_;
    if (X_means_.size() > 0) {
        intercept -= (X_means_.transpose() * beta_orig.head(p_original_))(0);
    }
    if (D_means_.size() > 0) {
        intercept -= (D_means_.transpose() * beta_orig.tail(num_dummies_))(0);
    }
    return intercept;
}


SparseBetaPath CTSolverBase::get_beta_path() const {
    SparseBetaPath path;
    path.p_total = p_original_ + num_dummies_;
    path.steps = beta_path_sparse_;
    scale_sparse_path(path);
    return path;
}


std::vector<double> CTSolverBase::get_cp() const {
    std::vector<double> cp_out;
    if (rss_.empty() || dof_.empty()) return cp_out;

    // Derive n from serialized state so Cp is available on disconnected solvers
    std::size_t n = effective_n_ + intercept_dof();
    double resvar = fpc::quiet_nan();

    for (int i = static_cast<int>(rss_.size()) - 1; i >= 0; --i) {
        if (dof_[i] < n && rss_[i] > 0) {
            resvar = rss_[i] / static_cast<double>(n - dof_[i]);
            break;
        }
    }

    if (!fpc::isfinite(resvar)) return std::vector<double>(
        rss_.size(), fpc::quiet_nan());

    for (std::size_t k = 0; k < rss_.size(); ++k) {
        cp_out.push_back((dof_[k] < n && resvar > 0) ?
            (rss_[k] / resvar - static_cast<double>(n) + 2.0 * static_cast<double>(dof_[k])) :
            fpc::quiet_nan());
    }
    return cp_out;
}


std::vector<double> CTSolverBase::get_cp(double sigma_hat_sq) const {
    std::vector<double> cp_out;
    cp_out.reserve(rss_.size());

    // Derive n from serialized state so Cp is available on disconnected solvers
    std::size_t n = effective_n_ + intercept_dof();
    bool valid = fpc::isfinite(sigma_hat_sq) && sigma_hat_sq > 0;
    for (std::size_t k = 0; k < rss_.size(); ++k) {
        cp_out.push_back((dof_[k] < n && valid) ? (rss_[k] / sigma_hat_sq -
            static_cast<double>(n) + 2.0 * static_cast<double>(dof_[k])) :
            fpc::quiet_nan());
    }
    return cp_out;
}


std::vector<std::size_t> CTSolverBase::get_active_predictor_indices() const {
    std::vector<std::size_t> res;
    res.reserve(actives_.size() - num_active_dummies_);
    for (std::size_t j : actives_) if (j < dummy_start_index_) res.push_back(j);
    return res;
}


std::vector<std::size_t> CTSolverBase::get_active_dummy_indices() const {
    std::vector<std::size_t> res;
    res.reserve(num_active_dummies_);
    for (std::size_t j : actives_) if (j >= dummy_start_index_) res.push_back(j);
    return res;
}

// ============================================================================
// Logging & Profiling
// ============================================================================


void CTSolverBase::log_msg(const std::string& msg) const { if (verbose_) CTREX_INFO(msg); }

void CTSolverBase::log_warning(const std::string& msg) const {
    // Warnings are user-relevant (dropped columns, collinear rejections):
    // record for programmatic retrieval and print unconditionally.
    warnings_.push_back(msg);
    CTREX_WARN(message_tag() + ": " + msg);
}

void CTSolverBase::log_info(const std::string& msg) const { log_msg("[Info] " + msg); }


// ============================================================================
// Serialization
// ============================================================================

void CTSolverBase::refuse_without_data() const {
    throw std::logic_error(
        concat_msg(message_tag(), ": the solver is not connected to a design matrix. Call reconnect().")
    );
}


void CTSolverBase::validate_connected() const {
    if (gave_back_) {
        throw std::logic_error(
            concat_msg(message_tag(), ": execute_step(): restore() gave X and D back, and the state of the solver "
                       "fits them standardized. Construct a new solver, or reconnect() it to matrices in that state.")
        );
    }
    if (!is_connected_ || !X_.has_value()) { refuse_without_data(); }

    // NOTE: the sparse path has no row-dimension invariant to check here.
}


void CTSolverBase::bind_columns(Eigen::Map<Eigen::MatrixXcd>& X, Eigen::Map<Eigen::MatrixXcd>& D,
                                bool at_load) {
    // A writer writes X and D back through the stored views, so it binds only the matrices it holds.
    // Another matrix would be written into at restore() while the held one stays standardized.
    const char* const method = at_load ? ": load(): " : ": reconnect(): ";
    const bool other_x = X_.has_value() && X.data() != X_->data();
    const bool other_d = num_dummies_ > 0 && D_.has_value() && D.data() != D_->data();
    if (holds_preprocessed_.value && (other_x || other_d)) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), method, "the solver holds X and D preprocessed in place and writes them back "
                "through its views, so it binds only the same matrices again. restore() gives them back first."
            )
        );
    }
    if (static_cast<std::size_t>(X.cols()) != p_original_ || X.rows() == 0) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), method, "X must have the ", p_original_,
                " columns of the saved state and at least one row. Got: ", X.rows(), " x ", X.cols()
            )
        );
    }
    if (static_cast<std::size_t>(D.cols()) != num_dummies_ || D.rows() != X.rows()) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), method, "D must have the ", num_dummies_,
                " columns of the saved state and the rows of X. Got: ", D.rows(), " x ", D.cols()
            )
        );
    }
    // The response of the state fixes n; a solver without one (a wrapper) takes any n
    if (y_.size() > 0 && y_.size() != X.rows()) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), method, "X must have one row per entry of the saved response. Got: ",
                X.rows(), " rows and ", y_.size(), " entries."
            )
        );
    }

    // A solver by row augmentation holds no response here: it runs on own copies and takes any columns
    if (y_.size() > 0) {
        if (r_.size() != X.rows() + num_penalty_rows()) {
            throw std::invalid_argument(concat_msg(
                message_tag(), method, "the saved residual has ", r_.size(), " entries, and the system of X and D has ",
                X.rows() + num_penalty_rows(), "."));
        }
        refuse_raw_columns(X, D, at_load);
    }

    // Re-bind the views in place (Eigen::Map has no sane copy assignment)
    X_.emplace(X);
    D_.emplace(D);
    is_connected_ = true;
    gave_back_ = false;
    log_info(
        concat_msg("[", message_tag(), "] reconnect successful: Unified space ready.")
    );
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad */
// ============================================================================
