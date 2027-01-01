// ============================================================================
// ctsolver_ienet_aug.cpp
// ============================================================================
/**
 * @file ctsolver_ienet_aug.cpp
 *
 * @brief Implementation of CTSolverIENETAug: thin wrapper around an inner
 * CT-LARS on the group-informed row-augmented system encoding
 * the Informed Elastic Net (IEN) penalty.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_ienet_aug.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ============================================================================

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================
// Alias
// ============================================================================
namespace {
using MapMatXcd = Eigen::Map<Eigen::MatrixXcd>;
using MapVecXcd = Eigen::Map<Eigen::VectorXcd>;
} // anonymous namespace

namespace fpc = ctrex::cutils::fp_classify;

// ============================================================================
// Constructor
// ============================================================================

CTSolverIENETAug::CTSolverIENETAug(
    MapMatXcd& X,
    MapMatXcd& D,
    MapVecXcd& y,
    const Eigen::VectorXi& groups,
    const CTSolverOptions& options
) {
    // 1. The checks of CT-IENET in its order, before anything is copied
    const double lambda2 = options.lambda2;
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        throw std::invalid_argument(
            concat_msg("CTIENETAug: lambda2 must be >= 0. Got: ", ctrex::cutils::text::number(lambda2)));
    }
    if (!fpc::isfinite(lambda2)) {
        throw std::invalid_argument(
            concat_msg("CTIENETAug: lambda2 must be finite. Got: ", ctrex::cutils::text::number(lambda2)));
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure --------------------------------------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "CTIENETAug: groups must have one entry per predictor. Got: " + std::to_string(groups.size()) +
            " entries and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "CTIENETAug: the group ids must run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(groups(j)));
        }
        if (groups(j) > max_id) { max_id = groups(j); }
    }
    const std::size_t M = static_cast<std::size_t>(max_id + 1);
    {
        std::vector<bool> seen(M, false);
        for (Eigen::Index j = 0; j < groups.size(); ++j) {
            seen[static_cast<std::size_t>(groups(j))] = true;
        }
        for (std::size_t m = 0; m < M; ++m) {
            if (!seen[m]) {
                throw std::invalid_argument(
                    "CTIENETAug: the group ids must run from 0 to M - 1 without gaps. The id " +
                    std::to_string(m) + " is missing.");
            }
        }
    }

    // The CT-Rex GVS dummy convention: D consists of L/p layers of p columns, dummy column j of each layer
    // sharing variable j's group, so the group block tiles once per layer. validate_design() refuses p = 0.
    if (lambda2 > 0.0 && p > 0 && L % p != 0) {
        throw std::invalid_argument(
            "CTIENETAug: the number of dummies must be a multiple of p, one group-aligned dummy layer "
            "per p columns. Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
    }

    validate_design(X, D, y, options.intercept, shared_check_owner);
    eps_ = valid_tolerance(options.tol, shared_check_owner);
    n_threads_ = resolve_thread_budget(options.n_threads, shared_check_owner);
    take_tie_seed(options.tie_seed, shared_check_owner);
    take_tie_band(options.exch_tie_alpha, options.exch_tie_floor, shared_check_owner);
    if (options.writes_design()) {
        refuse_non_finite("X", X, /*on_a_copy=*/true);
        refuse_non_finite("D", D, /*on_a_copy=*/true);
        refuse_non_finite(y);
    }

    // 2. The metadata of the base getters, in the original (p + L) index space
    lambda2_ = lambda2;
    groups_ = groups;
    M_ = M;
    p_original_ = p;
    num_dummies_ = L;
    dummy_start_index_ = p;
    normalize_ = options.normalize;
    intercept_ = options.intercept;
    precentered_ = options.precentered;
    scaling_mode_ = options.scaling_mode;
    verbose_ = options.verbose;
    effective_n_ = static_cast<std::size_t>(X.rows()) - intercept_dof();

    // 3. Own copies with room for the group rows. Their data rows are standardized as CT-IENET does in place.
    const Eigen::Index n = X.rows();
    const Eigen::Index rows = n + num_penalty_rows();
    X_aug_owned_.setZero(rows, X.cols());
    D_aug_owned_.setZero(rows, D.cols());
    y_aug_owned_.setZero(rows);
    X_aug_owned_.topRows(n) = X;
    D_aug_owned_.topRows(n) = D;
    y_aug_owned_.head(n) = y;
    if (options.writes_design()) {
        standardize_blocks(X_aug_owned_.topRows(n), D_aug_owned_.topRows(n), y_aug_owned_.head(n));
        log_dropped_columns();
    }

    // 4. The group rows and the inner solver on the system
    if (lambda2_ > 0.0) { add_group_rows(n); }
    build_inner_solver(options);
    sync_diagnostics_from_inner();
    log_sequence_header();
}


Eigen::VectorXd CTSolverIENETAug::group_sizes() const {
    Eigen::VectorXd sizes = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M_));
    for (Eigen::Index j = 0; j < groups_.size(); ++j) { sizes(groups_(j)) += 1.0; }
    return sizes;
}


void CTSolverIENETAug::add_group_rows(Eigen::Index n) {
    // B(m, j) = sqrt(lambda2) / sqrt(p_m) on group-m columns (Theorem 1, Machkour et al., CAMSAP 2023), REAL
    // constants in the complex system. The rows are never centered: that would turn their structural zeros
    // into -mean entries, which couple all groups.
    const Eigen::VectorXd sizes = group_sizes();
    const Eigen::Index p = X_aug_owned_.cols();
    const double sqrt_l2 = std::sqrt(lambda2_on_the_columns(lambda2_));
    for (Eigen::Index j = 0; j < p; ++j) {
        const Eigen::Index m = groups_(j);
        X_aug_owned_(n + m, j) = Scalar(sqrt_l2 / std::sqrt(sizes(m)), 0.0);
    }
    for (Eigen::Index t = 0; t < D_aug_owned_.cols(); ++t) {
        D_aug_owned_.col(t).tail(sizes.size()) = X_aug_owned_.col(t % p).tail(sizes.size());
    }
}


void CTSolverIENETAug::build_inner_solver(const CTSolverOptions& options) {
    CTSolverOptions inner_options = options;
    // The copies are standardized already, and the group rows must stay as they are
    inner_options.normalize = false;
    inner_options.intercept = false;
    // Centered data have the left null vector [1_n; 0_M], so the inner solver counts the intercept: the rank of
    // its system is at most n - 1 + M, as the one of CT-IENET
    inner_options.precentered = intercept_dof() == 1;

    MapMatXcd X_map(X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    MapMatXcd D_map(D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    MapVecXcd y_map(y_aug_owned_.data(), y_aug_owned_.size());
    // The constructor with a tag and a drop set is protected, so std::make_unique cannot call it
    inner_.reset(new CTSolverLARS(X_map, D_map, y_map, inner_options, solver_type_to_string(), dropped_indices_));
    inner_->penalty_admits_copies_ = lambda2_ > 0.0;
    inner_->num_group_rows_ = num_penalty_rows();
}

// ============================================================================
// Core interface delegation
// ============================================================================

void CTSolverIENETAug::execute_step(std::size_t T_stop, bool early_stop) {
    // Without an inner solver there are no data, also after a reconnect() of a wrapper that was moved from
    if (!inner_) { refuse_without_data(); }
    inner_->execute_step(T_stop, early_stop);
    sync_diagnostics_from_inner();
}


void CTSolverIENETAug::sync_diagnostics_from_inner() {
    mirror_diagnostics(*inner_, inner_warnings_taken_);
    // The steps converted before stay
    const Eigen::VectorXd sizes = group_sizes();
    for (std::size_t k = rss_.size(); k < inner_->rss_.size(); ++k) {
        rss_.push_back(data_row_rss(k, sizes));
        r2_.push_back(k == 0 ? 0.0 : 1.0 - rss_[k] / rss_[0]);
    }
}


double CTSolverIENETAug::data_row_rss(std::size_t k, const Eigen::VectorXd& sizes) const {
    const double inner_rss = inner_->rss_[k];
    if (lambda2_ == 0.0) { return inner_rss; }
    // Dummy t lies in the group of predictor t mod p, so does the unified index p + t
    Eigen::VectorXcd sigma = Eigen::VectorXcd::Zero(sizes.size());
    const SparseBetaStep& step = inner_->beta_path_sparse_[k];
    for (std::size_t i = 0; i < step.idx.size(); ++i) {
        sigma(groups_(static_cast<Eigen::Index>(step.idx[i] % p_original_))) += step.val[i];
    }
    return std::max(inner_rss - lambda2_on_the_columns(lambda2_) * (sigma.array().abs2() / sizes.array()).sum(), 0.0);
}

// ============================================================================
// Setters forwarded to the inner solver
// ============================================================================

void CTSolverIENETAug::set_tolerance(double tol) {
    CTSolverBase::set_tolerance(tol);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_tolerance(tol); }
}


void CTSolverIENETAug::set_tie_seed(long long seed) {
    CTSolverBase::set_tie_seed(seed);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_tie_seed(seed); }
}


void CTSolverIENETAug::set_num_threads(int n_threads) {
    CTSolverBase::set_num_threads(n_threads);  // checks first: a refusal changes nothing
    if (inner_) { inner_->set_num_threads(n_threads); }
}


void CTSolverIENETAug::set_exchangeable_tie(double alpha, double floor) {
    CTSolverBase::set_exchangeable_tie(alpha, floor);
    if (inner_) { inner_->set_exchangeable_tie(alpha, floor); }
}


// ============================================================================
// Output & Accessors
// ============================================================================

std::size_t CTSolverIENETAug::checked_path_step(int step, const char* method) const {
    return inner_ ? inner_->checked_path_step(step, method) : CTSolverBase::checked_path_step(step, method);
}


SparseBetaPath CTSolverIENETAug::get_beta_path() const {
    if (!inner_) { return CTSolverBase::get_beta_path(); }
    SparseBetaPath path = inner_->get_beta_path();
    scale_sparse_path(path);
    return path;
}


Eigen::VectorXcd CTSolverIENETAug::get_beta(int step) const {
    if (!inner_) { return CTSolverBase::get_beta(step); }  // refuses: no path
    Eigen::VectorXcd coef = inner_->get_beta(step);
    scale_coefficients(coef);
    return coef;
}


const std::vector<double>& CTSolverIENETAug::get_lambda() const noexcept {
    static const std::vector<double> no_knots;
    return inner_ ? inner_->get_lambda() : no_knots;
}


const std::mt19937& CTSolverIENETAug::get_rng() const noexcept {
    return inner_ ? inner_->get_rng() : CTSolverBase::get_rng();
}

// ============================================================================
// De-/Serialization
// ============================================================================

void CTSolverIENETAug::connect_loaded_state(const CTSolverIENETAug& target) {
    // A solver without data has no buffers and no inner solver
    if (!inner_) {
        if (X_aug_owned_.size() > 0 || D_aug_owned_.size() > 0 || y_aug_owned_.size() > 0) {
            throw misfit("inner_");
        }
        return;
    }
    // The tag is no part of the file. It comes first, so that every text of the inner solver carries it.
    hand_over_message_tag(*inner_, solver_type_to_string());
    inner_->penalty_admits_copies_ = lambda2_ > 0.0;

    check_loaded_standardization();
    if (!fpc::isfinite(lambda2_) || lambda2_ < 0.0) { throw misfit("lambda2_"); }
    if (M_ == 0 || M_ > p_original_) { throw misfit("M_"); }
    if (static_cast<std::size_t>(groups_.size()) != p_original_ || groups_.minCoeff() < 0 ||
        static_cast<std::size_t>(groups_.maxCoeff()) + 1 != M_) {
        throw misfit("groups_");
    }
    // Every id from 0 to M - 1 is in use, as the constructor asks: an empty group would divide by its size 0
    if ((group_sizes().array() == 0.0).any()) { throw misfit("groups_"); }
    const Eigen::Index rows = X_aug_owned_.rows();
    if (static_cast<std::size_t>(X_aug_owned_.cols()) != p_original_ || rows < num_penalty_rows() ||
        static_cast<std::size_t>(rows - num_penalty_rows()) != effective_n_ + intercept_dof()) {
        throw misfit("X_aug_owned_");
    }
    if (static_cast<std::size_t>(D_aug_owned_.cols()) != num_dummies_ || D_aug_owned_.rows() != rows) {
        throw misfit("D_aug_owned_");
    }
    if (y_aug_owned_.size() != rows) { throw misfit("y_aug_owned_"); }
    if (!inner_->fits_system(p_original_, num_dummies_, rows)) { throw misfit("inner_"); }
    if (dropped_indices_ != inner_->dropped_indices_) { throw misfit("dropped_indices_"); }

    // What the archive does not hold: the number of the group rows, and the thread budget of the target
    inner_->num_group_rows_ = num_penalty_rows();
    inner_->set_num_threads(target.n_threads_);
    MapMatXcd X_map(X_aug_owned_.data(), rows, X_aug_owned_.cols());
    MapMatXcd D_map(D_aug_owned_.data(), rows, D_aug_owned_.cols());
    inner_->reconnect(X_map, D_map);

    // The saved warnings hold those of the inner solver already
    inner_warnings_taken_ = inner_->get_warnings().size();
    sync_diagnostics_from_inner();
}


void CTSolverIENETAug::take_over(CTSolverIENETAug& loaded) noexcept {
    // The views of the inner solver point to the heap memory of the buffers, which a move keeps
    inner_ = std::move(loaded.inner_);
    inner_warnings_taken_ = loaded.inner_warnings_taken_;
    X_aug_owned_ = std::move(loaded.X_aug_owned_);
    D_aug_owned_ = std::move(loaded.D_aug_owned_);
    y_aug_owned_ = std::move(loaded.y_aug_owned_);
    lambda2_ = loaded.lambda2_;
    groups_ = std::move(loaded.groups_);
    M_ = loaded.M_;
    take_loaded_state(loaded);
}


void CTSolverIENETAug::save(const std::string& filename) const {
    save_impl(*this, filename);
}


CTSolverIENETAug CTSolverIENETAug::load(
    const std::string& filename,
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D
) {
    CTSolverIENETAug solver;
    std::ifstream is(filename, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error(
            solver.concat_msg(solver.message_tag(), ": load(): cannot open '", filename, "' for reading.")
        );
    }
    solver.run_load(solver.concat_msg("load() of '", filename, "'"), [&] {
        ctrex::cutils::serialization::CheckedInputArchive iarchive(is);
        solver.load_state(iarchive);
    });

    if (static_cast<std::size_t>(X.cols()) != solver.p_original_ ||
        static_cast<std::size_t>(D.cols()) != solver.num_dummies_) {
        throw std::invalid_argument(
            solver.concat_msg(solver.message_tag(), ": load(): X and D must have the ", solver.p_original_,
                             " and ", solver.num_dummies_, " columns of the saved state. Got: ", X.cols(),
                             " and ", D.cols())
        );
    }
    return solver;
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
// ============================================================================
