// ============================================================================
// ctsolver_enet.cpp
// ============================================================================
/**
 * @file ctsolver_enet.cpp
 *
 * @brief Implementation of the Complex Terminating Elastic Net (CT-ENET)
 * solver via the CT-LARS-EN algorithm with L2-modified Hermitian Cholesky
 * updates and dummy variables.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_enet.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

namespace fpc = ctrex::cutils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

CTSolverENET::CTSolverENET(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    const CTSolverOptions& options
)
    : CTSolverLARS(checked_design(X, options.lambda2), D, y, options, "CTENET"),
      lambda2_(options.lambda2),
      d1_(std::sqrt(lambda2_on_the_columns(options.lambda2))),
      d2_(1.0 / std::sqrt(1.0 + lambda2_on_the_columns(options.lambda2))) {

    std::size_t p_total = p_original_ + num_dummies_;

    // EN-specific: ridge allows a full-rank active set (Zou & Hastie 2005)
    // if (lambda2 > 0) maxvars = p_total
    // if (lambda2 == 0) maxvars = min(p_total, effective_n)
    std::size_t pcols_available = p_total - dropped_indices_.size();
    if (lambda2_ > 0.0) {
        max_actives_ = pcols_available;
    } else {
        max_actives_ = std::min(pcols_available, effective_n_);
    }

    log_sequence_header();

    // EN-specific: initialize augmented residuals r = [y; 0_{p_total}]
    r_.resize(static_cast<Eigen::Index>(y_.size()) +
              static_cast<Eigen::Index>(p_total));
    r_.head(y_.size()) = y_;
    r_.tail(static_cast<Eigen::Index>(p_total)).setZero();

    // The CTLARS base constructor already computed correlations_ = X^H y
    // over all inactive columns; at initialization the EN formula only
    // rescales them by d2 (r_obs = y, penalty residual = 0), so no second
    // O(np) pass is needed.
    correlations_ *= d2_;
}


Eigen::Map<Eigen::MatrixXcd>& CTSolverENET::checked_design(Eigen::Map<Eigen::MatrixXcd>& X,
                                                           double lambda2) {
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        std::ostringstream msg;
        msg << "CTENET: lambda2 must be >= 0. Got: " << ctrex::cutils::text::number(lambda2);
        throw std::invalid_argument(msg.str());
    }
    if (!fpc::isfinite(lambda2)) {
        throw std::invalid_argument("CTENET: lambda2 must be finite. Got: " + ctrex::cutils::text::number(lambda2));
    }
    return X;
}


// ============================================================================
// Core execute_step()
// ============================================================================

void CTSolverENET::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    // Eigen's own products run on one thread for the whole step, the regions of the solver take its budget
    const EigenThreadBudgetGuard one_eigen_thread(1);

    while (
        !inactives_.empty() &&
        actives_.size() < max_actives_ &&
        (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)
    ) {

        // ========================================================
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || path_at_its_end(Cmax)) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // One column is admitted or refused per step, while the real-valued TENET adds tied ones together.
        // A tied column joins in the next step at the same knot, and this step has the length 0.
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Active set update
        // ========================================================

        // The knot of this step: the level at its start. The correlations are those of the augmented columns,
        // which hold d2 * x_j, so the level in the unit of the columns x_j is Cmax / d2.
        current_step_++;
        lambda_.push_back(Cmax / d2_);
        actions_.emplace_back(update_active_set(new_vars));
        // A refused column is no active one, and no norm is stored for it
        if (active_squared_norms_.size() < actives_.size()) {
            active_squared_norms_.push_back(get_column(actives_.back()).squaredNorm());
        }

        // The current level starts at the first knot (R enet: penalty <- max(abs(Cvec)))
        if (!lambda_current_) { lambda_current_ = lambda_.back(); }

        // ========================================================
        // STEP 3: Equi-angular computation (phase-aligned)
        // ========================================================
        Eigen::VectorXcd phase_vec = phase_vector();
        Eigen::VectorXcd w_A = equiangular_direction(phase_vec);

        // ========================================================
        // STEP 4: Split equiangular vector u = [u1; u2]
        // ========================================================
        Eigen::VectorXcd u1 = equiangular_vector_u1(w_A);
        Eigen::VectorXcd u2 = equiangular_vector_u2(w_A);

        // ========================================================
        // STEP 5: max_actives_ leaves out the collinear variables
        // discovered so far. For EN (lambda2 > 0) all non-collinear
        // variables can be active.
        // ========================================================
        const std::size_t p_total = p_original_ + num_dummies_;
        max_actives_ = (lambda2_ > 0)
            ? p_total - dropped_indices_.size()
            : std::min(p_total - dropped_indices_.size(), effective_n_);

        // ========================================================
        // STEP 6: Compute step size gamma (the next variable to enter)
        // ========================================================
        bool fits_response = false;
        const double gamma = compute_step_size_enet(Cmax, u1, u2, fits_response);

        // ========================================================
        // STEP 7: State updates
        // ========================================================

        // Update beta path (running coefficients)
        update_beta_path(w_A, gamma);

        // Update augmented residuals
        r_.head(u1.size()) -= gamma * u1;
        r_.tail(u2.size()) -= gamma * u2;

        // The level of the augmented system moves down by |gamma * A| (R enet: penalty[k] = penalty[k-1] -
        // |gamma * A|), the current level in the unit of the knots by |gamma * A| / d2.
        lambda_current_ = std::max(0.0, *lambda_current_ - std::abs(gamma * A_A_) / d2_);

        // Update diagnostics (observation part only)
        double rss = r_.head(y_.size()).squaredNorm();
        rss_.push_back(rss);
        r2_.push_back(1.0 - rss / rss_[0]);

        // ========================================================
        // STEP 8: EN correlation refresh and snapshot
        // ========================================================
        update_correlations_enet();
        // A step that fits the response leaves no correlation, so the next question ends the path
        if (fits_response) { clear_inactive_correlations(); }
        record_beta_step();

        // CT-ENET: record the DoF of the step
        dof_.push_back(actives_.size() + intercept_dof());
    }
}


// ============================================================================
// EN-specific Cholesky & Correlation Updates
// ============================================================================

void CTSolverENET::update_correlations_enet() {
    // EN-specific correlation formula (Zou & Hastie 2005) over the
    // augmented residual [r_obs; r_coef]:
    // C_j = (x_j^H r_obs + d1 * r_coef(j)) * d2
    // (no conjugate on r_coef — the penalty basis vectors are real).
    Eigen::Index n = X_->rows();
    Eigen::VectorXcd r_obs = r_.head(n);
    Eigen::VectorXcd r_coef = r_.tail(r_.size() - n);

    [[maybe_unused]] const int nt = threads_for(static_cast<double>(n) * static_cast<double>(inactives_.size()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t i = 0; i < inactives_.size(); ++i) {
        ctrex::cutils::openmp::team_probe::record();
        std::size_t j = inactives_[i];
        Eigen::Index jj = static_cast<Eigen::Index>(j);
        Scalar corr_obs = get_column(j).dot(r_obs);
        Scalar corr_pen = d1_ * r_coef(jj);
        correlations_(jj) = (corr_obs + corr_pen) * d2_;
        // Full recompute: any stale Kahan compensation must be cleared so
        // a later incremental stream can never apply it to a fresh value.
        correlation_compensation_(jj) = Scalar(0.0, 0.0);
    }
}


Eigen::MatrixXcd CTSolverENET::update_R(
    const Eigen::Ref<const Eigen::VectorXcd>& xnew, double eps) {

    std::size_t m = actives_.size();

    // Elastic-net Hermitian Gram with (1 + lambda2) scaling
    const double lambda2 = lambda2_on_the_columns(lambda2_);
    double d3 = 1.0 + lambda2;
    double xtx = (xnew.squaredNorm() + lambda2) / d3;  // real diagonal
    double norm_xnew = std::sqrt(xtx);

    // First variable case: create a (1,1) matrix (scalar)
    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXcd new_R(1, 1);
        new_R(0, 0) = Scalar(norm_xnew, 0.0);
        last_update_R_rank_ = 1;
        return new_R;
    }

    // New Gram column: g_k = x_k^H x_new / d3 (Eigen dot conjugates the
    // left factor; no lambda2 term off the diagonal)
    Eigen::VectorXcd cross_prod(static_cast<Eigen::Index>(m));
    for (std::size_t k = 0; k < m; ++k) {
        cross_prod(static_cast<Eigen::Index>(k)) =
            get_column(actives_[k]).dot(xnew) / d3;
    }

    // Solve R^H r = g; the new pivot is real: rpp^2 = xtx - r^H r
    Eigen::VectorXcd r = backsolve_adjoint(R_, cross_prod);
    double rpp_sq = xtx - r.squaredNorm();

    if (depends_on_the_actives(rpp_sq, xtx, eps)) {
        // xnew is numerically in span(X_A): the factor and its rank stay
        last_update_R_rank_ = static_cast<int>(R_.rows());
        return R_;
    }

    Eigen::MatrixXcd new_R = Eigen::MatrixXcd::Zero(
        static_cast<Eigen::Index>(m) + 1, static_cast<Eigen::Index>(m) + 1);
    new_R.topLeftCorner(static_cast<Eigen::Index>(m),
                       static_cast<Eigen::Index>(m)) = R_;
    new_R.block(0, static_cast<Eigen::Index>(m),
               static_cast<Eigen::Index>(m), 1) = r;
    new_R(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m)) =
        Scalar(std::sqrt(rpp_sq), 0.0);

    last_update_R_rank_ = static_cast<int>(new_R.rows());
    return new_R;
}


Eigen::VectorXcd CTSolverENET::equiangular_vector_u1(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) const {

    Eigen::VectorXcd u1 = Eigen::VectorXcd::Zero(X_->rows());
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        u1 += w_A(static_cast<Eigen::Index>(k)) * get_column(actives_[k]) * d2_;
    }
    return u1;
}


Eigen::VectorXcd CTSolverENET::equiangular_vector_u2(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) const {

    double factor = d1_ * d2_;
    std::size_t p_total = p_original_ + num_dummies_;
    Eigen::VectorXcd u2 =
        Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(p_total));
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        u2(static_cast<Eigen::Index>(actives_[k])) +=
            w_A(static_cast<Eigen::Index>(k)) * factor;
    }
    return u2;
}


double CTSolverENET::compute_step_size_enet(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXcd>& u1,
    const Eigen::Ref<const Eigen::VectorXcd>& u2,
    bool& fits_response) const {

    fits_response = false;

    // Case 1: active set saturated: take the full step
    if (actives_.size() >= max_actives_) { return Cmax / A_A_; }

    // Case 2: the joining times of the inactives, as fractions of the full step Cmax / A_A, which caps the
    // step
    double fraction = 1.0;
    // The squared level that the full step would leave, by the running correlations
    double left_sq = 0.0;
    const double full_step = Cmax / A_A_;

    for (std::size_t j : inactives_) {
        Eigen::Index jj = static_cast<Eigen::Index>(j);

        // EN-modified projection: a_j = d2 * (x_j^H u1 + d1 * u2(j))
        Scalar a_j = d2_ * (get_column(j).dot(u1) + d1_ * u2(jj));

        // Complex equi-correlation condition, see joining_fraction()
        const double t = joining_fraction(a_j / A_A_, correlations_(jj) / Cmax);
        if (t < fraction) { fraction = t; }
        const double left_j = std::norm(correlations_(jj) - full_step * a_j);
        if (left_j > left_sq) { left_sq = left_j; }
    }

    // Nothing is left to fit when the full step leaves no correlation in the system: the path ends with this
    // step, before the active set is saturated
    fits_response = !inactives_.empty() && level_may_be_zero(std::sqrt(left_sq)) &&
        level_is_zero(level_after_full_step_enet(Cmax, u1, u2));
    if (fits_response) {
        fraction = 1.0;
        log_info("The full step fits the response, so nothing is left to fit and the path ends with it.");
    }

    return fraction * (Cmax / A_A_);
}


double CTSolverENET::level_after_full_step_enet(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXcd>& u1,
    const Eigen::Ref<const Eigen::VectorXcd>& u2) const {

    const Eigen::Index n = X_->rows();
    const auto num_actives = static_cast<Eigen::Index>(actives_.size());

    // The residual of the full step in the augmented system: the data rows and the penalty rows
    Eigen::VectorXcd r_obs = r_.head(n) - (Cmax / A_A_) * u1;
    const Eigen::VectorXcd r_coef = r_.tail(u2.size()) - (Cmax / A_A_) * u2;
    // The correlation of the augmented column d2 * [x_j; d1 * e_j] with it
    const auto correlation = [&](std::size_t j) {
        return d2_ * (get_column(j).dot(r_obs) + d1_ * r_coef(static_cast<Eigen::Index>(j)));
    };

    // One more projection off the active columns removes what rounding left of the residual in their span. It
    // changes the penalty rows of active columns alone, which no inactive column reads
    Eigen::VectorXcd in_actives(num_actives);
    for (Eigen::Index k = 0; k < num_actives; ++k) {
        in_actives(k) = correlation(actives_[static_cast<std::size_t>(k)]);
    }
    const Eigen::VectorXcd correction = backsolve(R_, backsolve_adjoint(R_, in_actives));
    for (Eigen::Index k = 0; k < num_actives; ++k) {
        r_obs -= (correction(k) * d2_) * get_column(actives_[static_cast<std::size_t>(k)]);
    }

    double level = 0.0;
    for (const std::size_t j : inactives_) { level = std::max(level, std::abs(correlation(j))); }
    return level;
}


// ============================================================================
// Output & Accessors
// ============================================================================

double CTSolverENET::correction_factor(std::size_t k) const {
    return d2_ * (1.0 + lambda2_on_the_columns(lambda2_) / active_squared_norms_[k]);
}


Eigen::VectorXcd CTSolverENET::get_beta(int step) const {
    const std::size_t use_step = checked_path_step(step, "get_beta()");

    // The corrected coefficients on the columns of the solver, then on the original scale
    Eigen::VectorXcd coef = Eigen::VectorXcd::Zero(
        static_cast<Eigen::Index>(p_original_ + num_dummies_));
    const SparseBetaStep& s = beta_path_sparse_[use_step];
    for (std::size_t k = 0; k < s.idx.size(); ++k) {
        coef(static_cast<Eigen::Index>(s.idx[k])) = s.val[k] * correction_factor(k);
    }
    scale_coefficients(coef);
    return coef;
}


SparseBetaPath CTSolverENET::get_beta_path() const {
    SparseBetaPath path;
    path.p_total = p_original_ + num_dummies_;
    path.steps = beta_path_sparse_;
    for (SparseBetaStep& step : path.steps) {
        for (std::size_t k = 0; k < step.val.size(); ++k) { step.val[k] *= correction_factor(k); }
    }
    scale_sparse_path(path);
    return path;
}


double CTSolverENET::get_alpha() const {
    // Mixing parameter alpha = lambda1 / (lambda1 + lambda2), lambda1 the current level (unset before
    // the first step). Both stand on columns of norm 1: a level grows with the norm of the columns.
    if (!lambda_current_) { return 1.0; }

    const double lambda1 = *lambda_current_ / norm_of_the_columns();
    const double total = lambda1 + lambda2_;
    // Guard against division by zero (both penalties zero)
    if (total < eps_) { return 1.0; }
    return lambda1 / total;
}


void CTSolverENET::set_kahan_refresh_interval(std::size_t interval) {
    throw std::invalid_argument(
        concat_msg(message_tag(), ": the Kahan refresh interval is not read by this solver, which recomputes its "
                   "correlations in every step. Got: ", interval));
}


// ============================================================================
// Serialization
// ============================================================================

void CTSolverENET::save(const std::string& filename) const { save_impl(*this, filename); }


CTSolverENET CTSolverENET::load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXcd>& X,
                                  Eigen::Map<Eigen::MatrixXcd>& D) {
    return load_impl<CTSolverENET>(filename, X, D);
}


void CTSolverENET::reconnect(Eigen::Map<Eigen::MatrixXcd>& X,
                              Eigen::Map<Eigen::MatrixXcd>& D) {
    CTSolverBase::reconnect(X, D);

    std::size_t p_total = p_original_ + num_dummies_;
    std::size_t expected_r_size = X.rows() + p_total;
    if (r_.size() > 0 &&
        static_cast<std::size_t>(r_.size()) != expected_r_size) {
        throw std::invalid_argument(concat_msg(
            message_tag(), ": reconnect(): the saved residual has ", r_.size(),
            " entries, and the augmented system of X and D has ", expected_r_size, "."));
    }
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
