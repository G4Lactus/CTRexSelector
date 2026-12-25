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
#include <limits>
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
    : CTSolverLARS(checked_design(X, options.lambda2), D, y, options),
      lambda2_(options.lambda2),
      d1_(std::sqrt(options.lambda2)),
      d2_(1.0 / std::sqrt(1.0 + options.lambda2)),
      l1_norm_(0.0) {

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

    // Max steps setup (8x is the Hastie rule supporting variable cycling)
    max_steps_ = 8 * max_actives_;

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
        current_step_ < max_steps_ &&
        !inactives_.empty() &&
        actives_.size() < max_actives_ &&
        (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)
    ) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics, as in the real-valued reference; see
        // CTSolverLASSO::execute_step). No variable joins: the path
        // moves along the REDUCED active set with the EN-modified
        // correlation level until an inactive genuinely catches up.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // EN-modified correlation level of the reduced active set
            const Eigen::Index n_obs = y_.size();
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                const Scalar corr_obs =
                    get_column(a_idx).dot(r_.head(n_obs));
                const Scalar corr_pen =
                    d1_ * r_(n_obs + static_cast<Eigen::Index>(a_idx));
                Cmax_active = std::max(
                    Cmax_active, std::abs((corr_obs + corr_pen) * d2_));
            }
            if (Cmax_active < 100 * eps_) {
                log_info("The correlation of the active set is about 0 after a drop, so the path ends here.");
                break;
            }

            current_step_++;
            actions_.emplace_back();  // no ADD; cascading drops append

            // Exclude the just-dropped variables from candidacy for THIS
            // step (see last_dropped_vars_); re-added before the exact
            // EN correlation recompute below.
            std::vector<std::size_t> excluded;
            for (std::size_t v : last_dropped_vars_) {
                auto it = std::find(inactives_.begin(), inactives_.end(), v);
                if (it != inactives_.end()) {
                    excluded.push_back(v);
                    inactives_.erase(it);
                }
            }

            Eigen::VectorXcd phase_vec = phase_vector();
            Eigen::VectorXcd w_A = equiangular_direction(phase_vec);
            Eigen::VectorXcd u1 = equiangular_vector_u1(w_A);
            Eigen::VectorXcd u2 = equiangular_vector_u2(w_A);

            double gamma_entry = compute_step_size_enet(Cmax_active, u1, u2);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<Scalar, Scalar>> excluded_ac;
            for (std::size_t v : excluded) {
                const Eigen::Index vi = static_cast<Eigen::Index>(v);
                excluded_ac.emplace_back(
                    d2_ * (get_column(v).dot(u1) + d1_ * u2(vi)),
                    correlations_(vi));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_.head(u1.size()) -= gamma * u1;
            r_.tail(u2.size()) -= gamma * u2;

            double next_lambda = lambda_.back() - std::abs(gamma * A_A_);
            lambda_.push_back(std::max(0.0, next_lambda));

            double rss_rec = r_.head(y_.size()).squaredNorm();
            rss_.push_back(rss_rec);
            r2_.push_back(1.0 - rss_rec / rss_[0]);

            l1_norm_ = 0.0;
            for (std::size_t j : actives_) {
                l1_norm_ += std::abs(running_beta(j));
            }
            l1_norm_ /= d2_;

            // Re-admit the excluded variables; the full EN recompute
            // below refreshes their correlations exactly.
            for (std::size_t v : excluded) { inactives_.push_back(v); }

            update_correlations_enet();
            const std::size_t removals_before = num_removals_;
            process_lasso_drops(drops);
            record_beta_step();
            drop_recovery_pending_ = (num_removals_ > removals_before);

            update_dummy_tracking();
            dof_.push_back(actives_.size() + intercept_dof());
            update_inactive_set();
            continue;
        }
        drop_recovery_pending_ = false;  // actives emptied: fall through

        // ========================================================
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // Match the ctlars R reference: exactly ONE variable joins per step
        // (deliberate deviation from the real-valued TENET tie-add).
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Active set update
        // ========================================================

        // Exact L1 tracking: initialize at step 0
        // (matches R: penalty <- max(abs(Cvec)))
        if (current_step_ == 0 && lambda_.empty()) {
            lambda_.push_back(Cmax);
        }

        current_step_++;
        actions_.emplace_back(update_active_set(new_vars));

        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            // Roll back the aborted step (the initial lambda_ entry is
            // kept; rejections remain recorded in dropped_indices_) and
            // rebuild inactives_ so dropped columns cannot be re-selected.
            actions_.pop_back();
            current_step_--;
            update_inactive_set();
            break;
        }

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
        // STEP 5: Update max_actives_ if collinear variables were
        // discovered. For EN (lambda2 > 0) all non-collinear variables
        // can be active.
        // ========================================================
        if (any_dropped_) {
            std::size_t p_total = p_original_ + num_dummies_;
            max_actives_ = (lambda2_ > 0)
                ? p_total - dropped_indices_.size()
                : std::min(p_total - dropped_indices_.size(), effective_n_);
        }

        // ========================================================
        // STEP 6: Compute step size gamma (entry + drop candidates)
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma_entry = compute_step_size_enet(Cmax, u1, u2);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: State updates
        // ========================================================

        // Update beta path (running coefficients; snapshot after drops)
        update_beta_path(w_A, gamma);

        // Update augmented residuals
        r_.head(u1.size()) -= gamma * u1;
        r_.tail(u2.size()) -= gamma * u2;

        // Update penalty/lambda: penalty[k] = penalty[k-1] - |gamma * A|
        // -> tracks the decreasing L1 constraint along the path
        double next_lambda = lambda_.back() - std::abs(gamma * A_A_);
        lambda_.push_back(std::max(0.0, next_lambda));

        // Update diagnostics (observation part only)
        double rss = r_.head(y_.size()).squaredNorm();
        rss_.push_back(rss);
        r2_.push_back(1.0 - rss / rss_[0]);

        // L1 norm (sum of moduli) of the active coefficients (running
        // state holds this step's values; drops below zero their entries)
        l1_norm_ = 0.0;
        for (std::size_t j : actives_) {
            l1_norm_ += std::abs(running_beta(j));
        }
        l1_norm_ /= d2_;

        // ========================================================
        // STEP 8: EN correlation refresh, drops, snapshot
        // ========================================================
        update_correlations_enet();
        const std::size_t removals_before = num_removals_;
        process_lasso_drops(drops);
        // Record after the drops so this step's snapshot has the dropped
        // coefficients at exactly zero (absent from the support).
        record_beta_step();
        // A drop ends the breakpoint: the NEXT iteration is a recovery
        // step along the reduced active set (no addition; see STEP 0).
        drop_recovery_pending_ = (num_removals_ > removals_before);

        // CT-ENET: record dummy count and DoF after all adds/removes
        update_dummy_tracking();
        dof_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 9: Update inactive set (collinearity rebuild)
        // ========================================================
        update_inactive_set();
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
    double d3 = 1.0 + lambda2_;
    double xtx = (xnew.squaredNorm() + lambda2_) / d3;  // real diagonal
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
    double rpp{};
    int new_rank = static_cast<int>(R_.rows());

    if (rpp_sq < eps * xtx) {
        // xnew is numerically in span(X_A): defensive eps, no rank increment
        rpp = eps;
    } else {
        rpp = std::sqrt(rpp_sq);
        ++new_rank;
    }

    Eigen::MatrixXcd new_R = Eigen::MatrixXcd::Zero(
        static_cast<Eigen::Index>(m) + 1, static_cast<Eigen::Index>(m) + 1);
    new_R.topLeftCorner(static_cast<Eigen::Index>(m),
                       static_cast<Eigen::Index>(m)) = R_;
    new_R.block(0, static_cast<Eigen::Index>(m),
               static_cast<Eigen::Index>(m), 1) = r;
    new_R(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m)) =
        Scalar(rpp, 0.0);

    last_update_R_rank_ = new_rank;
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
    const Eigen::Ref<const Eigen::VectorXcd>& u2) const {

    // Case 1: active set saturated: take the full step
    if (actives_.size() >= max_actives_) { return Cmax / A_A_; }

    // Case 2: joining times over the inactives via the complex
    // equi-correlation quadratic |C_j - gamma a_j| = Cmax - gamma A_A
    // (starts at the full step Cmax / A_A, which caps the step: a finite
    // start, since the library uses no infinities as sentinels)
    double gamma_min = Cmax / A_A_;

    for (std::size_t j : inactives_) {
        Eigen::Index jj = static_cast<Eigen::Index>(j);

        // EN-modified projection: a_j = d2 * (x_j^H u1 + d1 * u2(j))
        Scalar a_j = d2_ * (get_column(j).dot(u1) + d1_ * u2(jj));
        Scalar c_j = correlations_(jj);

        // Complex equi-correlation quadratic (guards from the ctlars R
        // reference; same relationship CT-LARS has to the real TLARS)
        const double qa = std::norm(a_j) - A_A_ * A_A_ + eps_;
        const double qb = -2.0 * (std::real(std::conj(a_j) * c_j) -
                                  Cmax * A_A_);
        const double qc = std::norm(c_j) - Cmax * Cmax;
        const double disc = std::max(qb * qb - 4.0 * qa * qc + eps_,
                                     1e-2 * eps_);
        const double sqrt_disc = std::sqrt(disc);

        const double g1 = (-qb + sqrt_disc) / (2.0 * qa);
        const double g2 = (-qb - sqrt_disc) / (2.0 * qa);

        if (g1 > eps_ && fpc::isfinite(g1) && g1 < gamma_min) {
            gamma_min = g1;
        }
        if (g2 > eps_ && fpc::isfinite(g2) && g2 < gamma_min) {
            gamma_min = g2;
        }
    }

    return gamma_min;
}


void CTSolverENET::refresh_dropped_correlation(std::size_t dropped_var) {
    // EN-specific correlation for potential re-entry over the augmented
    // residual: C_j = (x_j^H r_obs + d1 * r_coef(j)) * d2
    Eigen::Index n = X_->rows();
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    Scalar corr_obs = get_column(dropped_var).dot(r_.head(n));
    Scalar corr_pen = d1_ * r_(n + j);
    correlations_(j) = (corr_obs + corr_pen) * d2_;
    correlation_compensation_(j) = Scalar(0.0, 0.0);
}


// ============================================================================
// Output & Accessors
// ============================================================================

std::vector<double> CTSolverENET::get_cp() const {
    std::vector<double> cp_out;

    // If no RSS or DoF information, return empty
    if (rss_.empty() || dof_.empty()) { return cp_out; }

    // Derive n from serialized state so Cp is available on disconnected
    // solvers
    std::size_t n = effective_n_ + intercept_dof();
    double rss_final = rss_.back();
    double p_total = static_cast<double>(p_original_ + num_dummies_);

    if (!fpc::isfinite(rss_final) || rss_final <= 0) {
        cp_out.assign(rss_.size(), fpc::quiet_nan());
        return cp_out;
    }

    // The residual-variance estimate rss_final / (n - p_total - 1)
    // requires n > p_total + 1; in the high-dimensional regime (typical
    // for CT-Rex) Cp is undefined — return NaN instead of garbage.
    if (static_cast<double>(n) - p_total - 1.0 <= 0.0) {
        cp_out.assign(rss_.size(), fpc::quiet_nan());
        return cp_out;
    }

    cp_out.reserve(rss_.size());
    for (std::size_t k = 0; k < rss_.size(); ++k) {
        double dof = static_cast<double>(dof_[k]);

        if (dof_[k] < n && rss_[k] > 0 && fpc::isfinite(rss_[k])) {
            // Matches R enet: ((n - m - 1) * RSS) / RSS_final - n + 2 * df
            double cp_val =
                ((static_cast<double>(n) - p_total - 1.0) * rss_[k]) /
                    rss_final -
                static_cast<double>(n) + 2.0 * dof;
            cp_out.push_back(cp_val);
        } else {
            cp_out.push_back(fpc::quiet_nan());
        }
    }

    return cp_out;
}


Eigen::VectorXcd CTSolverENET::get_beta(int step) const {
    if (beta_path_sparse_.empty()) {
        throw std::logic_error(
            concat_msg(message_tag(), ": get_beta(): no path is available.")
        );
    }
    // -1 reads the last step; another negative step is no step of the path
    std::size_t use_step = (step < 0) ? beta_path_sparse_.size() - 1
                                      : static_cast<std::size_t>(step);
    if (step < -1 || use_step >= beta_path_sparse_.size()) {
        throw std::out_of_range(
            concat_msg(message_tag(), ": get_beta(): step must be in [0, ", beta_path_sparse_.size() - 1,
                      "], or -1 for the last step. Got: ", step)
        );
    }

    // Recover naive elastic-net coefficients (beta_pure = beta_aug / d2)
    // BEFORE de-normalization — the order is load-bearing.
    Eigen::VectorXcd coef = Eigen::VectorXcd::Zero(
        static_cast<Eigen::Index>(p_original_ + num_dummies_));
    const SparseBetaStep& s = beta_path_sparse_[use_step];
    for (std::size_t k = 0; k < s.idx.size(); ++k) {
        coef(static_cast<Eigen::Index>(s.idx[k])) = s.val[k];
    }
    coef /= d2_;

    if (normalize_) {
        if (X_scales_.size() > 0) coef.head(p_original_).array() /= X_scales_.array();
        if (D_scales_.size() > 0) coef.tail(num_dummies_).array() /= D_scales_.array();
    }
    return coef;
}


SparseBetaPath CTSolverENET::get_beta_path() const {
    // EN-specific: divide by d2 = 1/sqrt(1+lambda2) first, then
    // de-normalize by the column norms (pre_divisor seam). Matches R enet
    // post-processing: beta.pure <- beta.pure / d2
    return make_scaled_sparse_path(d2_);
}


double CTSolverENET::get_alpha() const {
    // Mixing parameter alpha = lambda1 / (lambda1 + lambda2)
    if (lambda_.empty()) { return 1.0; }

    // lambda_ holds the initial penalty plus one entry per step; the
    // current value lives at index current_step_.
    std::size_t idx = std::min(current_step_, lambda_.size() - 1);

    double lambda1 = lambda_[idx];
    double total = lambda1 + lambda2_;
    // Guard against division by zero (both penalties zero)
    if (total < eps_) { return 1.0; }
    return lambda1 / total;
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
