// ============================================================================
// ctsolver_ienet.cpp
// ============================================================================
/**
 * @file ctsolver_ienet.cpp
 *
 * @brief Implementation of the Complex Terminating Informed Elastic Net
 * (CT-IENET) solver via the native pathwise CT-LARS-IEN algorithm.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_ienet.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>

// ============================================================================

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

namespace fpc = ctrex::cutils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

CTSolverIENET::CTSolverIENET(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    const Eigen::VectorXi& groups,
    const CTSolverOptions& options
)
    : CTSolverLARS(checked_design(X, D, options.lambda2, groups), D, y, options),
      lambda2_(options.lambda2),
      groups_(groups) {

    // The arguments were checked by checked_design() before the base
    // constructor preprocessed X and D in place; groups are contiguous ids.
    const std::size_t p = p_original_;
    const std::size_t L = num_dummies_;
    M_ = static_cast<std::size_t>(groups_.maxCoeff()) + 1;

    // ---- Unified group mapping (dummy layers share their variable's group)
    group_of_unified_.assign(p + L, -1);
    for (std::size_t j = 0; j < p; ++j) {
        group_of_unified_[j] = groups_(static_cast<Eigen::Index>(j));
    }
    for (std::size_t t = 0; t < L; ++t) {
        group_of_unified_[p + t] = groups_(static_cast<Eigen::Index>(t % p));
    }

    // ---- Group sizes p_m (REAL sizes) and derived constants ---------------
    group_size_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M_));
    for (std::size_t j = 0; j < p; ++j) {
        group_size_(groups_(static_cast<Eigen::Index>(j))) += 1.0;
    }
    l2_over_pm_ = lambda2_ * group_size_.cwiseInverse();
    group_sums_ = Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(M_));
    group_dir_sums_ = Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(M_));
    sigma_drop_offset_ = Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(M_));

    // ---- State limits: rank(X^H X + lambda2 W) <= effective_n + M ---------
    std::size_t pcols_available = p + L - dropped_indices_.size();
    if (lambda2_ > 0.0) {
        max_actives_ = std::min(pcols_available, effective_n_ + M_);
    } else {
        max_actives_ = std::min(pcols_available, effective_n_);
    }
    max_steps_ = 8 * max_actives_;

    // The CTLARS base constructor already computed correlations_ = X^H y
    // over all inactive columns; at initialization sigma = 0, so the
    // modified correlations coincide with the plain ones.
}


Eigen::Map<Eigen::MatrixXcd>& CTSolverIENET::checked_design(Eigen::Map<Eigen::MatrixXcd>& X,
                                                            const Eigen::Map<Eigen::MatrixXcd>& D,
                                                            double lambda2,
                                                            const Eigen::VectorXi& groups) {
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        std::ostringstream msg;
        msg << "CTIENET: lambda2 must be >= 0. Got: " << ctrex::cutils::text::number(lambda2);
        throw std::invalid_argument(msg.str());
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure (mirrors CTSolverIENETAug) ---------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "CTIENET: groups must have one entry per predictor. Got: " + std::to_string(groups.size()) +
            " entries and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "CTIENET: the group ids must run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(groups(j)));
        }
        if (groups(j) > max_id) { max_id = groups(j); }
    }
    const std::size_t M = static_cast<std::size_t>(max_id + 1);
    std::vector<bool> seen(M, false);
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        seen[static_cast<std::size_t>(groups(j))] = true;
    }
    for (std::size_t m = 0; m < M; ++m) {
        if (!seen[m]) {
            throw std::invalid_argument(
                "CTIENET: the group ids must run from 0 to M - 1 without gaps. The id " +
                std::to_string(m) + " is missing.");
        }
    }

    // An empty X (p = 0) is refused by the base constructor right after.
    if (lambda2 > 0.0 && L > 0 && p > 0 && L % p != 0) {
        throw std::invalid_argument(
            "CTIENET: the number of dummies must be a multiple of p, one group-aligned dummy layer "
            "per p columns. Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
    }
    return X;
}


// ============================================================================
// Core execute_step()
// ============================================================================

void CTSolverIENET::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Eigen's own products run on one thread for the whole step, the regions of the solver take its budget
    const EigenThreadBudgetGuard one_eigen_thread(1);

    while (current_step_ < max_steps_ &&
           !inactives_.empty() &&
           actives_.size() < max_actives_ &&
           (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics, as in the real-valued reference; see
        // CTSolverLASSO::execute_step). No variable joins: the path
        // moves along the REDUCED active set with the IEN-modified
        // correlation level until an inactive genuinely catches up.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // IEN-modified correlation level of the reduced active set
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                const int g_a = group_of_unified_[a_idx];
                const Scalar c_a = get_column(a_idx).dot(r_) -
                                   l2_over_pm_(g_a) * group_sums_(g_a);
                Cmax_active = std::max(Cmax_active, std::abs(c_a));
            }
            if (Cmax_active < 100 * eps_) {
                log_info("The correlation of the active set is about 0 after a drop, so the path ends here.");
                break;
            }

            current_step_++;
            lambda_.push_back(Cmax_active);
            actions_.emplace_back();  // no ADD; cascading drops append

            // Exclude the just-dropped variables from candidacy for THIS
            // step (see last_dropped_vars_); re-added with an exact
            // correlation refresh after the move.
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
            Eigen::VectorXcd u = equiangular_vector(w_A);
            compute_group_dir_sums(w_A);

            auto [gamma_entry, a] = compute_step_size_ienet(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<Scalar, Scalar>> excluded_ac;
            for (std::size_t v : excluded) {
                const int g_v = group_of_unified_[v];
                excluded_ac.emplace_back(
                    get_column(v).dot(u) +
                        l2_over_pm_(g_v) * group_dir_sums_(g_v),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_ -= gamma * u;
            group_sums_ += gamma * group_dir_sums_;

            update_correlations_ienet(gamma, a);

            // Re-admit the excluded variables with EXACT correlations
            for (std::size_t v : excluded) {
                inactives_.push_back(v);
                refresh_dropped_correlation(v);
            }

            const std::size_t removals_before = num_removals_;
            process_lasso_drops(drops);
            record_beta_step();
            drop_recovery_pending_ = (num_removals_ > removals_before);

            double rss_rec = r_.squaredNorm();
            rss_.push_back(rss_rec);
            r2_.push_back(1.0 - rss_rec / rss_[0]);
            update_dummy_tracking();
            dof_.push_back(actives_.size() + intercept_dof());
            update_inactive_set();
            continue;
        }
        drop_recovery_pending_ = false;  // actives emptied: fall through

        // ========================================================
        // STEP 1: Max modified-correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // Match the ctlars R reference: exactly ONE variable joins per step
        // (deliberate deviation from the real-valued TIENET tie-add).
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Increment step counter and record lambda
        // ========================================================
        current_step_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 3: Active set update (IEN Cholesky with group coupling)
        // ========================================================
        actions_.emplace_back(update_active_set_ienet(new_vars));

        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            // Roll back the aborted step so actions_/lambda_ stay aligned
            // with the diagnostics arrays and rebuild inactives_.
            actions_.pop_back();
            lambda_.pop_back();
            current_step_--;
            update_inactive_set();
            break;
        }

        // ========================================================
        // STEP 4: Equi-angular computation (phase-aligned) and the
        //         complex group direction sums tau
        // ========================================================
        Eigen::VectorXcd phase_vec = phase_vector();
        Eigen::VectorXcd w_A = equiangular_direction(phase_vec);
        Eigen::VectorXcd u = equiangular_vector(w_A);
        compute_group_dir_sums(w_A);

        // ========================================================
        // STEP 5: Compute IEN step size and projection
        // ========================================================
        auto [gamma_entry, a] = compute_step_size_ienet(Cmax, u);

        // ========================================================
        // STEP 6: CT-LASSO modification - modulus-minimum drop check
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients, residuals, group sums
        // ========================================================
        update_beta_path(w_A, gamma);
        r_ -= gamma * u;
        group_sums_ += gamma * group_dir_sums_;  // sigma_m drift along step

        // ========================================================
        // STEP 8: Update modified correlations
        // ========================================================
        update_correlations_ienet(gamma, a);

        // ========================================================
        // STEP 9: CT-LASSO drops, then snapshot
        // ========================================================
        const std::size_t removals_before = num_removals_;
        process_lasso_drops(drops);
        // Record after the drops so this step's snapshot has the dropped
        // coefficients at exactly zero (absent from the support).
        record_beta_step();
        // A drop ends the breakpoint: the NEXT iteration is a recovery
        // step along the reduced active set (no addition; see STEP 0).
        drop_recovery_pending_ = (num_removals_ > removals_before);

        // ========================================================
        // STEP 10: Update diagnostics and tracking
        // ========================================================
        double rss = r_.squaredNorm();
        rss_.push_back(rss);
        r2_.push_back(1.0 - rss / rss_[0]);

        update_dummy_tracking();
        dof_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 11: Update inactive set for next iteration (collinearity)
        // ========================================================
        update_inactive_set();
    }
}


// ============================================================================
// IEN-specific path machinery
// ============================================================================

std::vector<int> CTSolverIENET::update_active_set_ienet(
    const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // update_R_ienet never mutates R_, so only the rank needs restoring on
        // rejection (mirror of CTSolverLARS::update_active_set).
        int rank_R_backup = last_update_R_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXcd new_R = update_R_ienet(j_new, eps_);

        if (last_update_R_rank_ == static_cast<int>(active_size_backup)) {
            last_update_R_rank_ = rank_R_backup;
            dropped_indices_.push_back(j_new);
            actions_this_step.push_back(action_drop(j_new));
            any_dropped_ = true;
            log_warning(concat_msg("variable ", j_new, " (0-based) is collinear with the active set and was dropped."));
        } else {
            R_ = new_R;
            actives_.push_back(j_new);
            actions_this_step.push_back(action_add(j_new));
            num_additions_++;
            std::erase(inactives_, j_new);

            if (j_new >= dummy_start_index_) num_active_dummies_++;
        }
    }
    return actions_this_step;
}


Eigen::MatrixXcd CTSolverIENET::update_R_ienet(std::size_t j_new, double eps) {
    std::size_t m = actives_.size();
    const int g_new = group_of_unified_[j_new];
    const double coupling = l2_over_pm_(g_new);

    Eigen::Ref<const Eigen::VectorXcd> xnew = get_column(j_new);
    // IEN diagonal entry: |x_j|^2 + lambda2 / p_m (real).
    double xtx = xnew.squaredNorm() + coupling;

    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXcd new_R(1, 1);
        new_R(0, 0) = Scalar(std::sqrt(xtx), 0.0);
        last_update_R_rank_ = 1;
        return new_R;
    }

    // Hermitian cross products g_k = x_k^H x_new with the REAL within-group
    // coupling added for same-group actives.
    Eigen::VectorXcd cross_prod(static_cast<Eigen::Index>(m));
    for (std::size_t k = 0; k < m; ++k) {
        Scalar v = get_column(actives_[k]).dot(xnew);
        if (group_of_unified_[actives_[k]] == g_new) { v += coupling; }
        cross_prod(static_cast<Eigen::Index>(k)) = v;
    }

    Eigen::VectorXcd r = backsolve_adjoint(R_, cross_prod);
    double rpp_sq = xtx - r.squaredNorm();
    double rpp{};
    int new_rank = static_cast<int>(R_.rows());

    if (rpp_sq < eps * xtx) {
        rpp = eps;
    } else {
        rpp = std::sqrt(rpp_sq);
        ++new_rank;
    }

    Eigen::MatrixXcd new_R = Eigen::MatrixXcd::Zero(R_.rows() + 1, R_.cols() + 1);
    if (R_.rows() > 0 && R_.cols() > 0) {
        new_R.topLeftCorner(R_.rows(), R_.cols()) = R_;
    }
    if (r.size() > 0) {
        new_R.block(0, R_.cols(), R_.rows(), 1) = r;
    }
    new_R(R_.rows(), R_.cols()) = Scalar(rpp, 0.0);

    last_update_R_rank_ = new_rank;
    return new_R;
}


void CTSolverIENET::compute_group_dir_sums(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) {

    group_dir_sums_.setZero();
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        group_dir_sums_(group_of_unified_[actives_[k]]) +=
            w_A(static_cast<Eigen::Index>(k));
    }
}


std::pair<double, Eigen::VectorXcd> CTSolverIENET::compute_step_size_ienet(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXcd>& u) const {

    std::size_t num_inactives = inactives_.size();
    Eigen::VectorXcd a(num_inactives);
    double gamma = std::numeric_limits<double>::max();

    // Active set saturated at the rank bound: joining is disabled, but the
    // path still owes the terminal LS segment -- a zero crossing can
    // truncate it and re-open the bound (R lars: gamhat <- Cmax / A at
    // saturation). The joining rates are still needed for the incremental
    // correlation update, so only the entry roots are skipped.
    const bool saturated = actives_.size() >= max_actives_;

    [[maybe_unused]] const int nt =
        threads_for(static_cast<double>(X_->rows()) * static_cast<double>(num_inactives));
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        ctrex::cutils::openmp::team_probe::record();
        double local_gamma = std::numeric_limits<double>::max();

        #pragma omp for schedule(static) nowait
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];

            // IEN joining rate: a_j = x_j^H u + (lambda2/p_m) tau_m
            // (the group-coupling term is the drift of sigma_m along the
            // step — the penalty-row component of the augmented-system
            // inner product; it vanishes when G_m has no active members).
            Scalar a_j = get_column(j).dot(u) +
                         l2_over_pm_(g_j) * group_dir_sums_(g_j);
            a(static_cast<Eigen::Index>(i)) = a_j;
            if (saturated) { continue; }
            Scalar c_j = correlations_(static_cast<Eigen::Index>(j));

            // Complex equi-correlation quadratic (guards from the ctlars R
            // reference)
            const double qa = std::norm(a_j) - A_A_ * A_A_ + eps_;
            const double qb = -2.0 * (std::real(std::conj(a_j) * c_j) -
                                      Cmax * A_A_);
            const double qc = std::norm(c_j) - Cmax * Cmax;
            const double disc = std::max(qb * qb - 4.0 * qa * qc + eps_,
                                         1e-2 * eps_);
            const double sqrt_disc = std::sqrt(disc);

            const double g1 = (-qb + sqrt_disc) / (2.0 * qa);
            const double g2 = (-qb - sqrt_disc) / (2.0 * qa);

            if (g1 > eps_ && fpc::isfinite(g1) && g1 < local_gamma) {
                local_gamma = g1;
            }
            if (g2 > eps_ && fpc::isfinite(g2) && g2 < local_gamma) {
                local_gamma = g2;
            }
        }

        #pragma omp critical
        {
            if (local_gamma < gamma) { gamma = local_gamma; }
        }
    }

    if (saturated) {
        log_info("Active set at rank bound; joining disabled, "
                "terminal LS step.");
        return {Cmax / A_A_, a};
    }

    if (gamma == std::numeric_limits<double>::max()) {
        if (num_inactives == 0) {
            log_info("Inactive set empty; taking terminal LS step.");
        } else {
            log_warning(concat_msg("no valid step length among ", num_inactives,
                                 " inactive candidates, so the fallback step is used."));
        }
        return {Cmax / A_A_, a};
    }

    return {gamma, a};
}


void CTSolverIENET::update_correlations_ienet(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXcd>& a) {

    std::size_t num_inactives = inactives_.size();

    if ((current_step_ % kahan_refresh_interval_) == 0) {
        // Full refresh: recompute the complex group sums from the running
        // sparse coefficients first (removes incremental fp drift in
        // sigma), then the modified correlations
        // c_j = x_j^H r - (lambda2/p_m) sigma_m.
        //
        // The drop offset keeps the rebuild consistent with the residual
        // convention: complex drops zero nonzero-modulus coefficients
        // whose phantom contribution stays in r_ (never adjusted on
        // drops), so it must stay in sigma too — this is what makes the
        // native path agree with the row-augmented twin to machine
        // precision. The offset is exactly zero in real arithmetic.
        group_sums_ = sigma_drop_offset_;
        for (std::size_t s = 0; s < beta_idx_.size(); ++s) {
            group_sums_(group_of_unified_[beta_idx_[s]]) += beta_val_[s];
        }

        [[maybe_unused]] const int nt =
            threads_for(static_cast<double>(X_->rows()) * static_cast<double>(num_inactives));
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            ctrex::cutils::openmp::team_probe::record();
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];
            Eigen::Index ji = static_cast<Eigen::Index>(j);
            correlations_(ji) = get_column(j).dot(r_) -
                                l2_over_pm_(g_j) * group_sums_(g_j);
            correlation_compensation_(ji) = Scalar(0.0, 0.0);
        }
    } else {
        // An update of one number per variable: serial, starting a team costs more than the loop
        for (std::size_t i = 0; i < num_inactives; ++i) {
            Eigen::Index j = static_cast<Eigen::Index>(inactives_[i]);
            Scalar update = -gamma * a(static_cast<Eigen::Index>(i)) -
                             correlation_compensation_(j);
            Scalar temp = correlations_(j) + update;
            correlation_compensation_(j) = (temp - correlations_(j)) - update;
            correlations_(j) = temp;
        }
    }
}


void CTSolverIENET::refresh_dropped_correlation(std::size_t dropped_var) {
    const int g_j = group_of_unified_[dropped_var];
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    correlations_(j) = get_column(dropped_var).dot(r_) -
                       l2_over_pm_(g_j) * group_sums_(g_j);
    correlation_compensation_(j) = Scalar(0.0, 0.0);
}


void CTSolverIENET::on_coefficient_dropped(std::size_t dropped_var,
                                          const Scalar& value) {
    sigma_drop_offset_(group_of_unified_[dropped_var]) += value;
}


// ============================================================================
// Serialization
// ============================================================================

void CTSolverIENET::save(const std::string& filename) const { save_impl(*this, filename); }


CTSolverIENET CTSolverIENET::load(const std::string& filename,
                                    Eigen::Map<Eigen::MatrixXcd>& X,
                                    Eigen::Map<Eigen::MatrixXcd>& D) {
    return load_impl<CTSolverIENET>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
