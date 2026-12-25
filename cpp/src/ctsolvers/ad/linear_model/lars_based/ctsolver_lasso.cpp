// ============================================================================
// ctsolver_lasso.cpp
// ============================================================================
/**
 * @file ctsolver_lasso.cpp
 *
 * @brief Implementation of the Complex Terminating LASSO (CT-LASSO) solver
 * class, extending the CT-LARS solver.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lasso.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::lars_based namespace
namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================
// Core execute_step()
// ============================================================================

void CTSolverLASSO::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Eigen's own products run on one thread for the whole step, the regions of the solver take its budget
    const EigenThreadBudgetGuard one_eigen_thread(1);

    while (current_step_ < max_steps_ &&
           !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics, as in the real-valued reference). The
        // previous step ended in a drop, so NO variable joins: the
        // path moves along the REDUCED active set until an inactive
        // genuinely catches up. Without this, the just-dropped
        // variable — still exactly at the equicorrelation level — is
        // re-added immediately and rides a non-lasso branch.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // Correlation-modulus level of the reduced active set
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                Cmax_active = std::max(
                    Cmax_active, std::abs(get_column(a_idx).dot(r_)));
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

            auto [gamma_entry, a] = compute_step_size(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<Scalar, Scalar>> excluded_ac;
            for (std::size_t v : excluded) {
                excluded_ac.emplace_back(
                    get_column(v).dot(u),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_ -= gamma * u;
            update_correlations(gamma, a);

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
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // Match the ctlars R reference: exactly ONE variable joins per step
        // (deliberate deviation from the real-valued TLASSO tie-add; the
        // remaining tied candidates persist to the next iteration).
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Increment step counter and record lambda
        // ========================================================
        current_step_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 3: Active set update (Hermitian Cholesky rank-1)
        // ========================================================
        actions_.emplace_back(update_active_set(new_vars));
        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            // Roll back the aborted step so actions_/lambda_ stay aligned
            // with the diagnostics arrays (rejections remain recorded in
            // dropped_indices_) and rebuild inactives_ so dropped columns
            // cannot be re-selected.
            actions_.pop_back();
            lambda_.pop_back();
            current_step_--;
            update_inactive_set();
            break;
        }

        // ========================================================
        // STEP 4: Equi-angular computations (phase-aligned)
        // ========================================================
        Eigen::VectorXcd phase_vec = phase_vector();
        Eigen::VectorXcd w_A = equiangular_direction(phase_vec);
        Eigen::VectorXcd u = equiangular_vector(w_A);

        // ========================================================
        // STEP 5: Compute LARS step size and projection
        // ========================================================
        auto [gamma_entry, a] = compute_step_size(Cmax, u);

        // ========================================================
        // STEP 6: CT-LASSO modification - modulus-minimum drop check
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients and residuals
        // ========================================================
        update_beta_path(w_A, gamma);
        r_ -= gamma * u;

        // ========================================================
        // STEP 8: Update correlations (Kahan increment is valid for the
        // pre-drop inactive set; the drop refresh below overwrites the
        // entries of any dropped variables)
        // ========================================================
        update_correlations(gamma, a);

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
// Serialization
// ============================================================================

void CTSolverLASSO::save(const std::string& filename) const { save_impl(*this, filename); }


CTSolverLASSO CTSolverLASSO::load(const std::string& filename,
                                    Eigen::Map<Eigen::MatrixXcd>& X,
                                    Eigen::Map<Eigen::MatrixXcd>& D) {
    return load_impl<CTSolverLASSO>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
