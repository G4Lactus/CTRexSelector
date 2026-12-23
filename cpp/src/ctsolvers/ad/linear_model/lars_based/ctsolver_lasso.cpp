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
// Core executeStep()
// ============================================================================

void CTLASSO_Solver::executeStep(std::size_t T_stop, bool early_stop) {
    validateConnected();

    // Set openMP dominance for the entire algorithm
    EigenSingleThreadGuard eigen_single_thread_guard;

    while (currentStep_ < maxSteps_ &&
           !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics, adopted 2026-08-15 with the reference fix). The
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
                    Cmax_active, std::abs(getColumn(a_idx).dot(r_)));
            }
            if (Cmax_active < 100 * eps_) {
                logInfo("Active |corr| approx. 0 after drop; terminating.");
                break;
            }

            currentStep_++;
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

            Eigen::VectorXcd phase_vec = phaseVector();
            Eigen::VectorXcd w_A = equiangularDirection(phase_vec);
            Eigen::VectorXcd u = equiangularVector(w_A);

            auto [gamma_entry, a] = computeStepSize(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<Scalar, Scalar>> excluded_ac;
            for (std::size_t v : excluded) {
                excluded_ac.emplace_back(
                    getColumn(v).dot(u),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = capGammaByExcluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = computeGammaSignChange(gamma_entry, drops, w_A);

            updateBetaPath(w_A, gamma);
            r_ -= gamma * u;
            updateCorrelations(gamma, a);

            // Re-admit the excluded variables with EXACT correlations
            for (std::size_t v : excluded) {
                inactives_.push_back(v);
                refreshDroppedCorrelation(v);
            }

            const std::size_t removals_before = num_removals_;
            processLassoDrops(drops);
            recordBetaStep();
            drop_recovery_pending_ = (num_removals_ > removals_before);

            double rss_rec = r_.squaredNorm();
            RSS_.push_back(rss_rec);
            R2_.push_back(1.0 - rss_rec / RSS_[0]);
            updateDummyTracking();
            DoF_.push_back(actives_.size() + (intercept_ ? 1 : 0));
            updateInactiveSet();
            continue;
        }
        drop_recovery_pending_ = false;  // actives emptied: fall through

        // ========================================================
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = findTiedMaxCorrelations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            logInfo("Max |corr| approx. 0 or no variables to add; terminating.");
            break;
        }
        pruneTiedDummies(new_vars, T_stop, early_stop);

        // Match the ctlars R reference: exactly ONE variable joins per step
        // (deliberate deviation from the real-valued TLASSO tie-add; the
        // remaining tied candidates persist to the next iteration).
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Increment step counter and record lambda
        // ========================================================
        currentStep_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 3: Active set update (Hermitian Cholesky rank-1)
        // ========================================================
        actions_.emplace_back(updateActiveSet(new_vars));
        if (actives_.empty() || R_.size() == 0) {
            logWarning("Active set or Cholesky is empty; aborting.");
            // Roll back the aborted step so actions_/lambda_ stay aligned
            // with the diagnostics arrays (rejections remain recorded in
            // dropped_indices_) and rebuild inactives_ so dropped columns
            // cannot be re-selected.
            actions_.pop_back();
            lambda_.pop_back();
            currentStep_--;
            updateInactiveSet();
            break;
        }

        // ========================================================
        // STEP 4: Equi-angular computations (phase-aligned)
        // ========================================================
        Eigen::VectorXcd phase_vec = phaseVector();
        Eigen::VectorXcd w_A = equiangularDirection(phase_vec);
        Eigen::VectorXcd u = equiangularVector(w_A);

        // ========================================================
        // STEP 5: Compute LARS step size and projection
        // ========================================================
        auto [gamma_entry, a] = computeStepSize(Cmax, u);

        // ========================================================
        // STEP 6: CT-LASSO modification - modulus-minimum drop check
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = computeGammaSignChange(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients and residuals
        // ========================================================
        updateBetaPath(w_A, gamma);
        r_ -= gamma * u;

        // ========================================================
        // STEP 8: Update correlations (Kahan increment is valid for the
        // pre-drop inactive set; the drop refresh below overwrites the
        // entries of any dropped variables)
        // ========================================================
        updateCorrelations(gamma, a);

        // ========================================================
        // STEP 9: CT-LASSO drops, then snapshot
        // ========================================================
        const std::size_t removals_before = num_removals_;
        processLassoDrops(drops);
        // Record after the drops so this step's snapshot has the dropped
        // coefficients at exactly zero (absent from the support).
        recordBetaStep();
        // A drop ends the breakpoint: the NEXT iteration is a recovery
        // step along the reduced active set (no addition; see STEP 0).
        drop_recovery_pending_ = (num_removals_ > removals_before);

        // ========================================================
        // STEP 10: Update diagnostics and tracking
        // ========================================================
        double rss = r_.squaredNorm();
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);

        updateDummyTracking();
        DoF_.push_back(actives_.size() + (intercept_ ? 1 : 0));

        // ========================================================
        // STEP 11: Update inactive set for next iteration (collinearity)
        // ========================================================
        updateInactiveSet();
    }
}


// ============================================================================
// Serialization
// ============================================================================

void CTLASSO_Solver::save(const std::string& filename) const { saveImpl(*this, filename); }


CTLASSO_Solver CTLASSO_Solver::load(const std::string& filename,
                                    Eigen::Map<Eigen::MatrixXcd>& X,
                                    Eigen::Map<Eigen::MatrixXcd>& D) {
    return loadImpl<CTLASSO_Solver>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */
