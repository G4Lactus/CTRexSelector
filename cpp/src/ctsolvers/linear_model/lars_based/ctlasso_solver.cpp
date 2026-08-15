// ============================================================================
// ctlasso_solver.cpp
// ============================================================================
/**
 * @file ctlasso_solver.cpp
 *
 * @brief Implementation of the Complex Terminating LASSO (CT-LASSO) solver
 * class, extending the CT-LARS solver.
 */
// ============================================================================

// std includes
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/linear_model/lars_based/ctlasso_solver.hpp>

// utils includes
#include <ctrex_utils/openmp/utils_openmp.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::linear_model::lars_based namespace
namespace ctrex::ctsolvers::linear_model::lars_based {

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
        processLassoDrops(drops);
        // Record after the drops so this step's snapshot has the dropped
        // coefficients at exactly zero (absent from the support).
        recordBetaStep();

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
} /* End of namespace ctrex::ctsolvers::linear_model::lars_based */
