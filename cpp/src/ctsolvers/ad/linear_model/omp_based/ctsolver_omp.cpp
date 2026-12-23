// ============================================================================
// ctsolver_omp.cpp
// ============================================================================
/**
 * @file ctsolver_omp.cpp
 *
 * @brief Implementation of the Complex Terminating Orthogonal Matching
 * Pursuit (CT-OMP) solver.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/omp_based/ctsolver_omp.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::ad::linear_model::omp_based namespace
namespace ctrex::ctsolvers::ad::linear_model::omp_based {

// ============================================================================
// Constructor Implementation
// ============================================================================

CTOMP_Solver::CTOMP_Solver(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    bool normalize,
    bool intercept,
    bool verbose,
    SolverTypeOMPBased algorithm_type,
    ScalingMode scaling_mode)
    : CTSolver_Base(X, D, y, normalize, intercept, verbose, scaling_mode),
      algo_type_(algorithm_type) {

    // 1. Inherited preprocessing (CT convention: normalize controls
    // centering AND scaling — deviation from the real reference's
    // normalize_ || intercept_ gate, documented in the header)
    dropped_indices_.clear();
    if (normalize_) { preprocess(); }
    initializeInactives();

    // 2. State limits
    std::size_t p_tot = p_original_ + num_dummies_;
    max_actives_ = std::min(p_tot - dropped_indices_.size(), effective_n_);
    maxSteps_ = 8 * std::min(max_actives_, effective_n_);

    logInfo(concatMsg(
            solverTypeToString(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_tot, " (", p_original_, " real + ",
            num_dummies_, " dummies)\n",
            "  Max steps: ", maxSteps_, "\n"
    ));

    // 3. Initialize state
    r_ = y_;
    initBetaPathStorage();

    double rss = y_.squaredNorm();
    RSS_.emplace_back(rss);
    R2_.emplace_back(0.0);
    DoF_.emplace_back(intercept_ ? 1 : 0);
    dummies_at_step_.reserve(maxSteps_ + 1);
    dummies_at_step_.push_back(0);

    // 4. Initial correlations (c_j = x_j^H y). No Kahan compensation —
    // OMP recomputes correlations from the exact residual every step.
    initializeCorrelations();
}

// Delegator constructors
CTOMP_Solver::CTOMP_Solver(SolverTypeOMPBased type)
    : CTSolver_Base(), algo_type_(type) {}
CTOMP_Solver::CTOMP_Solver()
    : CTSolver_Base(), algo_type_(SolverTypeOMPBased::CTOMP) {}


// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void CTOMP_Solver::executeStep(std::size_t T_stop, bool early_stop) {
    validateConnected();
    // Set openMP dominance for the entire algorithm
    EigenSingleThreadGuard eigen_single_thread_guard;

    while (currentStep_ < maxSteps_ && !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = findTiedMaxCorrelations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            logInfo("Max |corr| approx. 0 or no variables to add; exiting.");
            break;
        }
        pruneTiedDummies(new_vars, T_stop, early_stop);
        applyExchangeableTieBreak(new_vars);
        // NOTE: unlike the LARS family, no resize(1) — OMP admits all
        // eps-tied candidates in one step.

        // ========================================================
        // STEP 2: Active set update
        // ========================================================
        actions_.emplace_back(updateActiveSet(new_vars));
        if (actives_.empty() || R_.size() == 0) {
            logWarning("Active set or Cholesky is empty; aborting.");
            // Roll back the aborted step so actions_ stays aligned with
            // the diagnostics arrays (rejections remain recorded in
            // dropped_indices_) and rebuild inactives_ so dropped columns
            // cannot be re-selected (target alignment invariant; the
            // reference breaks without rollback).
            actions_.pop_back();
            updateInactiveSet();
            break;
        }

        // ========================================================
        // STEP 3: Beta path and residuals
        // ========================================================
        currentStep_++;
        updateBetaPath();
        updateResiduals();

        double rss = r_.squaredNorm();
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);
        updateDummyTracking();
        DoF_.push_back(actives_.size() + (intercept_ ? 1 : 0));

        // ========================================================
        // STEP 4: Inactives and correlations update
        // ========================================================
        updateInactiveSet();
        updateCorrelations();
    }
}

// ============================================================================
// Math Helpers (routed via getColumn)
// ============================================================================

void CTOMP_Solver::updateCorrelations() {
    refreshInactiveCorrelations();
}


std::vector<int> CTOMP_Solver::updateActiveSet(
    const std::vector<std::size_t>& new_vars) {
    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // updateR never mutates R_, so only the rank needs restoring on
        // rejection (CTLARS pattern; the reference TOMP's R_ backup is
        // unnecessary here).
        int rankR_backup = last_updateR_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXcd newR = updateR(getColumn(j_new), eps_);

        if (last_updateR_rank_ == static_cast<int>(active_size_backup)) {
            last_updateR_rank_ = rankR_backup;
            dropped_indices_.push_back(j_new);
            actions_this_step.push_back(actionDrop(j_new));
            any_dropped_ = true;
            logWarning(concatMsg("Variable ", j_new, " collinear; dropped."));
        } else {
            R_ = newR;
            actives_.push_back(j_new);
            actions_this_step.push_back(actionAdd(j_new));
            num_additions_++;
            std::erase(inactives_, j_new);
            if (j_new >= dummy_start_idx_) count_active_dummies_++;
        }
    }
    return actions_this_step;
}


void CTOMP_Solver::updateBetaPath() {
    std::size_t k = actives_.size();
    Eigen::VectorXcd b(static_cast<Eigen::Index>(k));
    for (std::size_t i = 0; i < k; ++i) {
        // b_i = x_i^H y (Eigen dot conjugates the left factor)
        b(static_cast<Eigen::Index>(i)) = getColumn(actives_[i]).dot(y_);
    }

    // Hermitian normal equations (X_A^H X_A) beta = X_A^H y via
    // R^H (R beta) = b — the exact complex least-squares refit.
    Eigen::VectorXcd u = backsolveAdjoint(R_, b);
    Eigen::VectorXcd beta_A = backsolve(R_, u);

    // Full OLS refit: the step's support IS the active set.
    setRunningBeta(actives_, beta_A);
    recordBetaStep();
}


void CTOMP_Solver::updateResiduals() {
    r_ = y_;
    std::size_t k = actives_.size();

    for (std::size_t i = 0; i < k; ++i) {
        std::size_t j = actives_[i];
        r_ -= getColumn(j) * runningBeta(j);
    }
}


// ============================================================================
// Serialization
// ============================================================================

void CTOMP_Solver::save(const std::string& filename) const { saveImpl(*this, filename); }


CTOMP_Solver CTOMP_Solver::load(const std::string& filename,
                                Eigen::Map<Eigen::MatrixXcd>& X,
                                Eigen::Map<Eigen::MatrixXcd>& D) {
    return loadImpl<CTOMP_Solver>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::omp_based */
