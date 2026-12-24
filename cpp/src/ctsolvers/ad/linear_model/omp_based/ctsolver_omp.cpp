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

CTSolverOMP::CTSolverOMP(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    bool normalize,
    bool intercept,
    bool verbose,
    SolverTypeOMPBased algorithm_type,
    CTSolverScalingMode scaling_mode)
    : CTSolverBase(X, D, y, normalize, intercept, verbose, scaling_mode),
      algo_type_(algorithm_type) {

    // 1. Inherited preprocessing (CT convention: normalize controls
    // centering AND scaling — deviation from the real reference's
    // normalize_ || intercept_ gate, documented in the header)
    dropped_indices_.clear();
    if (normalize_) { preprocess(); }
    initialize_inactives();

    // 2. State limits
    std::size_t p_tot = p_original_ + num_dummies_;
    max_actives_ = std::min(p_tot - dropped_indices_.size(), effective_n_);
    max_steps_ = 8 * std::min(max_actives_, effective_n_);

    log_info(concat_msg(
            solver_type_to_string(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_tot, " (", p_original_, " real + ",
            num_dummies_, " dummies)\n",
            "  Max steps: ", max_steps_, "\n"
    ));

    // 3. Initialize state
    r_ = y_;
    init_beta_path_storage();

    double rss = y_.squaredNorm();
    rss_.emplace_back(rss);
    r2_.emplace_back(0.0);
    dof_.emplace_back(intercept_ ? 1 : 0);
    dummies_at_step_.reserve(max_steps_ + 1);
    dummies_at_step_.push_back(0);

    // 4. Initial correlations (c_j = x_j^H y). No Kahan compensation —
    // OMP recomputes correlations from the exact residual every step.
    initialize_correlations();
}

// Delegator constructors
CTSolverOMP::CTSolverOMP(SolverTypeOMPBased type)
    : CTSolverBase(), algo_type_(type) {}
CTSolverOMP::CTSolverOMP()
    : CTSolverBase(), algo_type_(SolverTypeOMPBased::CTOMP) {}


// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void CTSolverOMP::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    // Set openMP dominance for the entire algorithm
    EigenSingleThreadGuard eigen_single_thread_guard;

    while (current_step_ < max_steps_ && !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || num_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 1: Max correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);
        // NOTE: unlike the LARS family, no resize(1) — OMP admits all
        // eps-tied candidates in one step.

        // ========================================================
        // STEP 2: Active set update
        // ========================================================
        actions_.emplace_back(update_active_set(new_vars));
        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            // Roll back the aborted step so actions_ stays aligned with
            // the diagnostics arrays (rejections remain recorded in
            // dropped_indices_) and rebuild inactives_ so dropped columns
            // cannot be re-selected (target alignment invariant; the
            // reference breaks without rollback).
            actions_.pop_back();
            update_inactive_set();
            break;
        }

        // ========================================================
        // STEP 3: Beta path and residuals
        // ========================================================
        current_step_++;
        update_beta_path();
        update_residuals();

        double rss = r_.squaredNorm();
        rss_.push_back(rss);
        r2_.push_back(1.0 - rss / rss_[0]);
        update_dummy_tracking();
        dof_.push_back(actives_.size() + (intercept_ ? 1 : 0));

        // ========================================================
        // STEP 4: Inactives and correlations update
        // ========================================================
        update_inactive_set();
        update_correlations();
    }
}

// ============================================================================
// Math Helpers (routed via get_column)
// ============================================================================

void CTSolverOMP::update_correlations() {
    refresh_inactive_correlations();
}


std::vector<int> CTSolverOMP::update_active_set(
    const std::vector<std::size_t>& new_vars) {
    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // update_R never mutates R_, so only the rank needs restoring on
        // rejection (CTLARS pattern; the reference TOMP's R_ backup is
        // unnecessary here).
        int rank_R_backup = last_update_R_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXcd new_R = update_R(get_column(j_new), eps_);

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


void CTSolverOMP::update_beta_path() {
    std::size_t k = actives_.size();
    Eigen::VectorXcd b(static_cast<Eigen::Index>(k));
    for (std::size_t i = 0; i < k; ++i) {
        // b_i = x_i^H y (Eigen dot conjugates the left factor)
        b(static_cast<Eigen::Index>(i)) = get_column(actives_[i]).dot(y_);
    }

    // Hermitian normal equations (X_A^H X_A) beta = X_A^H y via
    // R^H (R beta) = b — the exact complex least-squares refit.
    Eigen::VectorXcd u = backsolve_adjoint(R_, b);
    Eigen::VectorXcd beta_A = backsolve(R_, u);

    // Full OLS refit: the step's support IS the active set.
    set_running_beta(actives_, beta_A);
    record_beta_step();
}


void CTSolverOMP::update_residuals() {
    r_ = y_;
    std::size_t k = actives_.size();

    for (std::size_t i = 0; i < k; ++i) {
        std::size_t j = actives_[i];
        r_ -= get_column(j) * running_beta(j);
    }
}


// ============================================================================
// Serialization
// ============================================================================

void CTSolverOMP::save(const std::string& filename) const { save_impl(*this, filename); }


CTSolverOMP CTSolverOMP::load(const std::string& filename,
                                Eigen::Map<Eigen::MatrixXcd>& X,
                                Eigen::Map<Eigen::MatrixXcd>& D) {
    return load_impl<CTSolverOMP>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::omp_based */
