// ============================================================================
// ctlars_solver.cpp
// ============================================================================
/**
 * @file ctlars_solver.cpp
 *
 * @brief Implementation (.cpp) file for the Complex Terminating Least Angle
 * Regression (CT-LARS) solver.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// ctsolvers includes
#include <ctsolvers/linear_model/lars_based/ctlars_solver.hpp>
#include <ctsolvers/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <ctrex_utils/serialization/utils_cereal_eigen.hpp>
#include <ctrex_utils/openmp/utils_openmp.hpp>
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ============================================================================

// Embedded into ctrex::ctsolvers::linear_model::lars_based namespace
namespace ctrex::ctsolvers::linear_model::lars_based {

// ============================================================================

// Use namespace aliases
namespace fpc = ctrex::ctrex_utils::fp_classify;
namespace ct = ctrex::ctrex_utils::types;


// ============================================================================
// Constructors
// ============================================================================

CTLARS_Solver::CTLARS_Solver(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    bool normalize,
    bool intercept,
    bool verbose,
    ScalingMode scaling_mode
    )
    : CTSolver_Base(X, D, y, normalize, intercept, verbose, scaling_mode) {

    // 1. Inherited preprocessing handles X, D, y centering and normalization
    dropped_indices_.clear();
    if (normalize_) { preprocess(); }
    initializeInactives();

    // 2. State Limit (Hastie rule of thumb, as in the ctlars R reference)
    std::size_t p_total = p_original_ + num_dummies_;
    max_actives_ = std::min(p_total - dropped_indices_.size(), effective_n_);
    maxSteps_ = 8 * std::min(max_actives_, effective_n_);

    logInfo(concatMsg(
            solverTypeToString(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_total, " (",
            p_original_, " real + ",
            num_dummies_, " dummies)\n",
            "  Max steps: ", maxSteps_, "\n"
    ));

    // 3. Initialize shared path state variables
    r_ = y_;
    initBetaPathStorage();

    double rss = y_.squaredNorm();  // sum |y|^2 (real)
    RSS_.emplace_back(rss);
    R2_.emplace_back(0.0);
    DoF_.emplace_back(intercept ? 1 : 0);
    dummies_at_step_.reserve(maxSteps_ + 1);
    dummies_at_step_.push_back(0);

    // 4. Initialize CT-LARS specific states
    lambda_.reserve(maxSteps_ + 1);
    correlation_compensation_ =
        Eigen::VectorXcd::Zero(static_cast<Eigen::Index>(p_total));
    initializeCorrelations();
}


CTLARS_Solver::CTLARS_Solver() : CTSolver_Base() {}


// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void CTLARS_Solver::executeStep(std::size_t T_stop, bool early_stop) {
    validateConnected();

    // Set openMP dominance for the entire algorithm
    EigenSingleThreadGuard eigen_single_thread_guard;

    // Main CT-LARS loop with early stopping based on dummy variable count
    while (
        currentStep_ < maxSteps_ && !inactives_.empty() &&
        actives_.size() < effective_n_ &&
        (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)
    ) {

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
        // (R deliberately disabled tie-adds "to avoid ambiguity"; remaining
        // tied candidates persist to the next iteration naturally).
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // Increment step counter and record lambdas
        currentStep_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 2: Active set update (Hermitian Cholesky rank-1)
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
        // STEP 3: Equi-angular computations (phase-aligned)
        // ========================================================
        Eigen::VectorXcd phase_vec = phaseVector();
        Eigen::VectorXcd w_A = equiangularDirection(phase_vec);
        Eigen::VectorXcd u = equiangularVector(w_A);
        auto [gamma, a] = computeStepSize(Cmax, u);

        // ========================================================
        // STEP 4: Updates paths and residuals
        // ========================================================
        updateBetaPath(w_A, gamma);
        recordBetaStep();
        r_ -= gamma * u;

        // ========================================================
        // STEP 5: Update diagnostics
        // ========================================================
        double rss = r_.squaredNorm();
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);
        updateDummyTracking();
        DoF_.push_back(actives_.size() + (intercept_ ? 1 : 0));

        // ========================================================
        // STEP 6: Update inactives and correlations
        // ========================================================
        updateCorrelations(gamma, a);
        updateInactiveSet();
    }
}

// ============================================================================
// Helper Implementations
// ============================================================================

void CTLARS_Solver::updateCorrelations(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXcd>& a
) {
    std::size_t num_inactives = inactives_.size();

    if ((currentStep_ % kahan_refresh_interval_) == 0) {
        #pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            Eigen::Index j = static_cast<Eigen::Index>(inactives_[i]);
            correlations_(j) = getColumn(inactives_[i]).dot(r_);
            correlation_compensation_(j) = Scalar(0.0, 0.0);
        }
    } else {
        #pragma omp parallel for schedule(static)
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


std::vector<int> CTLARS_Solver::updateActiveSet(const std::vector<std::size_t>& new_vars) {
    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // updateR never mutates R_, so only the rank needs restoring on rejection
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


void CTLARS_Solver::updateBetaPath(const Eigen::Ref<const Eigen::VectorXcd>& w_A, double gamma) {
    // Advance the running sparse coefficients in place; the caller records
    // the step snapshot (after any same-step LASSO drops in cycling
    // descendants) via recordBetaStep().
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        runningBetaRef(actives_[k]) += gamma * w_A(static_cast<Eigen::Index>(k));
    }
}


Eigen::VectorXcd CTLARS_Solver::phaseVector() const {
    Eigen::VectorXcd phase_vec(static_cast<Eigen::Index>(actives_.size()));
    for (std::size_t i = 0; i < actives_.size(); ++i) {
        phase_vec(static_cast<Eigen::Index>(i)) = ct::complexSignum(
            correlations_(static_cast<Eigen::Index>(actives_[i])));
    }
    return phase_vec;
}


Eigen::VectorXcd CTLARS_Solver::equiangularDirection(
    const Eigen::Ref<const Eigen::VectorXcd>& phase) {

    std::size_t m = R_.rows();
    if (m == 1) {
        Eigen::VectorXcd GAi_s(1);
        double diag = R_(0, 0).real();
        GAi_s(0) = phase(0) / (diag * diag);
        // s^H G^-1 s = |s|^2 / diag^2 = 1 / diag^2 (unit-modulus phase)
        A_A_ = 1.0 / std::sqrt(std::real(phase(0) * std::conj(GAi_s(0))));
        return A_A_ * GAi_s;
    } else {
        // G^-1 s via R^H (R x) = s (two triangular solves on the unsigned
        // Hermitian Gram factor)
        Eigen::VectorXcd GAi_s = backsolve(R_, backsolveAdjoint(R_, phase));
        // s^H G^-1 s is real for Hermitian G; Re() guards rounding residue
        A_A_ = 1.0 / std::sqrt(std::real(phase.dot(GAi_s)));
        return A_A_ * GAi_s;
    }
}


Eigen::VectorXcd CTLARS_Solver::equiangularVector(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) const {
    Eigen::VectorXcd u = Eigen::VectorXcd::Zero(X_->rows());

    for (std::size_t k = 0; k < static_cast<std::size_t>(actives_.size()); ++k) {
        u += w_A(static_cast<Eigen::Index>(k)) *
             getColumn(actives_[k]);
    }
    return u;
}


std::pair<double, Eigen::VectorXcd> CTLARS_Solver::computeStepSize(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXcd>& u) const
{

    std::size_t num_inactives = inactives_.size();
    Eigen::VectorXcd a(num_inactives);
    double gamma = std::numeric_limits<double>::max();

    #pragma omp parallel
    {
        double local_gamma = std::numeric_limits<double>::max();

        #pragma omp for schedule(static) nowait
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            // a_j = x_j^H u (Eigen dot conjugates the left factor)
            Scalar a_j = getColumn(j).dot(u);
            a(static_cast<Eigen::Index>(i)) = a_j;
            Scalar c_j = correlations_(static_cast<Eigen::Index>(j));

            // Complex equi-correlation quadratic (LARS4DMD Alg. 2, step 2.6;
            // guards from the ctlars R reference)
            const double qa = std::norm(a_j) - A_A_ * A_A_ + eps_;
            const double qb = -2.0 * (std::real(std::conj(a_j) * c_j) -
                                      Cmax * A_A_);
            const double qc = std::norm(c_j) - Cmax * Cmax;
            const double disc = std::max(qb * qb - 4.0 * qa * qc + eps_,
                                         1e-2 * eps_);
            const double sqrt_disc = std::sqrt(disc);

            const double g1 = (-qb + sqrt_disc) / (2.0 * qa);
            const double g2 = (-qb - sqrt_disc) / (2.0 * qa);

            // local gamma update (positive, finite roots only)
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

    if (gamma == std::numeric_limits<double>::max()) {
        // Least-squares projection step. Two distinct events land here
        // (classification per TRexSelector 541bd88):
        if (num_inactives == 0) {
            // Benign: on small designs (p + num_dummies <= n - 1) the T-loop
            // drives the path until every variable is active; Cmax / A_A is
            // then the CORRECT terminal least-squares step, not an anomaly.
            logInfo("Inactive set empty; taking terminal LS step.");
        } else {
            // Genuine degeneracy: candidates existed, but every step-size
            // root was filtered (<= eps or non-finite).
            logWarning(concatMsg("No valid gamma among ", num_inactives,
                                 " inactive candidates; using fallback step."));
        }
        return {Cmax / A_A_, a};
    }

    return {gamma, a};
}


// ============================================================================
// Shared LASSO-style drop machinery
// ============================================================================

double CTLARS_Solver::computeGammaSignChange(
    double gamhat,
    std::vector<bool>& drops,
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) const
{
    // The running sparse coefficients still hold the previous step here —
    // updateBetaPath() has not run yet for this step.
    //
    // Complex modulus-minimum rule: along beta_i + gamma * w_i the modulus
    // attains its minimum at z_i = -Re(conj(w_i) beta_i) / |w_i|^2 (the
    // path's closest approach to zero). For real data this reduces exactly
    // to the reference zero crossing -beta / w.
    const Eigen::Index m = static_cast<Eigen::Index>(actives_.size());
    Eigen::VectorXd z(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        const Scalar beta_i = runningBeta(actives_[static_cast<std::size_t>(i)]);
        const Scalar w_i = w_A(i);
        z(i) = -(std::conj(w_i) * beta_i).real() / std::norm(w_i);
    }

    // Find the smallest positive candidate before the next variable entry
    // (a zero w_i yields a non-finite z_i and is filtered here).
    double zmin = gamhat;
    bool any_crossing = false;
    for (Eigen::Index i = 0; i < m; ++i) {
        if (fpc::isfinite(z(i)) && z(i) > eps_ && z(i) < zmin) {
            zmin = z(i);
            any_crossing = true;
        }
    }

    if (any_crossing) {
        gamhat = zmin;
        for (Eigen::Index i = 0; i < m; ++i) {
            drops[static_cast<std::size_t>(i)] =
                fpc::isfinite(z(i)) && (std::abs(z(i) - zmin) <= eps_);
        }
    }
    return gamhat;
}


void CTLARS_Solver::processLassoDrops(std::vector<bool>& drops) {
    // Track this call's drops for the recovery-step candidate exclusion
    last_dropped_vars_.clear();

    // Process drops in reverse order to maintain index stability
    for (std::size_t i = actives_.size(); i-- > 0;) {
        if (!drops[i]) { continue; }
        std::size_t dropped_var = actives_[i];
        last_dropped_vars_.push_back(dropped_var);

        // Track if dropping a dummy (inverts the updateActiveSet increment)
        if (dropped_var >= dummy_start_idx_ && count_active_dummies_ > 0) {
            count_active_dummies_--;
            logInfo(concatMsg("Dummy variable ", dropped_var,
                              " removed from active set (count: ",
                              count_active_dummies_, ")"));
        }

        // Downdate Cholesky factor and zero the coefficient at this step
        // (the drop happens before the caller's recordBetaStep(), so the
        // recorded snapshot omits the dropped variable). Descendants that
        // maintain state derived from the running coefficients observe the
        // zeroed value first (complex drops zero a nonzero-modulus
        // coefficient — the discontinuity must stay accounted for).
        R_ = downdateR(R_, i, eps_);
        onCoefficientDropped(dropped_var, runningBeta(dropped_var));
        removeRunningBeta(dropped_var);

        // Record negative action (removal) and re-add to inactives_
        // (cycling re-entry). NOTE: deliberately NOT touching any_dropped_ /
        // dropped_indices_ — those carry collinearity-rejection semantics.
        actions_.back().push_back(actionDrop(dropped_var));
        inactives_.push_back(dropped_var);

        // Refresh correlation for potential re-entry
        refreshDroppedCorrelation(dropped_var);

        actives_.erase(actives_.begin() + static_cast<Eigen::Index>(i));
        num_removals_++;
    }
}


double CTLARS_Solver::capGammaByExcluded(
    double gamma, double Cmax,
    const std::vector<std::pair<Scalar, Scalar>>& ac,
    double floor_rel) const {

    const double floor = floor_rel * (Cmax / A_A_);
    for (const auto& [a_v, c_v] : ac) {
        // Complex equi-correlation quadratic (same guards as
        // computeStepSize); keep the smallest root above the relative
        // floor — the gamma ~ 0 root is the excluded variable's own
        // fp-noise crossing at the breakpoint it just left.
        const double qa = std::norm(a_v) - A_A_ * A_A_ + eps_;
        const double qb = -2.0 * (std::real(std::conj(a_v) * c_v) -
                                  Cmax * A_A_);
        const double qc = std::norm(c_v) - Cmax * Cmax;
        const double disc = std::max(qb * qb - 4.0 * qa * qc + eps_,
                                     1e-2 * eps_);
        const double sqrt_disc = std::sqrt(disc);
        const double g1 = (-qb + sqrt_disc) / (2.0 * qa);
        const double g2 = (-qb - sqrt_disc) / (2.0 * qa);

        if (g1 > floor && fpc::isfinite(g1) && g1 < gamma) { gamma = g1; }
        if (g2 > floor && fpc::isfinite(g2) && g2 < gamma) { gamma = g2; }
    }
    return gamma;
}


void CTLARS_Solver::refreshDroppedCorrelation(std::size_t dropped_var) {
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    correlations_(j) = getColumn(dropped_var).dot(r_);
    correlation_compensation_(j) = Scalar(0.0, 0.0);
}


// ============================================================================
// Setter
// ============================================================================

void CTLARS_Solver::setKahanRefreshInterval(std::size_t interval) {
    if (interval < 1) {
        logWarning(concatMsg(
            "Kahan refresh interval must be at least 1; keeping current value (",
            kahan_refresh_interval_, ")."
        ));
        return;
    }

    if (interval > 100) {
        logWarning(concatMsg(
            "Kahan refresh interval (", interval,
            ") is large; numerical drift may accumulate. Recommended range: 10-50."
        ));
    }

    kahan_refresh_interval_ = interval;
}


// ============================================================================
// Serialization Implementation
// ============================================================================

void CTLARS_Solver::save(const std::string& filename) const { saveImpl(*this, filename); }


CTLARS_Solver CTLARS_Solver::load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXcd>& X,
                                  Eigen::Map<Eigen::MatrixXcd>& D) {
    return loadImpl<CTLARS_Solver>(filename, X, D);
}

// ==========================================================================
} /* End of namespace ctrex::ctsolvers::linear_model::lars_based */
