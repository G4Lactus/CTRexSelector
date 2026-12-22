// ============================================================================
// ctienet_solver.cpp
// ============================================================================
/**
 * @file ctienet_solver.cpp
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
#include <ctsolvers/linear_model/lars_based/ctienet_solver.hpp>

// utils includes
#include <ctrex_utils/openmp/utils_openmp.hpp>
#include <ctrex_utils/fp_classify/fp_classify.hpp>

// ============================================================================

namespace ctrex::ctsolvers::linear_model::lars_based {

namespace fpc = ctrex::ctrex_utils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

CTIENET_Solver::CTIENET_Solver(
    Eigen::Map<Eigen::MatrixXcd>& X,
    Eigen::Map<Eigen::MatrixXcd>& D,
    Eigen::Map<Eigen::VectorXcd>& y,
    double lambda2,
    const Eigen::VectorXi& groups,
    bool normalize,
    bool intercept,
    bool verbose,
    ScalingMode scaling_mode
)
    : CTLARS_Solver(checkedDesign(X, D, lambda2, groups), D, y, normalize, intercept, verbose, scaling_mode),
      lambda2_(lambda2),
      groups_(groups) {

    // The arguments were checked by checkedDesign() before the base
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
    maxSteps_ = 8 * max_actives_;

    // The CTLARS base constructor already computed correlations_ = X^H y
    // over all inactive columns; at initialization sigma = 0, so the
    // modified correlations coincide with the plain ones.
}


Eigen::Map<Eigen::MatrixXcd>& CTIENET_Solver::checkedDesign(Eigen::Map<Eigen::MatrixXcd>& X,
                                                            const Eigen::Map<Eigen::MatrixXcd>& D,
                                                            double lambda2,
                                                            const Eigen::VectorXi& groups) {
    if (fpc::isnan(lambda2) || lambda2 < 0.0) {
        std::ostringstream msg;
        msg << "CTIENET_Solver: group-ridge penalty lambda2 must be non-negative. Got: " << lambda2;
        throw std::invalid_argument(msg.str());
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure (mirrors CTIENETAug_Solver) ---------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "CTIENET_Solver: groups length must equal the number of "
            "predictors p.");
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "CTIENET_Solver: groups must be 0-based non-negative ids.");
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
                "CTIENET_Solver: group ids are non-contiguous (id " +
                std::to_string(m) + " is missing).");
        }
    }

    // An empty X (p = 0) is refused by the base constructor right after.
    if (lambda2 > 0.0 && L > 0 && p > 0 && L % p != 0) {
        throw std::invalid_argument(
            "CTIENET_Solver: D.cols() must be a multiple of X.cols() "
            "(one group-aligned dummy layer per p columns).");
    }
    return X;
}


// ============================================================================
// Core executeStep()
// ============================================================================

void CTIENET_Solver::executeStep(std::size_t T_stop, bool early_stop) {
    validateConnected();

    // Set openMP dominance for the entire algorithm
    EigenSingleThreadGuard eigen_single_thread_guard;

    while (currentStep_ < maxSteps_ &&
           !inactives_.empty() &&
           actives_.size() < max_actives_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics, adopted 2026-08-15 with the reference fix; see
        // CTLASSO_Solver::executeStep). No variable joins: the path
        // moves along the REDUCED active set with the IEN-modified
        // correlation level until an inactive genuinely catches up.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // IEN-modified correlation level of the reduced active set
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                const int g_a = group_of_unified_[a_idx];
                const Scalar c_a = getColumn(a_idx).dot(r_) -
                                   l2_over_pm_(g_a) * group_sums_(g_a);
                Cmax_active = std::max(Cmax_active, std::abs(c_a));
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
            computeGroupDirSums(w_A);

            auto [gamma_entry, a] = computeStepSizeIEN(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<Scalar, Scalar>> excluded_ac;
            for (std::size_t v : excluded) {
                const int g_v = group_of_unified_[v];
                excluded_ac.emplace_back(
                    getColumn(v).dot(u) +
                        l2_over_pm_(g_v) * group_dir_sums_(g_v),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = capGammaByExcluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = computeGammaSignChange(gamma_entry, drops, w_A);

            updateBetaPath(w_A, gamma);
            r_ -= gamma * u;
            group_sums_ += gamma * group_dir_sums_;

            updateCorrelationsIEN(gamma, a);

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
        // STEP 1: Max modified-correlation modulus among inactives
        // ========================================================
        auto [Cmax, new_vars] = findTiedMaxCorrelations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            logInfo("Max |corr| approx. 0 or no variables to add; terminating.");
            break;
        }
        pruneTiedDummies(new_vars, T_stop, early_stop);

        // Match the ctlars R reference: exactly ONE variable joins per step
        // (deliberate deviation from the real-valued TIENET tie-add).
        if (new_vars.size() > 1) { new_vars.resize(1); }

        // ========================================================
        // STEP 2: Increment step counter and record lambda
        // ========================================================
        currentStep_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 3: Active set update (IEN Cholesky with group coupling)
        // ========================================================
        actions_.emplace_back(updateActiveSetIEN(new_vars));

        if (actives_.empty() || R_.size() == 0) {
            logWarning("Active set or Cholesky is empty; aborting.");
            // Roll back the aborted step so actions_/lambda_ stay aligned
            // with the diagnostics arrays and rebuild inactives_.
            actions_.pop_back();
            lambda_.pop_back();
            currentStep_--;
            updateInactiveSet();
            break;
        }

        // ========================================================
        // STEP 4: Equi-angular computation (phase-aligned) and the
        //         complex group direction sums tau
        // ========================================================
        Eigen::VectorXcd phase_vec = phaseVector();
        Eigen::VectorXcd w_A = equiangularDirection(phase_vec);
        Eigen::VectorXcd u = equiangularVector(w_A);
        computeGroupDirSums(w_A);

        // ========================================================
        // STEP 5: Compute IEN step size and projection
        // ========================================================
        auto [gamma_entry, a] = computeStepSizeIEN(Cmax, u);

        // ========================================================
        // STEP 6: CT-LASSO modification - modulus-minimum drop check
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = computeGammaSignChange(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients, residuals, group sums
        // ========================================================
        updateBetaPath(w_A, gamma);
        r_ -= gamma * u;
        group_sums_ += gamma * group_dir_sums_;  // sigma_m drift along step

        // ========================================================
        // STEP 8: Update modified correlations
        // ========================================================
        updateCorrelationsIEN(gamma, a);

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
// IEN-specific path machinery
// ============================================================================

std::vector<int> CTIENET_Solver::updateActiveSetIEN(
    const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // updateRIEN never mutates R_, so only the rank needs restoring on
        // rejection (mirror of CTLARS_Solver::updateActiveSet).
        int rankR_backup = last_updateR_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXcd newR = updateRIEN(j_new, eps_);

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


Eigen::MatrixXcd CTIENET_Solver::updateRIEN(std::size_t j_new, double eps) {
    std::size_t m = actives_.size();
    const int g_new = group_of_unified_[j_new];
    const double coupling = l2_over_pm_(g_new);

    Eigen::Ref<const Eigen::VectorXcd> xnew = getColumn(j_new);
    // IEN diagonal entry: |x_j|^2 + lambda2 / p_m (real).
    double xtx = xnew.squaredNorm() + coupling;

    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXcd newR(1, 1);
        newR(0, 0) = Scalar(std::sqrt(xtx), 0.0);
        last_updateR_rank_ = 1;
        return newR;
    }

    // Hermitian cross products g_k = x_k^H x_new with the REAL within-group
    // coupling added for same-group actives.
    Eigen::VectorXcd cross_prod(static_cast<Eigen::Index>(m));
    for (std::size_t k = 0; k < m; ++k) {
        Scalar v = getColumn(actives_[k]).dot(xnew);
        if (group_of_unified_[actives_[k]] == g_new) { v += coupling; }
        cross_prod(static_cast<Eigen::Index>(k)) = v;
    }

    Eigen::VectorXcd r = backsolveAdjoint(R_, cross_prod);
    double rpp_sq = xtx - r.squaredNorm();
    double rpp{};
    int new_rank = static_cast<int>(R_.rows());

    if (rpp_sq < eps * xtx) {
        rpp = eps;
    } else {
        rpp = std::sqrt(rpp_sq);
        ++new_rank;
    }

    Eigen::MatrixXcd newR = Eigen::MatrixXcd::Zero(R_.rows() + 1, R_.cols() + 1);
    if (R_.rows() > 0 && R_.cols() > 0) {
        newR.topLeftCorner(R_.rows(), R_.cols()) = R_;
    }
    if (r.size() > 0) {
        newR.block(0, R_.cols(), R_.rows(), 1) = r;
    }
    newR(R_.rows(), R_.cols()) = Scalar(rpp, 0.0);

    last_updateR_rank_ = new_rank;
    return newR;
}


void CTIENET_Solver::computeGroupDirSums(
    const Eigen::Ref<const Eigen::VectorXcd>& w_A) {

    group_dir_sums_.setZero();
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        group_dir_sums_(group_of_unified_[actives_[k]]) +=
            w_A(static_cast<Eigen::Index>(k));
    }
}


std::pair<double, Eigen::VectorXcd> CTIENET_Solver::computeStepSizeIEN(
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

    #pragma omp parallel
    {
        double local_gamma = std::numeric_limits<double>::max();

        #pragma omp for schedule(static) nowait
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];

            // IEN joining rate: a_j = x_j^H u + (lambda2/p_m) tau_m
            // (the group-coupling term is the drift of sigma_m along the
            // step — the penalty-row component of the augmented-system
            // inner product; it vanishes when G_m has no active members).
            Scalar a_j = getColumn(j).dot(u) +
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
        logInfo("Active set at rank bound; joining disabled, "
                "terminal LS step.");
        return {Cmax / A_A_, a};
    }

    if (gamma == std::numeric_limits<double>::max()) {
        if (num_inactives == 0) {
            logInfo("Inactive set empty; taking terminal LS step.");
        } else {
            logWarning(concatMsg("No valid gamma among ", num_inactives,
                                 " inactive candidates; using fallback step."));
        }
        return {Cmax / A_A_, a};
    }

    return {gamma, a};
}


void CTIENET_Solver::updateCorrelationsIEN(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXcd>& a) {

    std::size_t num_inactives = inactives_.size();

    if ((currentStep_ % kahan_refresh_interval_) == 0) {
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

        #pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];
            Eigen::Index ji = static_cast<Eigen::Index>(j);
            correlations_(ji) = getColumn(j).dot(r_) -
                                l2_over_pm_(g_j) * group_sums_(g_j);
            correlation_compensation_(ji) = Scalar(0.0, 0.0);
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


void CTIENET_Solver::refreshDroppedCorrelation(std::size_t dropped_var) {
    const int g_j = group_of_unified_[dropped_var];
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    correlations_(j) = getColumn(dropped_var).dot(r_) -
                       l2_over_pm_(g_j) * group_sums_(g_j);
    correlation_compensation_(j) = Scalar(0.0, 0.0);
}


void CTIENET_Solver::onCoefficientDropped(std::size_t dropped_var,
                                          const Scalar& value) {
    sigma_drop_offset_(group_of_unified_[dropped_var]) += value;
}


// ============================================================================
// Serialization
// ============================================================================

void CTIENET_Solver::save(const std::string& filename) const { saveImpl(*this, filename); }


CTIENET_Solver CTIENET_Solver::load(const std::string& filename,
                                    Eigen::Map<Eigen::MatrixXcd>& X,
                                    Eigen::Map<Eigen::MatrixXcd>& D) {
    return loadImpl<CTIENET_Solver>(filename, X, D);
}

// ============================================================================
} /* End of namespace ctrex::ctsolvers::linear_model::lars_based */
