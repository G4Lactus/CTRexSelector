// ============================================================================
// trex.cpp
// ============================================================================
/**
 * @file trex.cpp
 *
 * @brief Implementation (.cpp) file for the Complex T-Rex selector.
 */
// ============================================================================

// std includes
#include <cmath>
#include <random>
#include <stdexcept>

// trex includes
#include <trex_selector_methods/trex_core/trex.hpp>
#include <trex_selector_methods/trex_utils/trex_fdp.hpp>

// ml_methods includes
#include <ml_methods/scaler_methods/complex_scaler.hpp>

// utils includes
#include <utils/logging/logger.hpp>

// ============================================================================

// Embedded into namespace ctrex::trex_selector_methods::trex_core
namespace ctrex::trex_selector_methods::trex_core {

// ============================================================================

// Namespace aliases
namespace tu = ctrex::trex_selector_methods::trex_utils;
namespace fdp = ctrex::trex_selector_methods::trex_utils::fdp;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace dg = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;

// ============================================================================
// Constructor
// ============================================================================

CTRexSelector::CTRexSelector(
    const Eigen::Map<Eigen::MatrixXcd>& X,
    const Eigen::Map<Eigen::VectorXcd>& y,
    double tFDR,
    CTRexControlParameter ctrl,
    long seed,
    bool verbose
    )
    : n_(X.rows()), p_(X.cols()), tFDR_(tFDR), ctrl_(ctrl), verbose_(verbose) {

    if (X.rows() != y.size()) {
        throw std::invalid_argument(
            "CTRexSelector: X rows and y length must match.");
    }
    if (tFDR_ <= 0.0 || tFDR_ > 1.0) {
        throw std::invalid_argument("CTRexSelector: tFDR must be in (0, 1].");
    }
    if (ctrl_.K < 2) {
        throw std::invalid_argument("CTRexSelector: K must be >= 2.");
    }
    if (ctrl_.max_dummy_multiplier < 1) {
        throw std::invalid_argument(
            "CTRexSelector: max_dummy_multiplier must be >= 1.");
    }

    // Standardize a copy of the data (scale_x + centered y, as in ctrex.R)
    X_scaled_ = X;
    scaler::scaleXInPlace(X_scaled_, ctrl_.eps);
    y_centered_ = y;
    scaler::centerYInPlace(y_centered_);

    seed_base_ = (seed < 0)
        ? std::random_device{}()
        : static_cast<unsigned int>(seed);

    runner_ = std::make_unique<tu::ExperimentRunner>(
        ctrl_.K, p_, ctrl_.eps, ctrl_.parallel_rnd_experiments, verbose_);
}


// ============================================================================
// Shared helpers
// ============================================================================

ct::VectorXd CTRexSelector::makeVotingGrid() const {
    // V = seq(0.5, 1 - eps, by = 1 / K)
    std::vector<double> grid;
    const double step = 1.0 / static_cast<double>(ctrl_.K);
    for (double v = 0.5; v <= 1.0 - ctrl_.eps; v += step) {
        grid.push_back(v);
    }
    ct::VectorXd V(static_cast<Eigen::Index>(grid.size()));
    for (std::size_t i = 0; i < grid.size(); ++i) {
        V(static_cast<Eigen::Index>(i)) = grid[i];
    }
    return V;
}


unsigned int CTRexSelector::dummySeed(int lloop_iteration, int experiment) const {
    return dg::mix_seed(
        seed_base_,
        static_cast<std::size_t>(lloop_iteration) *
            static_cast<std::size_t>(ctrl_.K) +
            static_cast<std::size_t>(experiment));
}


// ============================================================================
// Design construction (default: plain CTRex dummies)
// ============================================================================

void CTRexSelector::buildDesign(Eigen::Index num_dummies, int lloop_iteration) {
    std::vector<ct::MatrixXcd> blocks(static_cast<std::size_t>(ctrl_.K));

    if (ctrl_.lloop_strategy == LLoopStrategy::HCONCAT &&
        !retained_dummies_.empty()) {
        // Expand the retained standardized dummy blocks by the new columns
        const Eigen::Index old_cols = retained_dummies_.front().cols();
        const Eigen::Index new_cols = num_dummies - old_cols;
        if (new_cols <= 0) {
            throw std::logic_error(
                "CTRexSelector::buildDesign: HCONCAT requires growing dummies.");
        }
        for (int k = 0; k < ctrl_.K; ++k) {
            ct::MatrixXcd fresh(n_, new_cols);
            dg::generate_dummies(fresh, static_cast<std::size_t>(n_),
                                 static_cast<std::size_t>(new_cols),
                                 dummySeed(lloop_iteration, k),
                                 ctrl_.dummy_distribution);
            scaler::scaleXInPlace(fresh, ctrl_.eps);

            ct::MatrixXcd block(n_, num_dummies);
            block << retained_dummies_[static_cast<std::size_t>(k)], fresh;
            blocks[static_cast<std::size_t>(k)] = std::move(block);
        }
    } else {
        // Fresh standardized dummy blocks (STANDARD / SKIPL / first HCONCAT)
        for (int k = 0; k < ctrl_.K; ++k) {
            ct::MatrixXcd block(n_, num_dummies);
            dg::generate_dummies(block, static_cast<std::size_t>(n_),
                                 static_cast<std::size_t>(num_dummies),
                                 dummySeed(lloop_iteration, k),
                                 ctrl_.dummy_distribution);
            scaler::scaleXInPlace(block, ctrl_.eps);
            blocks[static_cast<std::size_t>(k)] = std::move(block);
        }
    }

    if (ctrl_.lloop_strategy == LLoopStrategy::HCONCAT) {
        retained_dummies_ = blocks;  // keep standardized draws for expansion
    }

    runner_->setDesign(X_scaled_, y_centered_, std::move(blocks));
}


// ============================================================================
// Experiment evaluation (default: plain Phi_prime / FDP_hat, no deflation)
// ============================================================================

StepEvaluation CTRexSelector::evaluateExperiment(
    const tu::ExperimentResults& rand_exp,
    Eigen::Index T_stop,
    Eigen::Index num_dummies,
    const ct::VectorXd& V) {

    StepEvaluation eval;
    eval.Phi = rand_exp.Phi;
    eval.Phi_prime = fdp::phiPrime(p_, T_stop, num_dummies,
                                   rand_exp.phi_T_mat, rand_exp.Phi, ctrl_.eps);
    eval.FDP_hat = fdp::fdpHat(V, rand_exp.Phi, eval.Phi_prime);
    return eval;
}


// ============================================================================
// Main selection algorithm
// ============================================================================

SelectionResult CTRexSelector::select() {
    onSelectBegin();

    // Voting grid and optimization point
    const ct::VectorXd V = makeVotingGrid();
    const Eigen::Index V_len = V.size();

    Eigen::Index opt_point = -1;
    for (Eigen::Index i = 0; i < V_len; ++i) {
        if (std::abs(V(i) - ctrl_.opt_threshold) < ctrl_.eps) { opt_point = i; }
    }
    if (opt_point < 0) {
        // Closest grid point below the optimization threshold (R fallback)
        Eigen::Index below = (V.array() < ctrl_.opt_threshold).count();
        opt_point = std::max<Eigen::Index>(below - 1, 0);
    }

    // ========================================================
    // L-loop: calibrate num_dummies at T_stop = 1
    // ========================================================
    int LL = (ctrl_.lloop_strategy == LLoopStrategy::SKIPL)
        ? ctrl_.max_dummy_multiplier : 1;
    Eigen::Index num_dummies = 0;
    tu::ExperimentResults rand_exp;
    StepEvaluation eval;

    while (true) {
        num_dummies = static_cast<Eigen::Index>(LL) * p_;
        buildDesign(num_dummies, LL);
        rand_exp = runner_->run(/*T_stop=*/1);

        eval = evaluateExperiment(rand_exp, 1, num_dummies, V);

        if (verbose_) {
            CTREX_INFO("[CTRex] L-loop: " << num_dummies << " dummies, FDP_hat(opt) = "
                       << eval.FDP_hat(opt_point));
        }

        ++LL;
        if (ctrl_.lloop_strategy == LLoopStrategy::SKIPL) { break; }
        if (!(LL <= ctrl_.max_dummy_multiplier &&
              eval.FDP_hat(opt_point) > tFDR_)) { break; }
    }
    const int dummy_factor_L = static_cast<int>(num_dummies / p_);

    // ========================================================
    // T-loop: calibrate T_stop with warm-started solvers
    // ========================================================
    ct::MatrixXd FDP_hat_mat(1, V_len);
    FDP_hat_mat.row(0) = eval.FDP_hat.transpose();
    ct::MatrixXd Phi_mat(1, p_);
    Phi_mat.row(0) = eval.Phi.transpose();
    initAccumulators(eval);

    const std::size_t max_T = ctrl_.use_max_T_stop
        ? static_cast<std::size_t>(std::min<Eigen::Index>(
              num_dummies,
              static_cast<Eigen::Index>(std::ceil(
                  static_cast<double>(n_) / 2.0))))
        : static_cast<std::size_t>(num_dummies);

    std::size_t T_stop = 1;
    while (eval.FDP_hat(V_len - 1) <= tFDR_ && T_stop < max_T) {
        ++T_stop;
        rand_exp = runner_->run(T_stop);

        eval = evaluateExperiment(rand_exp, static_cast<Eigen::Index>(T_stop),
                                  num_dummies, V);

        Phi_mat.conservativeResize(Phi_mat.rows() + 1, Eigen::NoChange);
        Phi_mat.row(Phi_mat.rows() - 1) = eval.Phi.transpose();

        FDP_hat_mat.conservativeResize(FDP_hat_mat.rows() + 1, Eigen::NoChange);
        FDP_hat_mat.row(FDP_hat_mat.rows() - 1) = eval.FDP_hat.transpose();

        appendAccumulators(eval);

        if (verbose_) {
            CTREX_INFO("[CTRex] T-loop: T_stop = " << T_stop
                       << ", FDP_hat(max V) = " << eval.FDP_hat(V_len - 1));
        }
    }

    // ========================================================
    // Final FDP-controlled variable selection
    // ========================================================
    const auto sel = fdp::selectVarFun(
        p_, tFDR_, static_cast<Eigen::Index>(T_stop),
        FDP_hat_mat, Phi_mat, V);

    SelectionResult result;
    result.selected_var = sel.selected_var;
    result.v_thresh = sel.v_thresh;
    result.R_mat = sel.R_mat;
    result.T_stop = T_stop;
    result.num_dummies = num_dummies;
    result.dummy_factor_L = dummy_factor_L;
    result.FDP_hat_mat = FDP_hat_mat;
    result.Phi_mat = Phi_mat;
    result.Phi_prime = eval.Phi_prime;
    result.voting_grid = V;

    finalizeSelectionResult(result);

    if (verbose_) {
        CTREX_INFO("[CTRex] selected " << result.selected_var.sum()
                   << " variables (T_stop = " << T_stop
                   << ", num_dummies = " << num_dummies
                   << ", v_thresh = " << result.v_thresh << ")");
    }
    return result;
}

// ============================================================================

} /* End of namespace ctrex::trex_selector_methods::trex_core */
