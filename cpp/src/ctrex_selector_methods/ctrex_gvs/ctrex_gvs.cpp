// ============================================================================
// ctrex_gvs.cpp
// ============================================================================
/**
 * @file ctrex_gvs.cpp
 *
 * @brief Implementation (.cpp) file for the GVS Complex T-Rex selector.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// trex includes
#include <ctrex_selector_methods/ctrex_gvs/ctrex_gvs.hpp>

// ml_methods includes
#include <ctrex_ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ctrex_ml_methods/model_selection/ienet_cv_ccd.hpp>
#include <ctrex_ml_methods/model_selection/ridge_cv.hpp>
#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>

// utils includes
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/logging/logger.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

// ============================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_gvs
namespace ctrex::ctrex_selector_methods::ctrex_gvs {

// ============================================================================

// Namespace aliases
namespace hc = ctrex::ctrex_ml_methods::clustering::hierarchical;
namespace ms = ctrex::ctrex_ml_methods::model_selection;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace stats = ctrex::ctrex_ml_methods::stats;
namespace dn = ctrex::ctrex_selector_methods::ctrex_utils::data_normalizer;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;
namespace fpc = ctrex::ctrex_utils::fp_classify;

namespace {

/** @brief Returns x as text in the classic locale (for error messages). */
std::string numberText(double x) {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << x;
    return text.str();
}

} /* anonymous namespace */

// ============================================================================
// Constructor
// ============================================================================

CTRexGVSSelector::CTRexGVSSelector(
    Eigen::Map<Eigen::MatrixXcd>& X,
    const Eigen::Map<Eigen::VectorXcd>& y,
    double tFDR,
    CTRexGVSControlParameter gvs_ctrl,
    std::int64_t seed,
    bool verbose
    )
    : CTRexSelector(X, y, tFDR, gvs_ctrl.ctrex_ctrl, seed, verbose),
      gvs_ctrl_(gvs_ctrl) {

    // The base has normalized X already; a refusal here gives X back through
    // the base destructor
    validateControl();

    // Resolve the CV fold-permutation seed. Derived through the 32-bit
    // mix_seed from the USER seed while dummy block seeds live in the 64-bit
    // mix_seed64 domain of seed_base_, so the two derivation domains cannot
    // produce equal engine seeds by construction.
    if (gvs_ctrl_.cv_seed >= 0) {
        resolved_cv_seed_ = static_cast<unsigned int>(gvs_ctrl_.cv_seed);
    } else if (user_seed_ >= 0) {
        resolved_cv_seed_ =
            dg::mix_seed(static_cast<std::uint32_t>(user_seed_), 1u);
    } else {
        resolved_cv_seed_ = std::random_device{}();
    }
}


// ============================================================================
// Control checks
// ============================================================================

void CTRexGVSSelector::validateControl() const {
    const std::string who = "CTRexGVSSelector: ";

    if (fpc::isnan(gvs_ctrl_.corr_max) || gvs_ctrl_.corr_max <= 0.0 ||
        gvs_ctrl_.corr_max >= 1.0) {
        throw std::invalid_argument(who + "corr_max must be in (0, 1). Got: " +
                                    numberText(gvs_ctrl_.corr_max));
    }

    // NaN and infinity are neither a value (>= 0) nor the sentinel (< 0)
    if (!fpc::isfinite(gvs_ctrl_.lambda_2)) {
        throw std::invalid_argument(
            who + "lambda_2 must be finite. A value >= 0 is used as it is, a "
            "negative value lets lambda_method choose it. Got: " +
            numberText(gvs_ctrl_.lambda_2));
    }

    // The sizes of the cross-validation that will choose lambda_2, so that
    // the refusal does not come from a tuner in the middle of select()
    if (gvs_ctrl_.lambda_2 < 0.0) {
        if (gvs_ctrl_.cv_nfolds < 2 ||
            static_cast<Eigen::Index>(gvs_ctrl_.cv_nfolds) > n_) {
            throw std::invalid_argument(
                who + "cv_nfolds must be in [2, n]. Got: cv_nfolds = " +
                std::to_string(gvs_ctrl_.cv_nfolds) + ", n = " +
                std::to_string(n_));
        }
        const LambdaSelectionMethod method = resolvedLambdaMethod();
        if (method == LambdaSelectionMethod::IenetCCD_1SE ||
            method == LambdaSelectionMethod::IenetCCD_min) {
            if (gvs_ctrl_.cv_n_lambda2 < 1 || gvs_ctrl_.cv_n_lambda1 < 1) {
                throw std::invalid_argument(
                    who + "cv_n_lambda2 and cv_n_lambda1 must be >= 1 for the "
                    "rules IenetCCD_1SE and IenetCCD_min. Got: cv_n_lambda2 = " +
                    std::to_string(gvs_ctrl_.cv_n_lambda2) +
                    ", cv_n_lambda1 = " +
                    std::to_string(gvs_ctrl_.cv_n_lambda1));
            }
        } else if (gvs_ctrl_.cv_L < 1) {
            throw std::invalid_argument(
                who + "cv_L must be >= 1 for the rules RidgeCV_1SE, "
                "EnetCCD_1SE and EnetCCD_min. Got: cv_L = " +
                std::to_string(gvs_ctrl_.cv_L));
        }
    }

    // Without prior_groups the selector clusters the columns
    if (gvs_ctrl_.prior_groups.empty()) {
        if (p_ < 2) {
            throw std::invalid_argument(
                who + "without prior_groups the selector clusters the "
                "columns, which needs at least 2 of them. Got: p = " +
                std::to_string(p_));
        }
        return;
    }

    // prior_groups: one id per column. p ids fill at most the ids 0 to
    // p - 1, so every id is bounded by p before the ids are counted.
    const auto num_ids = static_cast<Eigen::Index>(gvs_ctrl_.prior_groups.size());
    if (num_ids != p_) {
        throw std::invalid_argument(
            who + "prior_groups must have one id per column of X. Got: " +
            std::to_string(num_ids) + " ids and p = " + std::to_string(p_));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < num_ids; ++j) {
        const Eigen::Index id = gvs_ctrl_.prior_groups[static_cast<std::size_t>(j)];
        if (id < 0 || id >= p_) {
            throw std::invalid_argument(
                who + "the ids of prior_groups must lie in [0, p - 1] and "
                "run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(id) + " at column " + std::to_string(j) +
                ", p = " + std::to_string(p_));
        }
        max_id = std::max(max_id, id);
    }
    std::vector<bool> seen(static_cast<std::size_t>(max_id + 1), false);
    for (const Eigen::Index id : gvs_ctrl_.prior_groups) {
        seen[static_cast<std::size_t>(id)] = true;
    }
    for (std::size_t m = 0; m < seen.size(); ++m) {
        if (!seen[m]) {
            throw std::invalid_argument(
                who + "the ids of prior_groups must run from 0 to M - 1 "
                "without gaps. The id " + std::to_string(m) +
                " is missing (largest id " + std::to_string(max_id) + ").");
        }
    }
}


LambdaSelectionMethod CTRexGVSSelector::resolvedLambdaMethod() const {
    if (gvs_ctrl_.lambda_method != LambdaSelectionMethod::AUTO) {
        return gvs_ctrl_.lambda_method;
    }
    return (gvs_ctrl_.gvs_type == GVSType::cIEN)
        ? LambdaSelectionMethod::IenetCCD_1SE
        : LambdaSelectionMethod::EnetCCD_1SE;
}


// ============================================================================
// onSelectBegin: clustering, Cholesky factors, lambda_2
// ============================================================================

void CTRexGVSSelector::onSelectBegin() {
    // 1. Grouping. Route 1 (prior_groups non-empty, checked at
    //    construction): the user labels are hard oracle groups — the
    //    clustering is skipped entirely. Route 2 (default): hierarchical
    //    clustering on the coherence distance of the raw column directions,
    //    fixed cut at height 1 - corr_max.
    if (!gvs_ctrl_.prior_groups.empty()) {
        // Public label convention is 1-based (HAC cutree parity)
        gvs_info_.cluster_labels.assign(static_cast<std::size_t>(p_), 0);
        for (Eigen::Index j = 0; j < p_; ++j) {
            gvs_info_.cluster_labels[static_cast<std::size_t>(j)] =
                static_cast<int>(
                    gvs_ctrl_.prior_groups[static_cast<std::size_t>(j)]) + 1;
        }
    } else {
        // Cluster on the coherence of the RAW column directions: correlation
        // is invariant to the column scaling but NOT to centering, and a
        // centered constant atom (e.g. the broadside steering vector)
        // degenerates to a zero column with 0/0 coherence. Computed via the
        // rank-2 Gram correction — no raw-matrix copy; the working matrix
        // *X_ stays untouched and the solvers see the preprocessed design.
        const ct::MatrixXd dist = rawCoherenceDistanceMatrix();
        const auto merges = hc::hclust(dist, gvs_ctrl_.hc_linkage);
        gvs_info_.cluster_labels =
            hc::cutreeByHeight(merges, p_, 1.0 - gvs_ctrl_.corr_max);
    }
    clusters_ = hc::clustersFromLabels(gvs_info_.cluster_labels);

    gvs_info_.max_clusters = static_cast<int>(clusters_.size());
    gvs_info_.cluster_sizes.clear();
    for (const auto& cluster : clusters_) {
        gvs_info_.cluster_sizes.push_back(
            static_cast<Eigen::Index>(cluster.size()));
    }

    // 2. Per-cluster complex Cholesky factors of the (uncentered) Hermitian
    //    within-cluster moment matrices (R complex_cov semantics)
    cluster_chol_.clear();
    for (const auto& cluster : clusters_) {
        const auto size = static_cast<Eigen::Index>(cluster.size());
        ct::MatrixXcd X_sub(n_, size);
        for (Eigen::Index c = 0; c < size; ++c) {
            X_sub.col(c) = X_->col(cluster[static_cast<std::size_t>(c)]);
        }
        ct::MatrixXcd sigma = stats::hermitianSecondMoment(X_sub);

        // Robust complex Cholesky (ridge the diagonal on failure). The ridge
        // needs a positive floor: a cluster of all-zero columns (e.g. a
        // constant atom killed by opt-in centering) has an all-zero sigma,
        // and a purely relative ridge would start at exactly 0 and never
        // grow — an infinite retry loop. The floor also keeps the loop a
        // terminating geometric escalation when maxCoeff is subnormal.
        Eigen::LLT<ct::MatrixXcd> llt(sigma);
        const double max_diag = sigma.diagonal().real().maxCoeff();
        double ridge = 1e-12 * std::max(max_diag, 1.0);
        while (llt.info() != Eigen::Success) {
            sigma.diagonal().array() += ct::Scalar(ridge, 0.0);
            llt.compute(sigma);
            ridge *= 10.0;
            if (ridge > 1.0) {
                throw std::runtime_error(
                    "CTRexGVSSelector: cluster covariance not factorizable.");
            }
        }
        cluster_chol_.push_back(llt.matrixL());
    }

    // 3. lambda_2: given (working-scale units, see the control parameter
    //    doc), or auto via the configured oracle with seed-deterministic
    //    folds. Auto-computed lambdas are calibrated on a FIXED column scale
    //    and then converted to the working scale: the ridge penalty balances
    //    against ||x_j||^2, which is 1 under L2 and (n - 1) under ZSCORE, so
    //    lambda transfers between the scales by the factor (n - 1). With
    //    that conversion the augmented system [c X; sqrt(lambda_2) I] is a
    //    global scalar multiple across scaling modes, LARS paths are
    //    invariant under global column scaling, and the GVS selection is
    //    scaling-mode invariant (pinned by the ScalingModeParity test).
    //    Three working-scale cases (ctrl.scaling_mode): L2 columns have
    //    squared norm 1, ZSCORE columns (n - 1); NONE is user-managed under
    //    the documented unit-L2-commensurate contract and is deliberately
    //    treated as the L2 standard — NOT lumped with ZSCORE (Fabian,
    //    2026-08-17).
    const double sd2 = (n_ > 1) ? static_cast<double>(n_ - 1) : 1.0;
    bool working_unit_l2 = false;
    switch (ctrl_.scaling_mode) {
        case dn::ScalingMode::L2:
        case dn::ScalingMode::NONE:   working_unit_l2 = true;  break;
        case dn::ScalingMode::ZSCORE: working_unit_l2 = false; break;
    }

    // Resolve the AUTO track default (cEN -> EnetCCD_1SE, the EN-geometry
    // glmnet oracle; cIEN -> IenetCCD_1SE, the IEN-geometry tuner) and gate
    // the IEN-geometry oracles: with EN-shaped calibration better groups
    // make IEN worse (reference demo-08 finding), and conversely the
    // IenetCCD_* oracles consume the group structure, which the cEN track
    // does not have in its penalty.
    const LambdaSelectionMethod method = resolvedLambdaMethod();
    const bool ien_method = (method == LambdaSelectionMethod::IenetCCD_1SE ||
                             method == LambdaSelectionMethod::IenetCCD_min);
    if (ien_method && gvs_ctrl_.gvs_type != GVSType::cIEN) {
        throw std::invalid_argument(
            "CTRexGVSSelector: the IEN-geometry lambda_2 oracles "
            "(IenetCCD_*) require gvs_type = cIEN (they consume the group "
            "structure).");
    }

    lambda2_cv_diag_ = ms::Lambda2CVDiagnostics{};
    const auto tuner_t0 = std::chrono::steady_clock::now();
    if (gvs_ctrl_.lambda_2 >= 0.0) {
        gvs_info_.lambda2_used = gvs_ctrl_.lambda_2;
    } else if (ien_method) {
        // IEN-geometry 2D (lambda_2 x lambda_1) CV with lambda_1 profiled
        // out; well-posed in any p/n regime. The tuner standardizes
        // internally to the solver scale (centered, unit-L2 columns), so its
        // pick is on the solver scale directly — NO p/2 conversion, only the
        // ZSCORE working-scale factor. The lambda_2 grid size is
        // cv_n_lambda2 (NOT cv_L — the scan is a 2D surface); the nuisance
        // lambda_1 path length is cv_n_lambda1. Warm-started across
        // lambda_2 with the glmnet fdev/devmax/dfmax truncation of a
        // full-data reference scan (cv.glmnet grid-once semantics).
        Eigen::VectorXi groups0(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            groups0(j) =
                gvs_info_.cluster_labels[static_cast<std::size_t>(j)] - 1;
        }
        ms::ComplexIenetCV cv;
        cv.fit(*X_, y_centered_, groups0, gvs_ctrl_.cv_nfolds,
               gvs_ctrl_.cv_n_lambda2, /*lambda2_ratio=*/1e4,
               gvs_ctrl_.cv_n_lambda1, /*lambda1_min_ratio=*/-1.0,
               resolved_cv_seed_);
        lambda2_cv_diag_ = cv.diagnostics();
        const double l2 = (method == LambdaSelectionMethod::IenetCCD_min)
            ? cv.cv_min()
            : cv.cv_1se();
        gvs_info_.lambda2_used = working_unit_l2 ? l2 : l2 * sd2;
    } else if (method == LambdaSelectionMethod::RidgeCV_1SE) {
        // lambdaCV has no internal standardization, so calibrate it on the R
        // reference scale (ZSCORE columns, squared norm n - 1) regardless of
        // the working mode: under ZSCORE feed X_ as is (bit-identical to R);
        // under L2 (and NONE via the unit-L2 contract) the columns differ
        // only by the uniform factor sqrt(n - 1), and the resulting lambda
        // converts back by 1/(n - 1).
        const auto folds = ms::makeFoldAssignment(
            n_, gvs_ctrl_.cv_nfolds, resolved_cv_seed_);
        double lambda_zscore = 0.0;
        if (working_unit_l2) {
            const ct::MatrixXcd X_zscore = (*X_) * std::sqrt(sd2);
            lambda_zscore = ms::lambdaCV(X_zscore, y_centered_, folds,
                                         gvs_ctrl_.cv_epsilon,
                                         gvs_ctrl_.cv_L).lambda_1se;
        } else {
            lambda_zscore = ms::lambdaCV(*X_, y_centered_, folds,
                                         gvs_ctrl_.cv_epsilon,
                                         gvs_ctrl_.cv_L).lambda_1se;
        }
        gvs_info_.lambda2_used =
            working_unit_l2 ? lambda_zscore / sd2 : lambda_zscore;
    } else {
        // Complex glmnet-style CCD ridge CV. ComplexEnetCV standardizes
        // internally, so its lambda is invariant to the working column scale;
        // lambda * p / 2 converts to LARS units on the UNIT-L2 scale (R
        // lm_dummy convention), and the (n - 1) factor converts to the
        // working scale under ZSCORE (TRexSelector scale_adjust).
        ms::ComplexEnetCV cv;
        cv.fit(*X_, y_centered_, /*alpha=*/0.0, gvs_ctrl_.cv_nfolds,
               /*n_lambda=*/gvs_ctrl_.cv_L,
               /*lambda_min_ratio=*/gvs_ctrl_.cv_epsilon,
               /*seed=*/resolved_cv_seed_);
        const double lam = (method == LambdaSelectionMethod::EnetCCD_1SE)
            ? cv.cv_1se()
            : cv.cv_min();
        const double scale_adjust = working_unit_l2 ? 1.0 : sd2;
        gvs_info_.lambda2_used =
            lam * static_cast<double>(p_) / 2.0 * scale_adjust;
    }

    // Tuner health record: ran + wall-clock for every auto oracle (the
    // IenetCCD_* branch already filled the structural fields).
    if (gvs_ctrl_.lambda_2 < 0.0) {
        lambda2_cv_diag_.ran = true;
        lambda2_cv_diag_.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tuner_t0).count();
    }

    if (verbose_) {
        CTREX_INFO("[CTRexGVS] " << gvs_info_.max_clusters
                   << " clusters, lambda_2 = " << gvs_info_.lambda2_used);
    }
}


// ============================================================================
// Cluster-MVN dummy replicate block
// ============================================================================

ct::MatrixXcd CTRexGVSSelector::drawClusterDummyBlock(std::mt19937& rng) const {
    ct::MatrixXcd block(n_, p_);
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);

    // Draw order: clusters ascending, W column by column. Column c of the
    // colored draw of a cluster goes to the position of its c-th member, so
    // dummy column j of the block belongs to the cluster of variable j: the
    // group the IEN solvers assign to dummy column j of every layer.
    for (std::size_t z = 0; z < clusters_.size(); ++z) {
        const auto& members = clusters_[z];
        const auto size = static_cast<Eigen::Index>(members.size());

        // W: n x size iid CN(0, 1) — one portable normal pair per entry
        ct::MatrixXcd W(n_, size);
        for (Eigen::Index j = 0; j < size; ++j) {
            for (Eigen::Index i = 0; i < n_; ++i) {
                const auto [re, im] =
                    ctrex::ctrex_utils::random::normalPair(rng);
                W(i, j) = ct::Scalar(re * inv_sqrt2, im * inv_sqrt2);
            }
        }

        // Rows x^T = w^T L^T so that cov(x) = L L^H = sigma
        const ct::MatrixXcd colored = W * cluster_chol_[z].transpose();
        for (Eigen::Index c = 0; c < size; ++c) {
            block.col(members[static_cast<std::size_t>(c)]) = colored.col(c);
        }
    }
    return block;
}


// ============================================================================
// buildDesign: MVN dummies (center-only) + per-L-iteration solver spec
// ============================================================================

void CTRexGVSSelector::buildDesign(Eigen::Index num_dummies,
                                   int lloop_iteration) {
    if (num_dummies % p_ != 0) {
        throw std::logic_error(
            "CTRexGVSSelector: num_dummies must be a multiple of p.");
    }
    const Eigen::Index w_max = num_dummies / p_;

    // 1. Raw n-row dummy draws per experiment (HCONCAT retains earlier blocks)
    std::vector<ct::MatrixXcd> raw(static_cast<std::size_t>(ctrl_.K));
    const bool hconcat = (ctrl_.lloop_strategy ==
                          ctrex_core::LLoopStrategy::HCONCAT) &&
                         !retained_raw_dummies_.empty();
    for (int k = 0; k < ctrl_.K; ++k) {
        const Eigen::Index old_cols = hconcat
            ? retained_raw_dummies_[static_cast<std::size_t>(k)].cols()
            : 0;
        ct::MatrixXcd D_raw(n_, num_dummies);
        if (old_cols > 0) {
            D_raw.leftCols(old_cols) =
                retained_raw_dummies_[static_cast<std::size_t>(k)];
        }

        // Seed the FULL mt19937 state via std::seed_seq. Seeding mt19937
        // from a single 32-bit value leaves nearby seeds able to emit
        // correlated initial output — fatal for T-Rex, whose FDR calibration
        // assumes the K dummy realisations are mutually independent and
        // independent of X. seed_seq scrambles the supplied entropy words
        // across the entire 624-word generator state, so every (experiment
        // k, L-iteration) draws a decorrelated stream; the replicate blocks
        // of one experiment are consecutive draws from that one stream.
        std::seed_seq seq{
            static_cast<std::uint32_t>(seed_base_ & 0xFFFFFFFFu),
            static_cast<std::uint32_t>(seed_base_ >> 32),
            static_cast<std::uint32_t>(k),
            static_cast<std::uint32_t>(lloop_iteration),
            0x9E3779B9u  // golden-ratio constant for extra avalanche mixing
        };
        std::mt19937 rng(seq);

        for (Eigen::Index w = old_cols / p_; w < w_max; ++w) {
            D_raw.middleCols(w * p_, p_) = drawClusterDummyBlock(rng);
        }
        raw[static_cast<std::size_t>(k)] = std::move(D_raw);
    }
    if (ctrl_.lloop_strategy == ctrex_core::LLoopStrategy::HCONCAT) {
        retained_raw_dummies_ = raw;
    }

    // 2. Center-only dummy blocks: subtract the complex column means and
    //    KEEP the realized column norms — the chi fluctuation of a dummy
    //    draw is part of the dummy null (reference convention; the old
    //    R-style re-normalization is gone with the row augmentation).
    std::vector<ct::MatrixXcd> blocks(static_cast<std::size_t>(ctrl_.K));
    for (int k = 0; k < ctrl_.K; ++k) {
        ct::MatrixXcd block = std::move(raw[static_cast<std::size_t>(k)]);
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block.col(j).array() -= block.col(j).mean();
        }
        blocks[static_cast<std::size_t>(k)] = std::move(block);
    }

    // 3. Per-L-iteration solver spec: the penalty lives in the solver now.
    //    cEN: en_solver knob (native CTENET or the row-augmented wrapper);
    //    cIEN: ien_solver knob with the 0-based group labels. Spec BEFORE
    //    setDesign (which clears the warm-started solvers).
    namespace sdisp = ctrex_core::sd;
    sdisp::SolverHyperparameters hp;
    hp.lambda2 = gvs_info_.lambda2_used;
    hp.use_lars_inner = gvs_ctrl_.aug_use_lars_inner;

    sdisp::SolverTypeForCTRex type;
    if (gvs_ctrl_.gvs_type == GVSType::cEN) {
        type = (gvs_ctrl_.en_solver == ENSolverType::CTENET)
            ? sdisp::SolverTypeForCTRex::CTENET
            : sdisp::SolverTypeForCTRex::CTENET_AUG;
    } else {
        type = (gvs_ctrl_.ien_solver == IENSolverType::CTIENET)
            ? sdisp::SolverTypeForCTRex::CTIENET
            : sdisp::SolverTypeForCTRex::CTIENET_AUG;
        // 0-based contiguous group labels (public convention is 1-based)
        hp.groups.resize(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            hp.groups(j) =
                gvs_info_.cluster_labels[static_cast<std::size_t>(j)] - 1;
        }
    }
    runner_->setSolverSpec(type, std::move(hp));

    // 4. Shared design: the PLAIN working X and the working response
    //    (centered only under ctrl.center).
    runner_->setDesign(
        Eigen::Map<const Eigen::MatrixXcd>(X_->data(), X_->rows(),
                                           X_->cols()),
        Eigen::Map<const Eigen::VectorXcd>(y_centered_.data(),
                                           y_centered_.size()),
        std::move(blocks));
}

// ============================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_gvs */
