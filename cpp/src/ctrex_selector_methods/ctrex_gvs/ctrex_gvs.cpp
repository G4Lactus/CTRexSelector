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
#include <cmath>
#include <random>
#include <stdexcept>

// trex includes
#include <ctrex_selector_methods/ctrex_gvs/ctrex_gvs.hpp>

// ml_methods includes
#include <ctrex_ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ctrex_ml_methods/model_selection/ridge_cv.hpp>
#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>

// utils includes
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/logging/logger.hpp>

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

// ============================================================================
// Constructor
// ============================================================================

CTRexGVSSelector::CTRexGVSSelector(
    Eigen::Map<Eigen::MatrixXcd>& X,
    const Eigen::Map<Eigen::VectorXcd>& y,
    double tFDR,
    CTRexGVSControlParameter gvs_ctrl,
    long seed,
    bool verbose
    )
    : CTRexSelector(X, y, tFDR, gvs_ctrl.ctrex_ctrl, seed, verbose),
      gvs_ctrl_(gvs_ctrl) {

    if (gvs_ctrl_.corr_max <= 0.0 || gvs_ctrl_.corr_max >= 1.0) {
        throw std::invalid_argument(
            "CTRexGVSSelector: corr_max must be in (0, 1).");
    }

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
// onSelectBegin: clustering, Cholesky factors, lambda_2
// ============================================================================

void CTRexGVSSelector::onSelectBegin() {
    // 1. Hierarchical clustering on the coherence distance of the
    //    standardized predictors, fixed cut at height 1 - corr_max
    const ct::MatrixXd dist = stats::correlationDistanceMatrix(*X_);
    const auto merges = hc::hclust(dist, gvs_ctrl_.hc_linkage);
    gvs_info_.cluster_labels =
        hc::cutreeByHeight(merges, p_, 1.0 - gvs_ctrl_.corr_max);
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

        // Robust complex Cholesky (ridge the diagonal on failure)
        Eigen::LLT<ct::MatrixXcd> llt(sigma);
        double ridge = 1e-12 * sigma.diagonal().real().maxCoeff();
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
    const double sd2 = (n_ > 1) ? static_cast<double>(n_ - 1) : 1.0;
    const bool working_l2 = (ctrl_.scaling_mode == dn::ScalingMode::L2);
    if (gvs_ctrl_.lambda_2 >= 0.0) {
        gvs_info_.lambda2_used = gvs_ctrl_.lambda_2;
    } else if (gvs_ctrl_.lambda_method == LambdaSelectionMethod::RidgeCV_1SE) {
        // lambdaCV has no internal standardization, so calibrate it on the R
        // reference scale (ZSCORE columns, squared norm n - 1) regardless of
        // the working mode: under ZSCORE feed X_ as is (bit-identical to R);
        // under L2 the centered columns differ only by the uniform factor
        // sqrt(n - 1), and the resulting lambda converts back by 1/(n - 1).
        const auto folds = ms::makeFoldAssignment(
            n_, gvs_ctrl_.cv_nfolds, resolved_cv_seed_);
        double lambda_zscore = 0.0;
        if (working_l2) {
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
            working_l2 ? lambda_zscore / sd2 : lambda_zscore;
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
        const double lam =
            (gvs_ctrl_.lambda_method == LambdaSelectionMethod::EnetCCD_1SE)
                ? cv.cv_1se()
                : cv.cv_min();
        const double scale_adjust = working_l2 ? 1.0 : sd2;
        gvs_info_.lambda2_used =
            lam * static_cast<double>(p_) / 2.0 * scale_adjust;
    }

    if (verbose_) {
        CTREX_INFO("[CTRexGVS] " << gvs_info_.max_clusters
                   << " clusters, lambda_2 = " << gvs_info_.lambda2_used);
    }
}


// ============================================================================
// Cluster-MVN dummy replicate block
// ============================================================================

ct::MatrixXcd CTRexGVSSelector::drawClusterDummyBlock(std::mt19937& gen) const {
    ct::MatrixXcd block(n_, p_);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);

    Eigen::Index col_offset = 0;
    for (std::size_t z = 0; z < clusters_.size(); ++z) {
        const auto size = static_cast<Eigen::Index>(clusters_[z].size());

        // W: n x size iid CN(0, 1)
        ct::MatrixXcd W(n_, size);
        for (Eigen::Index j = 0; j < size; ++j) {
            for (Eigen::Index i = 0; i < n_; ++i) {
                W(i, j) = ct::Scalar(normal(gen) * inv_sqrt2,
                                     normal(gen) * inv_sqrt2);
            }
        }

        // Rows x^T = w^T L^T so that cov(x) = L L^H = sigma
        block.middleCols(col_offset, size) =
            W * cluster_chol_[z].transpose();
        col_offset += size;
    }
    return block;
}


// ============================================================================
// Augmented base (shared X block + response)
// ============================================================================

void CTRexGVSSelector::buildAugmentedBase(Eigen::Index num_dummies) {
    const double lambda2 = gvs_info_.lambda2_used;
    const Eigen::Index p_dummy = p_ + num_dummies;

    if (gvs_ctrl_.gvs_type == GVSType::cEN) {
        // X block: (n + p_dummy) x p, rows n+j carry sqrt(lambda2) at col j
        // (j < p), everything scaled by 1/sqrt(1 + lambda2)
        const double scale = 1.0 / std::sqrt(1.0 + lambda2);
        X_aug_ = ct::MatrixXcd::Zero(n_ + p_dummy, p_);
        X_aug_.topRows(n_) = *X_;
        for (Eigen::Index j = 0; j < p_; ++j) {
            X_aug_(n_ + j, j) = ct::Scalar(std::sqrt(lambda2), 0.0);
        }
        X_aug_ *= scale;

        y_aug_ = ct::VectorXcd::Zero(n_ + p_dummy);
        y_aug_.head(n_) = y_centered_;
    } else {
        // cIEN: (n + max_clusters) x p; informed rows
        // sqrt(lambda2) / sqrt(cluster_size) * indicator
        const auto num_clusters =
            static_cast<Eigen::Index>(clusters_.size());
        X_aug_ = ct::MatrixXcd::Zero(n_ + num_clusters, p_);
        X_aug_.topRows(n_) = *X_;
        for (Eigen::Index z = 0; z < num_clusters; ++z) {
            const double row_scale = std::sqrt(lambda2) /
                std::sqrt(static_cast<double>(
                    clusters_[static_cast<std::size_t>(z)].size()));
            for (auto j : clusters_[static_cast<std::size_t>(z)]) {
                X_aug_(n_ + z, j) = ct::Scalar(row_scale, 0.0);
            }
        }

        y_aug_ = ct::VectorXcd::Zero(n_ + num_clusters);
        y_aug_.head(n_) = y_centered_;
    }

    // Re-standardize the augmented X block (selector scaling mode) and
    // re-center y (R does scale_x(X_dummy) and y - mean(y) after augmentation)
    dn::centerAndNormalizeMatrix(X_aug_, ctrl_.eps, verbose_,
                                 ctrl_.scaling_mode);
    scaler::centerYInPlace(y_aug_);
}


// ============================================================================
// buildDesign: MVN dummies + augmentation per experiment
// ============================================================================

void CTRexGVSSelector::buildDesign(Eigen::Index num_dummies,
                                   int lloop_iteration) {
    if (num_dummies % p_ != 0) {
        throw std::logic_error(
            "CTRexGVSSelector: num_dummies must be a multiple of p.");
    }
    const Eigen::Index w_max = num_dummies / p_;
    const double lambda2 = gvs_info_.lambda2_used;

    buildAugmentedBase(num_dummies);
    const Eigen::Index n_aug = X_aug_.rows();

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

    // 2. Augment and standardize the per-experiment dummy blocks
    std::vector<ct::MatrixXcd> blocks(static_cast<std::size_t>(ctrl_.K));
    for (int k = 0; k < ctrl_.K; ++k) {
        ct::MatrixXcd block = ct::MatrixXcd::Zero(n_aug, num_dummies);
        block.topRows(n_) = raw[static_cast<std::size_t>(k)];

        if (gvs_ctrl_.gvs_type == GVSType::cEN) {
            // Identity rows for the dummy columns:
            // global row n + p + j carries sqrt(lambda2), scaled 1/sqrt(1+l2)
            const double scale = 1.0 / std::sqrt(1.0 + lambda2);
            for (Eigen::Index j = 0; j < num_dummies; ++j) {
                block(n_ + p_ + j, j) = ct::Scalar(std::sqrt(lambda2), 0.0);
            }
            block.bottomRows(block.rows() - n_) *= scale;
            block.topRows(n_) *= scale;
        } else {
            // cIEN: indicator columns replicated verbatim over the dummy
            // blocks (dummy col j gets the membership of original var j —
            // replicated R quirk)
            for (Eigen::Index z = 0;
                 z < static_cast<Eigen::Index>(clusters_.size()); ++z) {
                const double row_scale = std::sqrt(lambda2) /
                    std::sqrt(static_cast<double>(
                        clusters_[static_cast<std::size_t>(z)].size()));
                for (auto j : clusters_[static_cast<std::size_t>(z)]) {
                    for (Eigen::Index w = 0; w < w_max; ++w) {
                        block(n_ + z, w * p_ + j) =
                            ct::Scalar(row_scale, 0.0);
                    }
                }
            }
        }

        dn::centerAndNormalizeMatrix(block, ctrl_.eps, verbose_,
                                     ctrl_.scaling_mode);
        blocks[static_cast<std::size_t>(k)] = std::move(block);
    }

    runner_->setDesign(
        Eigen::Map<const Eigen::MatrixXcd>(X_aug_.data(), X_aug_.rows(),
                                           X_aug_.cols()),
        Eigen::Map<const Eigen::VectorXcd>(y_aug_.data(), y_aug_.size()),
        std::move(blocks));
}

// ============================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_gvs */
