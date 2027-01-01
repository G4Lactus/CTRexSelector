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
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>

// ml_methods includes
#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cml_methods/stats/complex_moments.hpp>

// tsolvers includes
#include <ctsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

// ============================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_gvs
namespace ctrex::ctrex_selector_methods::ad::ctrex_gvs {

// ============================================================================

// Namespace aliases
namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace ms = ctrex::ml_methods::model_selection;
namespace stats = ctrex::ml_methods::stats;
namespace svd = ctrex::ml_methods::svd;
namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;
namespace fpc = ctrex::utils::fp_classify;
namespace disp = ctrex_core::disp;

namespace {

/** @brief Returns the name under which the selector reports a linkage that it takes. */
std::string linkage_name(hac::LinkageMethod linkage) {
    switch (linkage) {
        case hac::LinkageMethod::SINGLE:   return "single";
        case hac::LinkageMethod::COMPLETE: return "complete";
        case hac::LinkageMethod::AVERAGE:  return "average";
        case hac::LinkageMethod::WPGMA:    return "wpgma";
        case hac::LinkageMethod::WARD:  break;  // refused at construction
    }
    return "unknown";
}

/** @brief Returns the name of the lambda2 rule @p method, as the control spells it. */
std::string lambda2_method_name(GVSLambda2Method method) {
    switch (method) {
        case GVSLambda2Method::CV_1SE_CCD:     return "CV_1SE_CCD";
        case GVSLambda2Method::CV_1SE_IEN_CCD: return "CV_1SE_IEN_CCD";
        case GVSLambda2Method::CV_MIN_IEN_CCD: return "CV_MIN_IEN_CCD";
        case GVSLambda2Method::AUTO:           break;  // names no rule
    }
    return "unknown";
}

/** @brief Returns whether a value is the default @p default_value, a finite number. NaN is not. */
bool is_default(double value, double default_value) { return fpc::isfinite(value) && value == default_value; }

/** @brief Returns V S V^T of a computed SVD, the symmetric root of the matrix that was decomposed. */
template <class Decomposition>
ct::MatrixXd symmetric_root_from(const Decomposition& decomposition, Eigen::Index members) {
    if (decomposition.info() != Eigen::Success) {
        throw std::runtime_error("CTRexGVSSelector: the SVD of a cluster of " + std::to_string(members) +
                                 " columns failed, so its dummies cannot be drawn.");
    }
    const auto& V = decomposition.matrixV();
    return V * decomposition.singularValues().asDiagonal() * V.transpose();
}

/** @brief Returns the factor F (min(n, 2m) x 2m) of a cluster X_c (n x m, n >= 2): F^T F = U^T U / (n - 1) with
 *  U = [Re X_c, Im X_c], which holds the covariance and the pseudo-covariance of the cluster together. F is
 *  U / sqrt(n - 1) for 2m >= n, else the symmetric root for members of norm 1, times their norms. Both follow U
 *  continuously, also at a singular cluster, so every build draws the same dummies up to rounding. A triangular
 *  factor does not: behind a dependent column its rows follow a remainder that is rounding. */
ct::MatrixXd matched_cluster_factor(const ct::MatrixXcd& X_c, svd::SVDMethod method) {
    const Eigen::Index n = X_c.rows();
    const Eigen::Index m = X_c.cols();
    const double root_of_rows = std::sqrt(static_cast<double>(n - 1));
    ct::MatrixXd U(n, 2 * m);
    U << X_c.real(), X_c.imag();
    if (2 * m >= n) { return U / root_of_rows; }

    // H = V S V^T from the SVD of the triangular factor of W, which is U with every member at norm 1, so that a
    // member of a small unit beside a large one keeps its digits. The stable norm holds for every unit of X.
    Eigen::RowVectorXd norms(2 * m);
    norms << X_c.colwise().stableNorm(), X_c.colwise().stableNorm();
    U *= norms.cwiseInverse().asDiagonal();
    const Eigen::HouseholderQR<ct::MatrixXd> qr(U);
    const ct::MatrixXd R = qr.matrixQR().topRows(2 * m).triangularView<Eigen::Upper>();
    ct::MatrixXd F = method == svd::SVDMethod::JACOBI
        ? symmetric_root_from(Eigen::JacobiSVD<ct::MatrixXd, Eigen::ComputeFullV>(R), m)
        : symmetric_root_from(Eigen::BDCSVD<ct::MatrixXd, Eigen::ComputeFullV>(R), m);
    F *= (norms / root_of_rows).asDiagonal();

    // Exactly zero where U is, so the dummies of a real cluster are exactly real
    for (Eigen::Index j = 0; j < 2 * m; ++j) {
        if ((U.col(j).array() == 0.0).all()) { F.col(j).setZero(); }
    }
    return F;
}

/** @brief Draws n rows of a MATCHED cluster D_c: [Re D_c, Im D_c] = G F with the factor F of the cluster and G
 *  standard normal, filled column by column, also where F has a row of zeros. One normal pair gives the rows i
 *  and i + 1 of a column, and for an odd n the second value of its last pair is not used. The imaginary parts of a
 *  real cluster are exactly zero, because the right half of its F is. */
ct::MatrixXcd draw_matched_cluster(const ct::MatrixXd& F, Eigen::Index n, std::mt19937& rng) {
    ct::MatrixXd G(n, F.rows());
    for (Eigen::Index j = 0; j < G.cols(); ++j) {
        for (Eigen::Index i = 0; i < n; i += 2) {
            const auto [first, second] = ctrex::utils::random::normal_pair(rng);
            G(i, j) = first;
            if (i + 1 < n) { G(i + 1, j) = second; }
        }
    }
    const Eigen::Index m = F.cols() / 2;
    const ct::MatrixXd parts = G * F;
    ct::MatrixXcd D(n, m);
    D.real() = parts.leftCols(m);
    D.imag() = parts.rightCols(m);
    return D;
}

/** @brief Draws n rows of a COMPLEX_GAUSSIAN cluster D_c = W L^H with W iid CN(0, 1), column by column with one
 *  normal pair per entry. The expected D_c^H D_c is n L L^H = n sigma, sigma the moment matrix of the cluster. */
ct::MatrixXcd draw_proper_cluster(const ct::MatrixXcd& L, Eigen::Index n, std::mt19937& rng) {
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    ct::MatrixXcd W(n, L.rows());
    for (Eigen::Index j = 0; j < W.cols(); ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const auto [re, im] = ctrex::utils::random::normal_pair(rng);
            W(i, j) = ct::Scalar(re * inv_sqrt2, im * inv_sqrt2);
        }
    }
    return W * L.adjoint();
}

} /* anonymous namespace */

// ============================================================================
// Constructor
// ============================================================================

CTRexGVSSelector::CTRexGVSSelector(
    Eigen::Map<ct::MatrixXcd>& X,
    const Eigen::Map<ct::VectorXcd>& y,
    double tFDR,
    CTRexGVSControl gvs_control
    )
    : CTRexSelector(X, y, tFDR, prepare_base_control(gvs_control),
                    // The checks of this selector run inside the base constructor, before X is touched
                    [&gvs_control](const ctrex_core::CTRexControl&, Eigen::Index n, Eigen::Index p) {
                        resolve_and_validate_gvs_control(gvs_control, n, p);
                    },
                    "CTRexGVSSelector"),
      gvs_control_(std::move(gvs_control)) {

    // The seed of the folds has 32 bits: the low 32 bits of cv_seed, or those of the selector seed through
    // mix_seed(). Two seeds that differ by a multiple of 2^32 give the same folds. The dummies read all 64 bits of
    // the selector seed through a std::seed_seq (prepare_dummies_for_L_step()).
    if (gvs_control_.cv_seed >= 0) {
        resolved_cv_seed_ = static_cast<unsigned int>(gvs_control_.cv_seed);
    } else if (seed_ >= 0) {
        resolved_cv_seed_ =
            dummygen::mix_seed(static_cast<std::uint32_t>(seed_), 1u);
    } else {
        resolved_cv_seed_ = std::random_device{}();
    }
}


// ============================================================================
// Control checks
// ============================================================================

ctrex_core::CTRexControl CTRexGVSSelector::prepare_base_control(const CTRexGVSControl& gvs_control) {
    ctrex_core::CTRexControl base = gvs_control;
    base.solver_type = resolved_solver_type(gvs_control);
    // The base would refuse a value that is negative or not finite with a text that names no other field
    base.solver_params.lambda2 = disp::CTSolverParams{}.lambda2;
    return base;
}


disp::CTSolverType CTRexGVSSelector::resolved_solver_type(const CTRexGVSControl& gvs_control) {
    const bool default_on_ien =
        gvs_control.gvs_type == GVSType::IEN && gvs_control.solver_type == disp::CTSolverType::CTENET;
    return default_on_ien ? disp::CTSolverType::CTIENET : gvs_control.solver_type;
}


void CTRexGVSSelector::validate_base_fields(const CTRexGVSControl& gvs_control) {
    const std::string who = "CTRexGVSSelector: ";

    const disp::CTSolverType solver = resolved_solver_type(gvs_control);
    if (gvs_control.gvs_type == GVSType::EN) {
        if (solver != disp::CTSolverType::CTENET && solver != disp::CTSolverType::CTENET_AUG) {
            throw std::invalid_argument(
                who + "solver_type must be CTENET (the default) or CTENET_AUG for gvs_type = EN. Got: " +
                disp::solver_type_name(solver) + ".");
        }
    } else if (solver != disp::CTSolverType::CTIENET && solver != disp::CTSolverType::CTIENET_AUG) {
        throw std::invalid_argument(
            who + "solver_type must be CTIENET (which the default CTENET stands for) or CTIENET_AUG for "
            "gvs_type = IEN. Got: " + disp::solver_type_name(solver) + ".");
    }

    const dummygen::DummyDistribution::Type dummies = gvs_control.dummy_distribution.get_type();
    if (dummies != dummygen::DummyDistribution::Type::MATCHED &&
        dummies != dummygen::DummyDistribution::Type::COMPLEX_GAUSSIAN) {
        throw std::invalid_argument(who + "dummy_distribution must be MATCHED (the default) or COMPLEX_GAUSSIAN.");
    }

    const disp::CTSolverParams& params = gvs_control.solver_params;
    const disp::CTSolverParams defaults;
    if (!is_default(params.lambda2, defaults.lambda2)) {
        throw std::invalid_argument(
            who + "solver_params.lambda2 is not read by T-Rex+GVS. Set lambda2 of its own control: a value "
            ">= 0, or a negative one for the rule of lambda2_method. Got: solver_params.lambda2 = " +
            ctrex::utils::text::number(params.lambda2) + ".");
    }
    for (const auto& [name, value, default_value] :
         {std::tuple{"exch_tie_alpha", params.exch_tie_alpha, defaults.exch_tie_alpha},
          std::tuple{"exch_tie_floor", params.exch_tie_floor, defaults.exch_tie_floor}}) {
        if (!is_default(value, default_value)) {
            throw std::invalid_argument(
                who + "solver_params." + name + " is not read by T-Rex+GVS, which runs no greedy solver. Got: " +
                ctrex::utils::text::number(value) + ".");
        }
    }
}


void CTRexGVSSelector::resolve_and_validate_gvs_control(CTRexGVSControl& gvs_control, Eigen::Index n,
                                                        Eigen::Index p) {
    const std::string who = "CTRexGVSSelector: ";

    // The moment matrices of the clusters divide by n - 1
    if (n < 2) {
        throw std::invalid_argument(who + "X must have at least 2 rows. Got: n = " + std::to_string(n) + ".");
    }

    validate_base_fields(gvs_control);
    // The control names the solver that runs
    gvs_control.solver_type = resolved_solver_type(gvs_control);

    if (gvs_control.svd_method != svd::SVDMethod::JACOBI &&
        gvs_control.svd_method != svd::SVDMethod::DIVIDE_AND_CONQUER) {
        throw std::invalid_argument(who + "svd_method must be JACOBI (the default) or DIVIDE_AND_CONQUER.");
    }

    if (fpc::isnan(gvs_control.corr_max) || gvs_control.corr_max <= 0.0 ||
        gvs_control.corr_max >= 1.0) {
        throw std::invalid_argument(who + "corr_max must be in (0, 1). Got: " +
                                    ctrex::utils::text::number(gvs_control.corr_max));
    }

    // The merge heights of WARD are no coherence distances, so a cut at 1 - corr_max has no meaning on them
    switch (gvs_control.hc_linkage) {
        case hac::LinkageMethod::SINGLE:
        case hac::LinkageMethod::COMPLETE:
        case hac::LinkageMethod::AVERAGE:
        case hac::LinkageMethod::WPGMA:
            break;
        default:
            throw std::invalid_argument(who + "hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
    }

    // NaN and infinity are neither a value (>= 0) nor the sentinel (< 0)
    if (!fpc::isfinite(gvs_control.lambda2)) {
        throw std::invalid_argument(
            who + "lambda2 must be finite. A value >= 0 is used as it is, a "
            "negative value lets lambda2_method choose it. Got: " +
            ctrex::utils::text::number(gvs_control.lambda2));
    }
    if (gvs_control.lambda2 > 0.0 &&
        !fpc::isfinite(gvs_control.lambda2 * dn::scaled_squared_norm(gvs_control.scaling_mode, n))) {
        throw std::invalid_argument(who + "lambda2 must be finite, also times n - 1 under ZSCORE. Got: " +
                                    ctrex::utils::text::number(gvs_control.lambda2));
    }

    // The rules of the IEN geometry consume the group structure, which the EN track does not have in its
    // penalty. They are refused there also beside a lambda2 that is given.
    if (gvs_control.gvs_type != GVSType::IEN && (gvs_control.lambda2_method == GVSLambda2Method::CV_1SE_IEN_CCD ||
                                                 gvs_control.lambda2_method == GVSLambda2Method::CV_MIN_IEN_CCD)) {
        throw std::invalid_argument(
            who + "the rules CV_1SE_IEN_CCD and CV_MIN_IEN_CCD of lambda2_method read the "
            "group structure and need gvs_type = IEN.");
    }

    // The fields of the cross-validation that will choose lambda2, so that
    // the refusal does not come from a tuner in the middle of select().
    // The fixed default (AUTO) runs none.
    const GVSLambda2Method method = gvs_control.lambda2_method;
    if (gvs_control.lambda2 < 0.0 && method != GVSLambda2Method::AUTO) {
        if (gvs_control.cv_n_folds < 2 ||
            static_cast<Eigen::Index>(gvs_control.cv_n_folds) > n) {
            throw std::invalid_argument(
                who + "cv_n_folds must be in [2, n]. Got: cv_n_folds = " +
                std::to_string(gvs_control.cv_n_folds) + ", n = " +
                std::to_string(n));
        }
        // The fit of a fold needs two rows, and the largest test fold holds ceil(n / cv_n_folds)
        const Eigen::Index smallest_training_fold = n - (n + gvs_control.cv_n_folds - 1) / gvs_control.cv_n_folds;
        if (smallest_training_fold < 2) {
            throw std::invalid_argument(
                who + "the smallest training fold of a rule of lambda2_method, n - ceil(n / cv_n_folds) rows, must "
                "have >= 2 rows. Got: cv_n_folds = " + std::to_string(gvs_control.cv_n_folds) + ", n = " +
                std::to_string(n) + ", so " + std::to_string(smallest_training_fold) + ".");
        }
        // One value is no grid: the rule would return it whatever the data say
        if (method == GVSLambda2Method::CV_1SE_IEN_CCD ||
            method == GVSLambda2Method::CV_MIN_IEN_CCD) {
            if (gvs_control.cv_n_lambda2 < 2 || gvs_control.cv_n_lambda1 < 2) {
                throw std::invalid_argument(
                    who + "cv_n_lambda2 and cv_n_lambda1 must be >= 2 for the "
                    "rules CV_1SE_IEN_CCD and CV_MIN_IEN_CCD. Got: cv_n_lambda2 = " +
                    std::to_string(gvs_control.cv_n_lambda2) +
                    ", cv_n_lambda1 = " +
                    std::to_string(gvs_control.cv_n_lambda1));
            }
            if (!fpc::isfinite(gvs_control.cv_dfmax_ratio)) {
                throw std::invalid_argument(
                    who + "cv_dfmax_ratio must be finite for the rules CV_1SE_IEN_CCD and CV_MIN_IEN_CCD. A value "
                    "<= 0 switches the support cap off. Got: cv_dfmax_ratio = " +
                    ctrex::utils::text::number(gvs_control.cv_dfmax_ratio));
            }
        } else {
            if (gvs_control.cv_n_lambda < 2) {
                throw std::invalid_argument(
                    who + "cv_n_lambda must be >= 2 for the rule CV_1SE_CCD. Got: cv_n_lambda = " +
                    std::to_string(gvs_control.cv_n_lambda));
            }
            // A subnormal ratio counts as 0, as in the class
            if (fpc::isnan(gvs_control.cv_lambda_min_ratio) ||
                gvs_control.cv_lambda_min_ratio < std::numeric_limits<double>::min() ||
                gvs_control.cv_lambda_min_ratio >= 1.0) {
                throw std::invalid_argument(
                    who + "cv_lambda_min_ratio must be in (0, 1) and at least " +
                    ctrex::utils::text::number(std::numeric_limits<double>::min()) +
                    " for the rule CV_1SE_CCD. Got: cv_lambda_min_ratio = " +
                    ctrex::utils::text::number(gvs_control.cv_lambda_min_ratio));
            }
        }
    }

    // Without prior_groups the selector clusters the columns and numbers the
    // groups itself, so there is nothing that group_labels could name
    if (gvs_control.prior_groups.empty()) {
        if (!gvs_control.group_labels.empty()) {
            throw std::invalid_argument(
                who + "group_labels names the groups of prior_groups and needs them. Got: " +
                std::to_string(gvs_control.group_labels.size()) + " labels and no prior_groups.");
        }
        if (p < 2) {
            throw std::invalid_argument(
                who + "without prior_groups the selector clusters the "
                "columns, which needs at least 2 of them. Got: p = " +
                std::to_string(p));
        }
        return;
    }

    // prior_groups: one id per column. p ids fill at most the ids 0 to
    // p - 1, so every id is bounded by p before the ids are counted.
    const auto num_ids = static_cast<Eigen::Index>(gvs_control.prior_groups.size());
    if (num_ids != p) {
        throw std::invalid_argument(
            who + "prior_groups must have one id per column of X. Got: " +
            std::to_string(num_ids) + " ids and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < num_ids; ++j) {
        const Eigen::Index id = gvs_control.prior_groups[static_cast<std::size_t>(j)];
        if (id < 0 || id >= p) {
            throw std::invalid_argument(
                who + "the ids of prior_groups must lie in [0, p - 1] and "
                "run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(id) + " at column " + std::to_string(j) +
                ", p = " + std::to_string(p));
        }
        max_id = std::max(max_id, id);
    }
    std::vector<bool> seen(static_cast<std::size_t>(max_id + 1), false);
    for (const Eigen::Index id : gvs_control.prior_groups) {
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

    // group_labels: empty, or one name per group
    if (!gvs_control.group_labels.empty() && gvs_control.group_labels.size() != seen.size()) {
        throw std::invalid_argument(
            who + "group_labels must have one entry per group. Got: " +
            std::to_string(gvs_control.group_labels.size()) + " entries and " +
            std::to_string(seen.size()) + " groups.");
    }
}


// ============================================================================
// Setup: the groups and the factors of their dummies
// ============================================================================

void CTRexGVSSelector::setup_gvs() {
    if (!gvs_control_.prior_groups.empty()) {
        setup_gvs_prior_groups();
    } else {
        setup_gvs_cluster();
    }

    gvs_setup_.num_groups = gvs_setup_.clusters_list.size();
    gvs_setup_.group_labels = gvs_control_.group_labels;
    gvs_setup_.assigned_groups.resize(p_);
    for (std::size_t z = 0; z < gvs_setup_.num_groups; ++z) {
        for (const Eigen::Index j : gvs_setup_.clusters_list[z]) {
            gvs_setup_.assigned_groups(j) = static_cast<int>(z);
        }
    }

    // The result takes the groups before the factors are formed, so it holds them also when a factor throws
    gvs_result_.gvs_type = gvs_control_.gvs_type;
    gvs_result_.num_groups = gvs_setup_.num_groups;
    gvs_result_.group_labels = gvs_setup_.group_labels;
    gvs_result_.hc_linkage_used = gvs_setup_.hc_linkage_used;
    gvs_result_.assigned_groups = gvs_setup_.assigned_groups;

    finalize_setup();
}


void CTRexGVSSelector::setup_gvs_prior_groups() {
    // The supplied ids, checked at construction, are the groups. The clustering helpers count labels from 1.
    std::vector<int> labels(static_cast<std::size_t>(p_), 0);
    for (Eigen::Index j = 0; j < p_; ++j) {
        labels[static_cast<std::size_t>(j)] =
            static_cast<int>(gvs_control_.prior_groups[static_cast<std::size_t>(j)]) + 1;
    }
    gvs_setup_.hc_linkage_used = "prior";
    gvs_setup_.clusters_list = hac::group_indices_by_label(labels);
}


void CTRexGVSSelector::setup_gvs_cluster() {
    // Cluster the columns that the solvers see and that the cluster dummies copy: under centering a
    // mean that the columns share forms no group. A constant column is refused at construction then.
    const ct::MatrixXd dist = corr_distance_matrix();
    const auto merges = hac::agglomerative_cluster(dist, gvs_control_.hc_linkage, corr_tie_tolerance);
    const std::vector<int> labels =
        hac::cut_tree_by_height(merges, p_, 1.0 - gvs_control_.corr_max, corr_tie_tolerance);
    gvs_setup_.hc_linkage_used = linkage_name(gvs_control_.hc_linkage);
    gvs_setup_.clusters_list = hac::group_indices_by_label(labels);
}


void CTRexGVSSelector::finalize_setup() {
    // One factor per cluster for the draws of its dummies, from the working columns as they are (not
    // centered here): the real factor of the stacked parts for MATCHED, the complex Cholesky factor of the
    // Hermitian moment matrix for COMPLEX_GAUSSIAN
    const bool matched = ctrex_control_.dummy_distribution.get_type() == dummygen::DummyDistribution::Type::MATCHED;
    gvs_setup_.cholesky_lower_list.clear();
    gvs_setup_.matched_cluster_factors.clear();
    // One Eigen thread: Eigen splits a product by the team size, and the factors of a seeded run do not
    // depend on the thread count
    const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);
    for (const auto& cluster : gvs_setup_.clusters_list) {
        const auto size = static_cast<Eigen::Index>(cluster.size());
        ct::MatrixXcd X_sub(n_, size);
        for (Eigen::Index c = 0; c < size; ++c) {
            X_sub.col(c) = X_->col(cluster[static_cast<std::size_t>(c)]);
        }
        if (matched) {
            gvs_setup_.matched_cluster_factors.push_back(matched_cluster_factor(X_sub, gvs_control_.svd_method));
            continue;
        }
        ct::MatrixXcd sigma = stats::hermitian_second_moment(X_sub);

        // Robust complex Cholesky (ridge the diagonal on failure). The ridge has a positive floor, so the
        // loop also ends for a sigma whose largest entry is subnormal, where a purely relative ridge would
        // start at 0. A zero column, and under centering a constant one, is refused at construction.
        Eigen::LLT<ct::MatrixXcd> llt(sigma);
        const double max_diag = sigma.diagonal().real().maxCoeff();
        double ridge = 1e-12 * std::max(max_diag, 1.0);
        while (llt.info() != Eigen::Success) {
            sigma.diagonal().array() += ct::Scalar(ridge, 0.0);
            llt.compute(sigma);
            ridge *= 10.0;
            if (ridge > 1.0) {
                throw std::runtime_error(
                    "CTRexGVSSelector: the covariance of a cluster of " + std::to_string(cluster.size()) +
                    " columns cannot be factorized, also with a ridge on its diagonal.");
            }
        }
        gvs_setup_.cholesky_lower_list.push_back(llt.matrixL());
    }
}


// ============================================================================
// on_select_begin: the setup, then lambda2
// ============================================================================

void CTRexGVSSelector::on_select_begin() {
    setup_gvs();

    // One Eigen thread for the rules of lambda2, as for the factors of finalize_setup()
    const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);

    // lambda2: given, the fixed default, or the pick of a rule with seed-deterministic folds. Each of them is
    // stated for columns of norm 1, and lambda2_used reports it so in every scaling mode.
    // prepare_dummies_for_L_step() converts it once to the working columns. The system under ZSCORE is then the
    // one under L2 times one factor, and a LARS path does not change under it. The tests Lambda2OfASelector and
    // CTRexGVSScalingModeParity pin T_stop, the votes and the selection of both tracks in both domains.

    // AUTO names no rule: it stands for the fixed default_lambda2. The
    // constructor refuses the IEN-geometry rules on the EN track.
    const GVSLambda2Method method = gvs_control_.lambda2_method;
    const bool ien_method = (method == GVSLambda2Method::CV_1SE_IEN_CCD ||
                             method == GVSLambda2Method::CV_MIN_IEN_CCD);

    // A rule fits the model of the selector: an intercept exactly when the working X and y are centered
    const bool intercept = ctrex_control_.center;

    gvs_result_.lambda2_cv_diagnostics = ms::Lambda2CVDiagnostics{};
    const auto tuner_t0 = std::chrono::steady_clock::now();
    const bool rule_runs = gvs_control_.lambda2 < 0.0 && method != GVSLambda2Method::AUTO;
    if (gvs_control_.lambda2 >= 0.0) {
        gvs_result_.lambda2_used = gvs_control_.lambda2;
    } else if (method == GVSLambda2Method::AUTO) {
        // The fixed default of both tracks
        gvs_result_.lambda2_used = default_lambda2;
    } else if (ien_method) {
        // Cross-validation of the informed elastic-net criterion over a grid of lambda2, with the best lambda_1
        // for each value. It scales the columns to norm 1 itself, so its pick is stated for them. The lengths of
        // the two grids are cv_n_lambda2 and cv_n_lambda1, and the support cap follows cv_dfmax_ratio.
        const ct::VectorXi& groups0 = gvs_setup_.assigned_groups;
        ms::InformedElasticNetCV cv;
        cv.fit(*X_, y_, groups0, gvs_control_.cv_n_folds,
               gvs_control_.cv_n_lambda2, /*lambda2_ratio=*/1e4,
               gvs_control_.cv_n_lambda1, /*lambda1_min_ratio=*/-1.0,
               resolved_cv_seed_, /*max_iter=*/100000, ms::InformedElasticNetCV::default_tolerance,
               gvs_control_.cv_dfmax_ratio, intercept);
        const bool one_se = method == GVSLambda2Method::CV_1SE_IEN_CCD;
        gvs_result_.lambda2_cv_diagnostics = cv.get_diagnostics(one_se);
        gvs_result_.lambda2_used = one_se ? cv.get_cv_1se() : cv.get_cv_min();
    } else {
        // A response without variation has no scale: zero, or with an intercept constant by the test of the
        // solvers. Without an intercept a constant response is one that the columns can explain.
        ct::VectorXcd response = y_;
        ct::Scalar response_mean(0.0, 0.0);
        const bool varies = !intercept || ctrex::ctsolvers::ad::solver_utils::preprocessing::center_response(
            response, response_mean, std::numeric_limits<double>::epsilon());
        const double response_scale = response.norm() / std::sqrt(static_cast<double>(n_));
        if (!varies || response_scale == 0.0) {
            throw std::invalid_argument(
                std::string("CTRexGVSSelector: the rule CV_1SE_CCD of lambda2_method needs a response ") +
                (intercept ? "with variation" : "that is not zero") +
                ". Give lambda2 a value, or leave lambda2_method at its default.");
        }

        // Ridge cross-validation of the response over its root mean square, so the units of y change nothing.
        // Its one-standard-error value is the lambda2 of that fit on columns of norm 1.
        const ct::VectorXcd unit_response = response / response_scale;
        ms::ElasticNetCV cv;
        cv.fit(*X_, unit_response, /*alpha=*/0.0, gvs_control_.cv_n_folds,
               /*n_lambda=*/gvs_control_.cv_n_lambda,
               /*lambda_min_ratio=*/gvs_control_.cv_lambda_min_ratio,
               /*seed=*/resolved_cv_seed_, /*standardize=*/true, intercept);
        gvs_result_.lambda2_used = cv.get_cv_1se();
        gvs_result_.lambda2_cv_diagnostics.num_nonconverged = cv.get_num_nonconverged();
        const Eigen::Index grid_size = cv.get_lambdas().size();
        ms::record_grid_pick(gvs_result_.lambda2_cv_diagnostics, cv.get_index_1se(), grid_size,
                             /*upper_edge_benign=*/grid_size < gvs_control_.cv_n_lambda);
    }

    // Tuner health record: ran + wall-clock for every rule that ran (the
    // branches of the rules already filled the other fields).
    if (rule_runs) {
        gvs_result_.lambda2_cv_diagnostics.ran = true;
        gvs_result_.lambda2_cv_diagnostics.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tuner_t0).count();
        const ms::Lambda2CVDiagnostics& record = gvs_result_.lambda2_cv_diagnostics;
        for (const std::string& warning :
             {ms::boundary_pick_message(record, lambda2_method_name(method), gvs_result_.lambda2_used),
              ms::nonconvergence_message(record, lambda2_method_name(method), gvs_result_.lambda2_used)}) {
            if (!warning.empty()) { CTREX_WARN("CTRexGVSSelector: " << warning); }
        }
    }

    if (verbose_) {
        CTREX_INFO("[CTRexGVS] " << gvs_setup_.num_groups
                   << " clusters, lambda2 = " << gvs_result_.lambda2_used);
    }
}


// ============================================================================
// Cluster-MVN dummy replicate block
// ============================================================================

ct::MatrixXcd CTRexGVSSelector::draw_cluster_dummy_layer(std::mt19937& rng) const {
    ct::MatrixXcd block(n_, p_);
    // One Eigen thread: a cluster of about 200 columns would give other last bits for another thread count
    const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);
    const bool matched = ctrex_control_.dummy_distribution.get_type() == dummygen::DummyDistribution::Type::MATCHED;

    // Draw order: clusters ascending. Column c of the colored draw of a cluster goes to the position of its
    // c-th member, so dummy column j of the block belongs to the cluster of variable j: the group the IEN
    // solvers assign to dummy column j of every layer.
    for (std::size_t z = 0; z < gvs_setup_.clusters_list.size(); ++z) {
        const auto& members = gvs_setup_.clusters_list[z];
        const auto size = static_cast<Eigen::Index>(members.size());
        const ct::MatrixXcd colored = matched ? draw_matched_cluster(gvs_setup_.matched_cluster_factors[z], n_, rng)
                                              : draw_proper_cluster(gvs_setup_.cholesky_lower_list[z], n_, rng);
        for (Eigen::Index c = 0; c < size; ++c) {
            block.col(members[static_cast<std::size_t>(c)]) = colored.col(c);
        }
    }
    return block;
}


// ============================================================================
// prepare_dummies_for_L_step: MVN dummies (realized norms kept) + per-L-iteration solver spec
// ============================================================================

void CTRexGVSSelector::prepare_dummies_for_L_step(Eigen::Index num_dummies,
                                   std::size_t L_iter) {
    if (num_dummies % p_ != 0) {
        throw std::logic_error(
            "CTRexGVSSelector: prepare_dummies_for_L_step(): num_dummies must be a multiple of p. Got: num_dummies = " +
            std::to_string(num_dummies) + ", p = " + std::to_string(p_));
    }
    const Eigen::Index w_max = num_dummies / p_;

    // 1. Raw n-row dummy draws per experiment (HCONCAT retains earlier blocks)
    std::vector<ct::MatrixXcd> raw(ctrex_control_.K);
    const bool hconcat = (ctrex_control_.lloop_strategy ==
                          ctrex_core::LLoopStrategy::HCONCAT) &&
                         !stored_raw_dummies_.empty();
    for (std::size_t k = 0; k < ctrex_control_.K; ++k) {
        const Eigen::Index old_cols = hconcat ? stored_raw_dummies_[k].cols() : 0;
        ct::MatrixXcd D_raw(n_, num_dummies);
        if (old_cols > 0) {
            D_raw.leftCols(old_cols) = stored_raw_dummies_[k];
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
            static_cast<std::uint32_t>(resolved_base_seed_ & 0xFFFFFFFFu),
            static_cast<std::uint32_t>(resolved_base_seed_ >> 32),
            static_cast<std::uint32_t>(k),
            static_cast<std::uint32_t>(L_iter),
            0x9E3779B9u  // golden-ratio constant for extra avalanche mixing
        };
        std::mt19937 rng(seq);

        for (Eigen::Index w = old_cols / p_; w < w_max; ++w) {
            D_raw.middleCols(w * p_, p_) = draw_cluster_dummy_layer(rng);
        }
        raw[k] = std::move(D_raw);
    }
    if (ctrex_control_.lloop_strategy == ctrex_core::LLoopStrategy::HCONCAT) {
        stored_raw_dummies_ = raw;
    }

    // 2. Dummy blocks with the share s = dummy_mean_share_ of their mean and with their realized column
    //    norms KEPT: the chi fluctuation of a draw is part of the dummy null (reference convention).
    //    A draw with entries of variance v has the expected squared norm (n - 1 + s^2) v. The moment of a
    //    cluster is divided by n - 1, which fits s = 0, so the factor below gives (n - 1) v for every s.
    const double s = dummy_mean_share_;
    const double norm_factor = std::sqrt(static_cast<double>(n_ - 1) / (static_cast<double>(n_ - 1) + s * s));
    std::vector<ct::MatrixXcd> blocks(ctrex_control_.K);
    for (std::size_t k = 0; k < ctrex_control_.K; ++k) {
        ct::MatrixXcd block = std::move(raw[k]);
        dn::shrink_column_means(block, s, ctrex_control_.max_inner_threads);
        if (s > 0.0) { block *= norm_factor; }
        blocks[k] = std::move(block);
    }

    // 3. Per-L-iteration solver spec: the penalty lives in the solver. It is
    //    solver_type of the control with its tolerance, the lambda2 of this
    //    run and, on the IEN track, the 0-based contiguous group ids. Spec
    //    BEFORE set_design (which clears the warm-started solvers).
    disp::CTSolverParams params = ctrex_control_.solver_params;
    // lambda2_used is stated for columns of norm 1. The penalty acts on a column by its ratio to ||x_j||^2, which
    // is 1 under L2 and n - 1 under ZSCORE. With this factor the two augmented systems differ by one global
    // factor, which moves no LARS path, so both modes select alike. NONE converts nothing.
    // Lambda2OfASelector pins it for both tracks, n >= p and p > n.
    params.lambda2 = gvs_result_.lambda2_used * dn::scaled_squared_norm(ctrex_control_.scaling_mode, n_);
    ct::VectorXi groups;
    if (gvs_control_.gvs_type == GVSType::IEN) { groups = gvs_setup_.assigned_groups; }
    experiment_runner_->set_solver(ctrex_control_.solver_type, params, std::move(groups));

    // 4. Shared design: the PLAIN working X and the working response
    //    (centered only under CTRexControl::center).
    experiment_runner_->set_design(
        Eigen::Map<const ct::MatrixXcd>(X_->data(), X_->rows(),
                                           X_->cols()),
        Eigen::Map<const ct::VectorXcd>(y_.data(),
                                           y_.size()),
        std::move(blocks));
}

// ============================================================================
// Finalization
// ============================================================================

void CTRexGVSSelector::finalize_selection_result(ctrex_core::CTRexResult& result) {
    // Widen the base result into the GVS result; the GVS fields are set
    static_cast<ctrex_core::CTRexResult&>(gvs_result_) = result;
}

// ============================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_gvs */
