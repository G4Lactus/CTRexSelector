// ============================================================================
// ctrex_da.cpp
// ============================================================================
/**
 * @file ctrex_da.cpp
 *
 * @brief Implementation of the dependency-aware Complex T-Rex selector.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>

// ml_methods includes
#include <cml_methods/stats/complex_moments.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

// ============================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_da
namespace ctrex::ctrex_selector_methods::ad::ctrex_da {

// ============================================================================

// Namespace aliases
namespace fdp = ctrex::ctrex_selector_methods::ad::utils::fdp;
namespace fpc = ctrex::utils::fp_classify;
namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace stats = ctrex::ml_methods::stats;
namespace ct = ctrex::utils::types;
namespace er = ctrex::ctrex_selector_methods::ad::utils::experiment_runner;

// ============================================================================
// Local helpers
// ============================================================================

namespace {

/** @brief Evenly-spaced subsample of @p v to @p m points (endpoints kept). */
std::vector<double> subsample_even(const std::vector<double>& v, std::size_t m) {
    const std::size_t N = v.size();
    if (m == 0 || m >= N) { return v; }
    std::vector<double> out;
    out.reserve(m);
    if (m == 1) { out.push_back(v.back()); return out; }
    for (std::size_t i = 0; i < m; ++i) {
        const auto idx = static_cast<std::size_t>(std::llround(
            static_cast<double>(i) * static_cast<double>(N - 1) /
            static_cast<double>(m - 1)));
        out.push_back(v[idx]);
    }
    return out;
}

/**
 * @brief Grid of the BT-style methods: one point per merge height h (ascending
 * rho = 1 - h), closed by the rho = 1 anchor at height 0. Each point keeps its h,
 * the height of its cut: 1 - rho is not h when 1 - h rounds, and a cut there can
 * drop the merge that defines the point.
 */
struct MergeHeightGrid {
    /** @brief The rho values, ascending. */
    std::vector<double> rho;
    /** @brief The merge height of each point (0 for the anchor). */
    std::vector<double> height;
};

/** @brief Returns the grid of the ascending merge heights @p heights, subsampled
 *  evenly to @p m points (rho and height at the same indices). */
MergeHeightGrid merge_height_grid(const std::vector<double>& heights, std::size_t m) {
    std::vector<double> rho_full;
    std::vector<double> height_full;
    rho_full.reserve(heights.size() + 1);
    height_full.reserve(heights.size() + 1);
    for (auto it = heights.rbegin(); it != heights.rend(); ++it) {
        rho_full.push_back(1.0 - *it);
        height_full.push_back(*it);
    }
    rho_full.push_back(1.0);
    height_full.push_back(0.0);
    return {subsample_even(rho_full, m), subsample_even(height_full, m)};
}

/** @brief Returns the vote counts m of the shares m / K. A share is the correctly rounded quotient (see
 *  ExperimentResults), so K times the share lies next to its whole number. */
template <class Shares>
auto votes_of(const Shares& shares, double K) {
    return (K * shares).array().round().matrix().eval();
}

/** @brief Returns 2 K - min |votes(j) - votes(k)| over the @p group of j, and 2 K for an empty group: the divisor
 *  that turns a vote count into the deflated share, a whole number in [K, 2 K]. */
double vote_divisor(const ct::VectorXd& votes, double K, Eigen::Index j, const std::vector<Eigen::Index>& group) {
    double nearest = K;
    bool has_mate = false;
    for (const Eigen::Index k : group) {
        if (k == j) { continue; }
        nearest = std::min(nearest, std::abs(votes(j) - votes(k)));
        has_mate = true;
    }
    return has_mate ? 2.0 * K - nearest : 2.0 * K;
}

/** @brief Warns when the ascending merge heights @p heights are tied as a whole. The tree then has one level,
 *  and a selection with its groups can be empty.
 *  @param method The dependency method, as the control spells it.
 *  @param groups What the columns form below rho = 1. */
void warn_of_one_merge_height(const std::vector<double>& heights, double tolerance, const char* method,
                              const char* groups) {
    if (heights.size() < 2 || heights.back() - heights.front() > tolerance) { return; }
    CTREX_WARN("CTRexDASelector: da_method = " << method << ": all " << heights.size()
               << " merges of the column clustering have one height (" << ctrex::utils::text::number(heights.front())
               << "), as on a uniform grid whose neighbors are equally coherent or with proportional columns. "
                  "Below rho = 1 " << groups << ", and the selection can be empty.");
}

/** @brief Coherence from which on two columns are near copies: X and y can then hardly tell which one is active. */
constexpr double near_copy_corr = 0.99;

/** @brief The number of pairs of near copies, and the numbers in X of the first pair. */
struct NearCopies {
    std::size_t num_pairs = 0;
    Eigen::Index first = 0;
    Eigen::Index second = 0;
};

/** @brief Adds the near copies among the columns behind @p dist to @p found.
 *  @param dist Their coherence distances 1 - |rho_jk|.
 *  @param cols Their numbers in X, empty when @p dist holds every column of X. */
void count_near_copies(const ct::MatrixXd& dist, const std::vector<Eigen::Index>& cols, NearCopies& found) {
    const auto number_in_X = [&cols](Eigen::Index c) { return cols.empty() ? c : cols[static_cast<std::size_t>(c)]; };
    for (Eigen::Index k = 1; k < dist.cols(); ++k) {
        for (Eigen::Index j = 0; j < k; ++j) {
            if (dist(j, k) > 1.0 - near_copy_corr) { continue; }
            if (found.num_pairs == 0) {
                found.first = number_in_X(j);
                found.second = number_in_X(k);
            }
            ++found.num_pairs;
        }
    }
}

/** @brief Warns when X holds near copies. */
void warn_of_near_copies(const NearCopies& found) {
    if (found.num_pairs == 0) { return; }
    CTREX_WARN("CTRexDASelector: X holds " << found.num_pairs << (found.num_pairs == 1 ? " pair" : " pairs")
               << " of columns with a coherence of at least " << ctrex::utils::text::number(near_copy_corr)
               << (found.num_pairs == 1 ? " (columns " : " (the first: columns ") << found.first << " and "
               << found.second << ", 0-based). X and y can hardly tell which column of such a pair is active, so the "
                  "selection can name the wrong one and exceed the target FDR, or name none. The usual causes are a "
                  "duplicated column and a steering dictionary whose grid is finer than the array can resolve.");
}

}  // namespace

// ============================================================================
// AR1 window
// ============================================================================

bool is_corr_coef(double corr_coef) noexcept {
    return !fpc::isnan(corr_coef) && corr_coef >= -1.0 && corr_coef <= 1.0;
}


std::size_t ar1_half_width(double corr_coef, double rho_thresh, std::size_t p) {
    if (fpc::isnan(rho_thresh) || rho_thresh < 0.0 || rho_thresh >= 1.0) {
        throw std::invalid_argument(
            "ar1_half_width: rho_thresh must be in [0, 1). Got: " + ctrex::utils::text::number(rho_thresh));
    }
    if (fpc::isnan(corr_coef)) {
        throw std::invalid_argument("ar1_half_width: corr_coef must be a number. Got: NaN");
    }
    const double magnitude = std::abs(corr_coef);

    // Every lag reaches the threshold: the full window.
    if (rho_thresh == 0.0 || magnitude >= 1.0) { return p; }

    // The limit of the formula as the magnitude goes to 0: the minimal window.
    if (magnitude == 0.0) { return std::min<std::size_t>(1, p); }

    // Both logarithms are negative and finite here, so the ratio is positive;
    // it is compared with p as a double before the conversion.
    const double half_width = std::ceil(std::log(rho_thresh) / std::log(magnitude));
    return half_width < static_cast<double>(p) ? static_cast<std::size_t>(half_width) : p;
}

// ============================================================================
// Constructor
// ============================================================================

CTRexDASelector::CTRexDASelector(
    Eigen::Map<ct::MatrixXcd>& X,
    const Eigen::Map<ct::VectorXcd>& y,
    double tFDR,
    CTRexDAControl da_control)
    : CTRexSelector(X, y, tFDR, static_cast<const ctrex_core::CTRexControl&>(da_control),
                    // The checks of this selector run inside the base constructor, before X is touched
                    [&da_control](const ctrex_core::CTRexControl& base, Eigen::Index, Eigen::Index p) {
                        ctrex_core::refuse_foreign_solver(base.solver_type, "CTRexDASelector");
                        resolve_and_validate_da_control(da_control, p);
                    },
                    "CTRexDASelector"),
      da_control_(std::move(da_control)) {}


void CTRexDASelector::resolve_and_validate_da_control(CTRexDAControl& da_control, Eigen::Index p) {
    // Prior groups replace a valid method. A number that is no method is refused beside them as well.
    switch (da_control.da_method) {
        case DAMethod::AR1:
        case DAMethod::BT:
        case DAMethod::NN:
        case DAMethod::PRIOR_GROUPS:
            break;
        default:
            throw std::invalid_argument("CTRexDASelector: da_method must be AR1, BT, NN or PRIOR_GROUPS.");
    }

    // A non-empty prior-group specification forces the PRIOR_GROUPS method.
    if (!da_control.prior_groups.empty()) { da_control.da_method = DAMethod::PRIOR_GROUPS; }

    // BT cuts a hierarchical clustering of the columns.
    if (da_control.da_method == DAMethod::BT && p < 2) {
        throw std::invalid_argument(
            "CTRexDASelector: da_method = BT clusters the columns, which needs at least 2 of them. Got: p = " +
            std::to_string(p));
    }
    // One point of BT and PRIOR_GROUPS is rho = 1. A variable without a neighbor has a share of at most 0.5
    // there, and no voting level lies below 0.5.
    const bool clusters = da_control.da_method == DAMethod::BT || da_control.da_method == DAMethod::PRIOR_GROUPS;
    if (clusters && da_control.hc_grid_length == 1) {
        throw std::invalid_argument(
            std::string("CTRexDASelector: hc_grid_length = 1 leaves da_method = ") +
            (da_control.da_method == DAMethod::BT ? "BT" : "PRIOR_GROUPS") +
            " the one threshold rho = 1, where only proportional columns are neighbors. The votes of every other "
            "variable are halved there, so it can never be selected. " +
            (p < 2 ? "One column alone runs with 0 only." : "Use at least 2, or 0 for min(20, p)."));
    }
    // The full grid of BT and PRIOR_GROUPS has at most p thresholds (merge
    // heights and rho = 1), so a longer grid repeats thresholds; NN shares
    // the bound, which also bounds its memory.
    if ((clusters || da_control.da_method == DAMethod::NN) &&
        da_control.hc_grid_length > static_cast<std::size_t>(p)) {
        throw std::invalid_argument(
            std::string("CTRexDASelector: hc_grid_length must be in [") + (clusters ? "2" : "1") +
            ", p], or 0 for min(20, p). Got: hc_grid_length = " + std::to_string(da_control.hc_grid_length) +
            ", p = " + std::to_string(p));
    }

    const double rho_thresh = da_control.rho_thresh_da;
    if (fpc::isnan(rho_thresh) || rho_thresh < 0.0 || rho_thresh > 1.0) {
        throw std::invalid_argument(
            "CTRexDASelector: rho_thresh_da must be in [0, 1]. Got: " + ctrex::utils::text::number(rho_thresh));
    }
    // AR1: a threshold of 1 gives a window that holds no neighbor.
    if (da_control.da_method == DAMethod::AR1 && rho_thresh >= 1.0) {
        throw std::invalid_argument(
            "CTRexDASelector: rho_thresh_da must be in [0, 1) for da_method = AR1. Got: " +
            ctrex::utils::text::number(rho_thresh));
    }
    if (da_control.da_method == DAMethod::PRIOR_GROUPS) {
        if (da_control.prior_groups.empty()) {
            throw std::invalid_argument(
                "CTRexDASelector: da_method = PRIOR_GROUPS needs prior_groups. The selector sets the method "
                "itself when prior_groups is supplied.");
        }
        for (const auto& level : da_control.prior_groups) {
            if (static_cast<Eigen::Index>(level.size()) != p) {
                throw std::invalid_argument(
                    "CTRexDASelector: every level of prior_groups must have one entry per predictor. Got: " +
                    std::to_string(level.size()) + " entries and " + std::to_string(p) + " predictors.");
            }
            for (const auto label : level) {
                if (label < 0) {
                    throw std::invalid_argument(
                        "CTRexDASelector: the labels of prior_groups must be >= 0. Got: " + std::to_string(label));
                }
            }
        }
    }
    // BT and PRIOR_GROUPS both run hierarchical clustering with this linkage.
    // WARD is deliberately excluded, as in T-Rex+GVS: Ward-D2 merge heights are not
    // correlation distances in [0, 1], so the DA rho grid rho = 1 - height
    // would leave the correlation scale (negative rho levels).
    switch (da_control.hc_linkage) {
        case hac::LinkageMethod::SINGLE:
        case hac::LinkageMethod::COMPLETE:
        case hac::LinkageMethod::AVERAGE:
        case hac::LinkageMethod::WPGMA:
            break;
        default:
            throw std::invalid_argument("CTRexDASelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
    }

    // 0 stands for min(20, p)
    if (da_control.hc_grid_length == 0) {
        da_control.hc_grid_length = std::min<std::size_t>(20, static_cast<std::size_t>(p));
    }
}


// ============================================================================
// Correlation estimator
// ============================================================================

double CTRexDASelector::estimate_ar1_corr() const {
    const Eigen::Index p = X_->cols();
    if (p < 2) { return 0.0; }

    // The modulus is taken before the mean: a phase of a column cancels in the modulus, not in a mean
    // of complex numbers. The working design holds no zero column.
    const ct::VectorXd norms = X_->colwise().norm();
    double sum = 0.0;
    for (Eigen::Index j = 0; j + 1 < p; ++j) {
        sum += std::abs(X_->col(j).dot(X_->col(j + 1))) / (norms(j) * norms(j + 1));
    }
    // Rounding can lift the mean of proportional columns above 1
    return std::min(1.0, sum / static_cast<double>(p - 1));
}


// ============================================================================
// Dependency-structure setup
// ============================================================================

void CTRexDASelector::on_select_begin() {
    if (verbose_) { CTREX_INFO("[CTRex+DA] building dependency structure..."); }
    setup_da();
    if (verbose_) {
        CTREX_INFO("[CTRex+DA] method set up; BT-style = "
                   << (da_setup_.use_bt_style ? "yes" : "no")
                   << ", rho_grid_len = " << da_setup_.rho_grid_len);
    }
}


void CTRexDASelector::setup_da() {
    switch (da_control_.da_method) {
        case DAMethod::AR1:          setup_da_ar1();         break;
        case DAMethod::BT:           setup_da_bt();          break;
        case DAMethod::NN:           setup_da_nn();          break;
        case DAMethod::PRIOR_GROUPS: setup_da_prior_groups(); break;
    }

    if (da_setup_.use_bt_style) {
        // 0-based 75% operating point into the rho grid.
        const auto raw = std::llround(0.75 * static_cast<double>(da_setup_.rho_grid_len)) - 1;
        da_setup_.opt_point_bt = static_cast<std::size_t>(
            std::clamp<long long>(raw, 0,
                static_cast<long long>(da_setup_.rho_grid_len) - 1));
    }
}


bool CTRexDASelector::estimates_corr() const {
    const double supplied = da_control_.corr_coef;
    if (supplied == ctrex_core::AUTO_ESTIMATE_CORRELATION) { return true; }
    if (is_corr_coef(supplied)) { return false; }
    CTREX_WARN("CTRexDASelector: corr_coef = " << ctrex::utils::text::number(supplied)
               << " is not a correlation coefficient in [-1, 1], so the coefficient is "
                  "estimated from the data. Set corr_coef = -2 to request the estimate.");
    return true;
}


void CTRexDASelector::setup_da_ar1() {
    da_setup_.use_bt_style = false;
    // The coefficient keeps its sign as supplied; the window uses its magnitude.
    da_setup_.corr_coef_used = estimates_corr() ? estimate_ar1_corr() : da_control_.corr_coef;
    da_setup_.kap = ar1_half_width(da_setup_.corr_coef_used, da_control_.rho_thresh_da, static_cast<std::size_t>(p_));
}


void CTRexDASelector::setup_da_bt() {
    da_setup_.use_bt_style = true;

    // Coherence clustering of the columns of the working design, which the solvers see
    const ct::MatrixXd dist = corr_distance_matrix();
    NearCopies near_copies;
    count_near_copies(dist, {}, near_copies);
    warn_of_near_copies(near_copies);
    const std::vector<hac::MergeStep> merges =
        hac::agglomerative_cluster(dist, da_control_.hc_linkage, corr_tie_tolerance);

    // Merge heights are ascending: p - 1 merges and the rho = 1 anchor give p
    // points. Each point is cut at its merge height, so it keeps its merge.
    std::vector<double> heights;
    heights.reserve(merges.size());
    for (const auto& step : merges) { heights.push_back(step.distance); }
    warn_of_one_merge_height(heights, corr_tie_tolerance, "BT", "all columns form one group");
    const MergeHeightGrid grid = merge_height_grid(heights, da_control_.hc_grid_length);

    da_setup_.rho_grid =
        Eigen::Map<const ct::VectorXd>(grid.rho.data(), static_cast<Eigen::Index>(grid.rho.size()));
    da_setup_.rho_grid_len = grid.rho.size();

    da_setup_.gr_j_list.assign(static_cast<std::size_t>(p_),
                               std::vector<std::vector<Eigen::Index>>(da_setup_.rho_grid_len));
    for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
        const std::vector<int> labels =
            hac::cut_tree_by_height(merges, p_, grid.height[r], corr_tie_tolerance);
        for (Eigen::Index j = 0; j < p_; ++j) {
            auto& group = da_setup_.gr_j_list[static_cast<std::size_t>(j)][r];
            for (Eigen::Index k = 0; k < p_; ++k) {
                if (k != j && labels[static_cast<std::size_t>(k)] ==
                              labels[static_cast<std::size_t>(j)]) {
                    group.push_back(k);
                }
            }
        }
    }
}


void CTRexDASelector::setup_da_nn() {
    da_setup_.use_bt_style = true;

    const std::size_t grid_len = da_control_.hc_grid_length;
    da_setup_.rho_grid.resize(static_cast<Eigen::Index>(grid_len));
    for (std::size_t r = 0; r < grid_len; ++r) {
        da_setup_.rho_grid(static_cast<Eigen::Index>(r)) = (grid_len == 1)
            ? 0.0
            : static_cast<double>(r) / static_cast<double>(grid_len - 1);
    }
    da_setup_.rho_grid_len = grid_len;

    // Neighbors by the coherence of the columns of the working design, as BT and PRIOR_GROUPS cluster:
    // |rho_jk| = 1 - d_jk is the one of the centered columns under CTRexControl::center. A coherence within
    // the tie tolerance of a threshold reaches it.
    const ct::MatrixXd dist = corr_distance_matrix();
    NearCopies near_copies;
    count_near_copies(dist, {}, near_copies);
    warn_of_near_copies(near_copies);
    da_setup_.gr_j_list.assign(static_cast<std::size_t>(p_),
                               std::vector<std::vector<Eigen::Index>>(da_setup_.rho_grid_len));

    // Team of the neighbor scan: the inner budget of the selector, or 1 below the work threshold (p * p
    // entries of the distance matrix)
    [[maybe_unused]] const int nt = ctrex::utils::openmp::threads_for(
        ctrex_control_.max_inner_threads, static_cast<double>(p_) * static_cast<double>(p_));

    #pragma omp parallel for schedule(dynamic) num_threads(nt) if (nt > 1)
    for (Eigen::Index j = 0; j < p_; ++j) {
        ctrex::utils::openmp::team_probe::record();
        for (Eigen::Index k = 0; k < p_; ++k) {
            if (k == j) { continue; }
            const double abs_corr = 1.0 - dist(j, k);
            for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
                if (da_setup_.rho_grid(static_cast<Eigen::Index>(r)) - corr_tie_tolerance <= abs_corr) {
                    da_setup_.gr_j_list[static_cast<std::size_t>(j)][r].push_back(k);
                } else {
                    break;  // rho grid ascending
                }
            }
        }
    }
}


// The prior groups are merge CONSTRAINTS on the dependency structure, not
// deflation neighborhoods. The nearest-partner penalty Psi (Definition 1 of
// the T-Rex+DA paper) assumes tight neighborhoods in which the closest-Phi
// member is a genuine shadow; inside a large user group nearly every variable
// has SOME member with an almost identical Phi, so delta -> 2 uniformly and
// the shadow/active ranking is left invariant. Sub-clustering within each
// group restores the deflation's operating assumptions: HAC on the
// correlation distance runs per group (merges across group boundaries are
// structurally impossible), and the rho grid spans from whole-group
// neighborhoods (coarsest cut) down to the conservative rho = 1 singleton
// anchor, exactly like DA-BT. (Port of TRexDASelector::setup_da_prior_groups.)

void CTRexDASelector::setup_da_prior_groups() {
    da_setup_.use_bt_style = true;
    const auto p = p_;
    const auto& levels = da_control_.prior_groups;

    // 1. Constraint partition: finest common refinement of all levels. Two
    //    variables share a constraint group iff they share a label on EVERY
    //    level; composite keys are mapped to consecutive ids.
    std::vector<std::vector<Eigen::Index>> constraint_groups;
    {
        std::map<std::vector<Eigen::Index>, std::size_t> ids;
        std::vector<Eigen::Index> key(levels.size());
        for (Eigen::Index j = 0; j < p; ++j) {
            for (std::size_t l = 0; l < levels.size(); ++l) {
                key[l] = levels[l][static_cast<std::size_t>(j)];
            }
            const auto it = ids.try_emplace(key, ids.size()).first;
            if (it->second == constraint_groups.size()) {
                constraint_groups.emplace_back();
            }
            constraint_groups[it->second].push_back(j);
        }
    }
    const std::size_t num_groups = constraint_groups.size();

    // 2. Constrained HAC: one dendrogram per constraint group (>= 2 members);
    //    pool the merge heights for the global rho grid.
    std::vector<std::vector<hac::MergeStep>> merges(num_groups);
    std::vector<double> pooled_heights;
    pooled_heights.reserve(static_cast<std::size_t>(p));
    NearCopies near_copies;
    for (std::size_t g = 0; g < num_groups; ++g) {
        if (constraint_groups[g].size() < 2) { continue; }
        // The coherence of a pair depends on its two columns alone, so clustering the subset is exact
        const ct::MatrixXd dist = corr_distance_matrix(constraint_groups[g]);
        count_near_copies(dist, constraint_groups[g], near_copies);
        merges[g] = hac::agglomerative_cluster(dist, da_control_.hc_linkage, corr_tie_tolerance);
        for (const auto& m : merges[g]) {
            pooled_heights.push_back(m.distance);
        }
    }
    warn_of_near_copies(near_copies);
    std::sort(pooled_heights.begin(), pooled_heights.end());
    if (pooled_heights.empty()) {
        CTREX_WARN("CTRexDASelector: da_method = PRIOR_GROUPS: no group of prior_groups holds two columns"
                   << (levels.size() > 1 ? " that share their label on every level" : "")
                   << ". The one threshold is rho = 1, where no variable has a neighbor and the votes of each are "
                      "halved, so nothing is selected.");
    }
    warn_of_one_merge_height(pooled_heights, corr_tie_tolerance, "PRIOR_GROUPS",
                             "every prior group stays whole");

    // 3. Global rho grid from the pooled heights: rho = 1 - height in
    //    ascending-rho order, terminated by the rho = 1 anchor, where the
    //    neighborhoods are empty apart from proportional columns and the
    //    paper's conservative Psi = 1/2 penalty applies. Subsampled like DA-BT.
    const MergeHeightGrid grid = merge_height_grid(pooled_heights, da_control_.hc_grid_length);
    da_setup_.rho_grid =
        Eigen::Map<const ct::VectorXd>(grid.rho.data(), static_cast<Eigen::Index>(grid.rho.size()));
    da_setup_.rho_grid_len = grid.rho.size();

    // 4. Per-rho neighborhoods: cut each group's dendrogram at the merge
    //    height of the grid point and record the resulting tight clusters
    //    (local -> global indices).
    da_setup_.gr_j_list.assign(static_cast<std::size_t>(p),
                               std::vector<std::vector<Eigen::Index>>(da_setup_.rho_grid_len));
    for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
        const double cut_height = grid.height[r];
        for (std::size_t g = 0; g < num_groups; ++g) {
            const auto& members = constraint_groups[g];
            const auto m = static_cast<Eigen::Index>(members.size());
            if (m < 2) { continue; }
            const std::vector<int> labels =
                hac::cut_tree_by_height(merges[g], m, cut_height, corr_tie_tolerance);
            const auto clusters = hac::group_indices_by_label(labels);
            for (const auto& cluster : clusters) {
                if (cluster.size() < 2) { continue; }
                for (const auto local_j : cluster) {
                    auto& mates = da_setup_.gr_j_list[static_cast<std::size_t>(
                        members[static_cast<std::size_t>(local_j)])][r];
                    for (const auto local_k : cluster) {
                        if (local_k != local_j) {
                            mates.push_back(
                                members[static_cast<std::size_t>(local_k)]);
                        }
                    }
                }
            }
        }
    }

    if (verbose_) {
        CTREX_INFO("[CTRex+DA] PRIOR_GROUPS constrained sub-clustering: "
                   << num_groups << " constraint groups, grid length = "
                   << da_setup_.rho_grid_len << ", rho_grid in ["
                   << grid.rho.front() << ", " << grid.rho.back() << "]");
    }
}


// ============================================================================
// Deflation + evaluation
// ============================================================================

void CTRexDASelector::da_correct(ct::MatrixXd& phi_T_mat,
                                  ct::VectorXd& Phi,
                                  double experiments) const {
    const auto width = static_cast<Eigen::Index>(da_setup_.kap);
    const ct::VectorXd votes = votes_of(Phi, experiments);
    const ct::MatrixXd vote_history = votes_of(phi_T_mat, experiments);

    // One penalty per variable, from the votes of the last step. It divides
    // every step of the history, so the deflated increments keep the sign of
    // the undeflated ones. A penalty per step makes the history non-monotone
    // and the FDP estimate too small.
    std::vector<Eigen::Index> window;
    for (Eigen::Index j = 0; j < p_; ++j) {
        const Eigen::Index first = std::max<Eigen::Index>(0, j - width);
        const Eigen::Index last = std::min<Eigen::Index>(p_ - 1, j + width);
        window.resize(static_cast<std::size_t>(last - first + 1));
        std::iota(window.begin(), window.end(), first);
        const double divisor = vote_divisor(votes, experiments, j, window);
        phi_T_mat.row(j) = vote_history.row(j) / divisor;
        Phi(j) = votes(j) / divisor;
    }
}


ct::MatrixXd CTRexDASelector::deflate_rho_level(const ct::MatrixXd& vote_history, double experiments,
                                                std::size_t level) const {
    const ct::VectorXd votes = vote_history.col(vote_history.cols() - 1);
    ct::MatrixXd deflated = vote_history;
    for (Eigen::Index j = 0; j < p_; ++j) {
        const auto& group = da_setup_.gr_j_list[static_cast<std::size_t>(j)][level];
        deflated.row(j) /= vote_divisor(votes, experiments, j, group);
    }
    return deflated;
}


ctrex_core::StepView CTRexDASelector::evaluate_step(
    const er::ExperimentResults& exp_results,
    Eigen::Index T_stop,
    Eigen::Index num_dummies,
    const ct::VectorXd& voting_grid) {

    ctrex_core::StepView view;
    const auto K = static_cast<double>(ctrex_control_.K);

    if (!da_setup_.use_bt_style) {
        ct::MatrixXd phi = exp_results.phi_T_mat;
        ct::VectorXd Phi = exp_results.Phi;
        da_correct(phi, Phi, K);
        view.Phi = Phi;
        view.Phi_prime = fdp::compute_Phi_prime(p_, T_stop, num_dummies, phi, Phi);
        view.FDP_hat = fdp::compute_FDP_hat(voting_grid, Phi, view.Phi_prime);
        return view;
    }

    // ---- BT-style: build per-rho deflated arrays ---------------------------
    const Eigen::Index R = static_cast<Eigen::Index>(da_setup_.rho_grid_len);
    const ct::MatrixXd vote_history = votes_of(exp_results.phi_T_mat, K);  // p x T_stop

    ct::MatrixXd Phi_bt(p_, R);
    std::vector<ct::MatrixXd> phi_T_arr(static_cast<std::size_t>(R));
    for (Eigen::Index r = 0; r < R; ++r) {
        ct::MatrixXd deflated = deflate_rho_level(vote_history, K, static_cast<std::size_t>(r));  // p x T_stop
        Phi_bt.col(r) = deflated.col(T_stop - 1);
        phi_T_arr[static_cast<std::size_t>(r)] = std::move(deflated);
    }

    // Per-rho Phi_prime and FDP_hat.
    Phi_bt_last_ = Phi_bt;
    ct::MatrixXd Phi_prime_bt(p_, R);
    FDP_hat_bt_last_.resize(voting_grid.size(), R);
    for (Eigen::Index r = 0; r < R; ++r) {
        const ct::VectorXd pp = fdp::compute_Phi_prime(
            p_, T_stop, num_dummies,
            phi_T_arr[static_cast<std::size_t>(r)], Phi_bt.col(r));
        Phi_prime_bt.col(r) = pp;
        FDP_hat_bt_last_.col(r) = fdp::compute_FDP_hat(voting_grid, Phi_bt.col(r), pp);
    }

    // Canonical channel = the 75% rho operating point.
    const Eigen::Index opt = static_cast<Eigen::Index>(da_setup_.opt_point_bt);
    view.Phi = Phi_bt.col(opt);
    view.Phi_prime = Phi_prime_bt.col(opt);
    view.FDP_hat = FDP_hat_bt_last_.col(opt);
    return view;
}


// ============================================================================
// Accumulators
// ============================================================================

void CTRexDASelector::init_T_accumulators(const ctrex_core::StepView& view) {
    if (!da_setup_.use_bt_style) { return; }
    const Eigen::Index v_len = view.FDP_hat.size();
    const std::size_t R = da_setup_.rho_grid_len;

    phi_acc_bt_.assign(R, ct::MatrixXd(1, p_));
    fdp_acc_bt_.assign(R, ct::MatrixXd(1, v_len));
    for (std::size_t r = 0; r < R; ++r) {
        phi_acc_bt_[r].row(0) =
            Phi_bt_last_.col(static_cast<Eigen::Index>(r)).transpose();
        fdp_acc_bt_[r].row(0) =
            FDP_hat_bt_last_.col(static_cast<Eigen::Index>(r)).transpose();
    }
}


void CTRexDASelector::append_T_row(const ctrex_core::StepView& /*view*/) {
    if (!da_setup_.use_bt_style) { return; }
    for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
        auto& phi = phi_acc_bt_[r];
        phi.conservativeResize(phi.rows() + 1, Eigen::NoChange);
        phi.row(phi.rows() - 1) =
            Phi_bt_last_.col(static_cast<Eigen::Index>(r)).transpose();

        auto& fdp = fdp_acc_bt_[r];
        fdp.conservativeResize(fdp.rows() + 1, Eigen::NoChange);
        fdp.row(fdp.rows() - 1) =
            FDP_hat_bt_last_.col(static_cast<Eigen::Index>(r)).transpose();
    }
}


// ============================================================================
// BT-style 3-D selection
// ============================================================================

CTRexDASelector::BTSelection CTRexDASelector::select_variables_bt(
    const ct::VectorXd& voting_grid, Eigen::Index T_stop) const {

    const Eigen::Index v_len = voting_grid.size();
    const Eigen::Index R = static_cast<Eigen::Index>(da_setup_.rho_grid_len);
    const Eigen::Index total_rows = phi_acc_bt_.empty()
        ? 0 : phi_acc_bt_[0].rows();
    const Eigen::Index T_rows = (T_stop > 1)
        ? std::max<Eigen::Index>(total_rows - 1, 1)
        : total_rows;

    BTSelection out;
    out.R_array_bt.assign(static_cast<std::size_t>(R), ct::MatrixXd(T_rows, v_len));

    // R_array_bt[r](tt, vv) = number of variables with Phi > V at each cell.
    for (Eigen::Index r = 0; r < R; ++r) {
        const auto& phi = phi_acc_bt_[static_cast<std::size_t>(r)];
        auto& Rmat = out.R_array_bt[static_cast<std::size_t>(r)];
        for (Eigen::Index tt = 0; tt < T_rows; ++tt) {
            for (Eigen::Index vv = 0; vv < v_len; ++vv) {
                Rmat(tt, vv) = static_cast<double>(
                    (phi.row(tt).array() > voting_grid(vv)).count());
            }
        }
    }

    // The largest count among the FEASIBLE cells (estimated FDP <= tFDR);
    // `>=` in the order voting level, rho, T hands a tie to the last such
    // cell: the highest voting level, then the highest rho, then the latest
    // T. A finite sentinel and a flag instead of -infinity, as in
    // fdp::selected_variables (the library uses no infinities as sentinels).
    double val_max = -1.0;
    bool any_feasible = false;
    Eigen::Index best_vv = 0, best_r = 0, best_tt = 0;
    for (Eigen::Index vv = 0; vv < v_len; ++vv) {
        for (Eigen::Index r = 0; r < R; ++r) {
            const auto& fdp = fdp_acc_bt_[static_cast<std::size_t>(r)];
            const auto& Rmat = out.R_array_bt[static_cast<std::size_t>(r)];
            for (Eigen::Index tt = 0; tt < T_rows; ++tt) {
                if (fdp(tt, vv) <= tFDR_ && Rmat(tt, vv) >= val_max) {
                    val_max = Rmat(tt, vv);
                    best_vv = vv; best_r = r; best_tt = tt;
                    any_feasible = true;
                }
            }
        }
    }

    out.selected_var = ct::VectorXi::Zero(p_);
    if (!any_feasible) {
        // No feasible cell: an empty selection at the voting threshold 1, as
        // in the core selection, and no threshold of the grid.
        out.v_thresh = 1.0;
        out.rho_thresh = NO_RHO_THRESH;
        return out;
    }

    out.v_thresh = voting_grid(best_vv);
    out.v_index = best_vv;
    out.rho_thresh = da_setup_.rho_grid(best_r);
    const auto& phi_win = phi_acc_bt_[static_cast<std::size_t>(best_r)];
    for (Eigen::Index j = 0; j < p_; ++j) {
        if (phi_win(best_tt, j) > out.v_thresh) { out.selected_var(j) = 1; }
    }
    out.rho_index = best_r;
    out.T_star = static_cast<std::size_t>(best_tt) + 1;
    return out;
}


// ============================================================================
// Finalization
// ============================================================================

void CTRexDASelector::run_FDP_hat_jackknife(ctrex_core::CTRexResult& result, Eigen::Index v_index) {
    if (da_setup_.use_bt_style) { return; }
    const auto deflated = [this](const ct::MatrixXd& votes, double experiments) -> ct::MatrixXd {
        ct::MatrixXd phi = votes / experiments;
        ct::VectorXd Phi = phi.col(phi.cols() - 1);
        da_correct(phi, Phi, experiments);
        return phi;
    };
    jackknife_selected_cell(result, v_index, result.Phi_mat, deflated);
}


void CTRexDASelector::finalize_selection_result(ctrex_core::CTRexResult& result) {
    if (da_setup_.use_bt_style) {
        const BTSelection sel = select_variables_bt(
            result.voting_grid, static_cast<Eigen::Index>(result.T_stop));

        result.selected_var = sel.selected_var;
        result.selected_indices = ctrex_core::selected_indices_of(sel.selected_var);
        result.v_thresh = sel.v_thresh;
        result.T_star = sel.T_star;
        const std::size_t win = (sel.rho_index >= 0)
            ? static_cast<std::size_t>(sel.rho_index)
            : da_setup_.opt_point_bt;
        result.R_mat = sel.R_array_bt[win];
        jackknife_selected_cell(result, sel.v_index, phi_acc_bt_[win],
                                [this, win](const ct::MatrixXd& votes, double experiments) {
                                    return deflate_rho_level(votes, experiments, win);
                                });

        da_result_.rho_thresh = sel.rho_thresh;
        da_result_.R_array_bt = sel.R_array_bt;

        // Snapshot the per-rho occurrence / FDP arrays used in the selection.
        const Eigen::Index T_rows = sel.R_array_bt.empty()
            ? 0 : sel.R_array_bt[0].rows();
        da_result_.Phi_array_bt.assign(da_setup_.rho_grid_len, ct::MatrixXd());
        da_result_.FDP_hat_array_bt.assign(da_setup_.rho_grid_len, ct::MatrixXd());
        for (std::size_t r = 0; r < da_setup_.rho_grid_len; ++r) {
            da_result_.Phi_array_bt[r] = phi_acc_bt_[r].topRows(T_rows);
            da_result_.FDP_hat_array_bt[r] = fdp_acc_bt_[r].topRows(T_rows);
        }
    } else {
        // AR1 has no grid, so no cell of it is selected
        da_result_.rho_thresh = NO_RHO_THRESH;
        da_result_.Phi_array_bt.clear();
        da_result_.FDP_hat_array_bt.clear();
        da_result_.R_array_bt.clear();
    }

    // Widen the (now finalized) base result into the DA result.
    static_cast<ctrex_core::CTRexResult&>(da_result_) = result;
    da_result_.rho_grid = da_setup_.rho_grid;
    da_result_.da_method_used = da_control_.da_method;
    da_result_.corr_coef_used = da_setup_.corr_coef_used;
}

// ============================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_da */
