// ============================================================================
// ctrex.cpp
// ============================================================================
/**
 * @file ctrex.cpp
 *
 * @brief Implementation (.cpp) file for the Complex T-Rex selector.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp_jackknife.hpp>

// ml_methods includes
#include <cml_methods/stats/complex_moments.hpp>

// utils includes
#include <cutils/buffer_registry.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/types/ctrex_types.hpp>

// ============================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_core
namespace ctrex::ctrex_selector_methods::ad::ctrex_core {

// ============================================================================

// Namespace aliases
namespace er = ctrex::ctrex_selector_methods::ad::utils::experiment_runner;
namespace fj = ctrex::ctrex_selector_methods::ad::utils::fdp_jackknife;
namespace fdp = ctrex::ctrex_selector_methods::ad::utils::fdp;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;
namespace fpc = ctrex::utils::fp_classify;

// ============================================================================

// ---------------------------------------------------------------------------
// Claim on X
// ---------------------------------------------------------------------------

// A selector normalizes X in place at construction and gives it back when select() ends, at restore() or at
// destruction. A second writer on the same bytes would corrupt both, so the selector claims the byte range
// of X in the registry that it shares with the solvers (cutils/buffer_registry.hpp).
namespace {

namespace bufreg = ctrex::utils::buffer_registry;

/** @brief Claims the bytes of X for the selector, or throws std::logic_error if a live writer holds any. */
void claim_buffer_or_throw(const void* ptr, std::size_t bytes, const std::string& owner) {
    bufreg::claim_or_throw(ptr, bytes,
        owner + ": the input matrix X is already held by another live CT-Rex selector or CT-solver, which "
        "preprocesses X in place, also through a view that shares its memory. Constructing a second one on "
        "the same matrix would corrupt both. Give each its own copy of X, restore() the holder first, or "
        "run them one at a time (construct, select, and let each go out of scope before creating the next).");
}

/** @brief Releases the claim of a selector on X. */
void release_buffer(const void* ptr) noexcept { bufreg::release(ptr); }

/** @brief Returns the lower median of the values (at least one). */
double lower_median(ct::VectorXd values) {
    const Eigen::Index middle = (values.size() - 1) / 2;
    std::nth_element(values.data(), values.data() + middle, values.data() + values.size());
    return values(middle);
}

/** @brief Returns a number as text with three significant digits. */
std::string three_digits(double value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(3) << value;
    return out.str();
}

/** @brief Returns the warning about columns that look like the rounding residue of a constant one, empty when there
 *  is none. Under centering a constant column keeps at most dn::constant_column_ratio of its norm (validate_X()).
 *  Here the norm it had is not known, and the upper median of the norms stands for it.
 *  @param norms The norms of the columns of X, or a common multiple of them. */
std::string residue_warning(const ct::VectorXd& norms) {
    const Eigen::Index middle = norms.size() / 2;
    ct::VectorXd ordered = norms;
    std::nth_element(ordered.data(), ordered.data() + middle, ordered.data() + ordered.size());
    const double bound = dn::constant_column_ratio * ordered(middle);

    Eigen::Index count = 0, first = -1;
    for (Eigen::Index j = 0; j < norms.size(); ++j) {
        if (norms(j) > bound) { continue; }
        if (first < 0) { first = j; }
        ++count;
    }
    if (count == 0) { return {}; }
    return "center = false, and " + std::to_string(count) + " of " + std::to_string(norms.size()) +
           " columns of X have a norm of at most 2^-26 times the median norm (the first: column " +
           std::to_string(first) + ", 0-based). Such a column looks like a constant one that was centered before, or "
           "it stands in units that are much smaller, which needs nothing under L2 and ZSCORE. The rounding residue of "
           "a constant column runs as a column of the design, and with an offset in y the selection can then exceed "
           "the target FDR or lose the power. Drop such a residue, or set center = true and pass X and y as they were "
           "before the centering.";
}

/** @brief Returns the warning about the column means of X under center = false, empty when none is due. A
 *  constant column models an offset by itself and is judged by neither warning.
 *  @param X The working design.
 *  @param means Its relative column means (dn::relative_column_means()). */
std::string column_mean_warning(const Eigen::Ref<const ct::MatrixXcd>& X, const ct::VectorXcd& means) {
    const double constant_level = dn::constant_mean_level_ratio * std::sqrt(static_cast<double>(X.rows()));
    std::vector<Eigen::Index> judged;
    for (Eigen::Index j = 0; j < means.size(); ++j) {
        if (std::abs(means(j)) < constant_level) { judged.push_back(j); }
    }
    if (judged.empty()) { return {}; }
    const auto q = static_cast<Eigen::Index>(judged.size());
    ct::VectorXd levels(q);
    ct::Scalar sum_of_means(0.0, 0.0);
    Eigen::Index centered = 0, first = -1;
    for (Eigen::Index k = 0; k < q; ++k) {
        const ct::Scalar mean = means(judged[static_cast<std::size_t>(k)]);
        levels(k) = std::abs(mean);
        sum_of_means += mean;
        if (levels(k) <= dn::centered_mean_level) { ++centered; }
        else if (first < 0) { first = judged[static_cast<std::size_t>(k)]; }
    }

    // Columns with a mean beside a majority of centered ones
    if (first >= 0 && 2 * centered > q) {
        return "center = false, and the columns of X are centered only in part: " + std::to_string(centered) +
               " are and " + std::to_string(q - centered) + " are not (the first: column " + std::to_string(first) +
               ", 0-based). In a dictionary whose atoms have such means by construction, nothing is to be done. "
               "In data that were centered in part, a constant offset in y can exceed the target FDR or lose "
               "the power: center the other columns as well, or set center = true if the model has an intercept.";
    }

    const double typical = lower_median(levels);
    const double common = std::abs(sum_of_means) / static_cast<double>(q);
    const double common_bound = std::max(dn::common_mean_level_thresh,
                                         dn::common_mean_level_sigmas / std::sqrt(static_cast<double>(q)));
    // A common mean makes the average of the scaled columns nearly constant. A factor that the columns
    // share gives the same average of the means, and leaves that column random.
    bool common_mean = false;
    if (common > common_bound) {
        ct::VectorXcd average = ct::VectorXcd::Zero(X.rows());
        for (const Eigen::Index j : judged) { average += X.col(j) / X.col(j).norm(); }
        common_mean = std::abs(average.sum()) > dn::average_column_level_thresh * average.norm();
    }
    if (typical > dn::typical_mean_level_thresh || common_mean) {
        return "center = false, and the columns of X carry a mean. Relative to the mean of a random column, the "
               "typical column has " + three_digits(typical) + " (warning above " +
               three_digits(dn::typical_mean_level_thresh) + ") and the average over the columns is " +
               three_digits(common) + " (warning above " + three_digits(common_bound) + "). Such columns "
               "correlate with each other through their mean, and the selection can exceed the target FDR. "
               "Set center = true if the model has an intercept.";
    }
    return {};
}

} // namespace

// ============================================================================
// Checks of the control that a derived selector shares
// ============================================================================

void refuse_foreign_solver(disp::CTSolverType solver_type, const char* selector) {
    const bool grouped = solver_type == disp::CTSolverType::CTIENET || solver_type == disp::CTSolverType::CTIENET_AUG;
    if (!grouped) { return; }
    throw std::invalid_argument(
        std::string(selector) + ": solver_type = " +
        (solver_type == disp::CTSolverType::CTIENET ? "CTIENET" : "CTIENET_AUG") +
        " needs a group assignment. Use CTRexGVSSelector with gvs_type = IEN.");
}

// ============================================================================
// Constructor
// ============================================================================

CTRexSelector::CTRexSelector(
    Eigen::Map<ct::MatrixXcd>& X,
    const Eigen::Map<ct::VectorXcd>& y,
    double tFDR,
    CTRexControl ctrex_control
    )
    : CTRexSelector(X, y, tFDR, std::move(ctrex_control),
                    [](const CTRexControl& control, Eigen::Index, Eigen::Index) {
                        refuse_foreign_solver(control.solver_type, "CTRexSelector");
                    },
                    "CTRexSelector") {}


CTRexSelector::CTRexSelector(
    Eigen::Map<ct::MatrixXcd>& X,
    const Eigen::Map<ct::VectorXcd>& y,
    double tFDR,
    CTRexControl ctrex_control,
    const DerivedCheck& derived_check,
    const char* selector
    )
    : X_(&X), n_(X.rows()), p_(X.cols()), tFDR_(tFDR),
      ctrex_control_(std::move(ctrex_control)), verbose_(ctrex_control_.verbose),
      selector_name_(selector) {

    // Input checks before anything is written: sizes, a finite y (the finite
    // X and its dead columns are checked by normalize_X's first pass).
    if (X.rows() == 0 || X.cols() == 0) {
        throw std::invalid_argument(
            selector_name_ + ": X must have at least one row and one column. Got: " +
            std::to_string(X.rows()) + " x " + std::to_string(X.cols()) + ".");
    }
    if (X.rows() != y.size()) {
        throw std::invalid_argument(
            selector_name_ + ": y must have one entry per row of X. Got: " +
            std::to_string(y.size()) + " entries and " + std::to_string(X.rows()) + " rows.");
    }
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        if (!fpc::isfinite(y(i))) {
            throw std::invalid_argument(
                selector_name_ + ": y(" + std::to_string(i) +
                ") is not finite (NaN or Inf in the real or imaginary part; 0-based index).");
        }
    }
    if (fpc::isnan(tFDR_) || tFDR_ < 0.0 || tFDR_ > 1.0) {
        throw std::invalid_argument(
            selector_name_ + ": tFDR must be in [0, 1]. Got: " + ctrex::utils::text::number(tFDR_));
    }
    if (ctrex_control_.K < 2) {
        throw std::invalid_argument(
            selector_name_ + ": K must be >= 2. Got: " + std::to_string(ctrex_control_.K));
    }
    // The experiment loop counts in an int; the bound also refuses a negative value that wrapped
    if (ctrex_control_.K > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            selector_name_ + ": K must be <= 2147483647. Got: " + std::to_string(ctrex_control_.K));
    }
    if (ctrex_control_.max_dummy_multiplier == 0) {
        throw std::invalid_argument(selector_name_ + ": max_dummy_multiplier must be >= 1. Got: 0");
    }
    // max_dummy_multiplier * p columns must be countable; refuses a negative value that wrapped as well
    const auto max_columns = static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max());
    if (ctrex_control_.max_dummy_multiplier > max_columns / static_cast<std::size_t>(p_)) {
        throw std::invalid_argument(
            selector_name_ + ": max_dummy_multiplier * p must be <= " + std::to_string(max_columns) +
            ". Got: max_dummy_multiplier = " + std::to_string(ctrex_control_.max_dummy_multiplier) +
            ", p = " + std::to_string(p_));
    }
    for (const auto& [threads, name] : {std::pair{ctrex_control_.max_outer_threads, "max_outer_threads"},
                                        std::pair{ctrex_control_.max_inner_threads, "max_inner_threads"}}) {
        if (threads < 1) {
            throw std::invalid_argument(
                selector_name_ + ": " + name + " must be >= 1. Got: " + std::to_string(threads));
        }
    }
    // The K-loop has no use for more threads than experiments (K fits an int, checked above)
    ctrex_control_.max_outer_threads =
        std::min(ctrex_control_.max_outer_threads, static_cast<int>(ctrex_control_.K));
    if (fpc::isnan(ctrex_control_.opt_thresh) || ctrex_control_.opt_thresh < 0.0 ||
        ctrex_control_.opt_thresh > 1.0) {
        throw std::invalid_argument(
            selector_name_ + ": opt_thresh must be in [0, 1]. Got: " +
            ctrex::utils::text::number(ctrex_control_.opt_thresh));
    }
    if (ctrex_control_.tloop_max_stagnant_steps == 0) {
        throw std::invalid_argument(selector_name_ + ": tloop_max_stagnant_steps must be >= 1. Got: 0");
    }
    const double solver_lambda2 = ctrex_control_.solver_params.lambda2;
    if (fpc::isnan(solver_lambda2) || solver_lambda2 < 0.0) {
        throw std::invalid_argument(
            selector_name_ + ": solver_params.lambda2 must be >= 0. Got: " +
            ctrex::utils::text::number(solver_lambda2));
    }
    if (!fpc::isfinite(solver_lambda2)) {
        throw std::invalid_argument(
            selector_name_ + ": solver_params.lambda2 must be finite. Got: " +
            ctrex::utils::text::number(solver_lambda2));
    }
    if (!fpc::isfinite(solver_lambda2 * dn::scaled_squared_norm(ctrex_control_.scaling_mode, n_))) {
        throw std::invalid_argument(
            selector_name_ + ": solver_params.lambda2 must be finite, also times n - 1 under ZSCORE. Got: " +
            ctrex::utils::text::number(solver_lambda2));
    }
    const double solver_tol = ctrex_control_.solver_params.tol;
    if (!fpc::isfinite(solver_tol) || solver_tol <= 0.0) {
        throw std::invalid_argument(
            selector_name_ + ": solver_params.tol must be positive and finite. Got: " +
            ctrex::utils::text::number(solver_tol));
    }

    // The checks of a derived selector, behind those of the base and before X is touched. They refuse a
    // solver that does not run, so it never decides the stagnation stop below.
    if (derived_check) { derived_check(ctrex_control_, n_, p_); }

    // The tie band of the solver parameters. This check stands behind the ones of T-Rex+GVS, which does not
    // read the two fields and refuses every value but the default with a text of its own.
    const double tie_alpha = ctrex_control_.solver_params.exch_tie_alpha;
    if (!fpc::isfinite(tie_alpha) || tie_alpha < 0.0) {
        throw std::invalid_argument(
            selector_name_ + ": solver_params.exch_tie_alpha must be >= 0 and finite. Got: " +
            ctrex::utils::text::number(tie_alpha));
    }
    const double tie_floor = ctrex_control_.solver_params.exch_tie_floor;
    if (fpc::isnan(tie_floor) || tie_floor < 0.0 || tie_floor >= 1.0) {
        throw std::invalid_argument(
            selector_name_ + ": solver_params.exch_tie_floor must be in [0, 1). Got: " +
            ctrex::utils::text::number(tie_floor));
    }

    // The default of the stagnation stop is on for CT-OMP, which goes on to admit noise variables, and off for the
    // path solvers
    if (!ctrex_control_.tloop_stagnation_stop.has_value()) {
        ctrex_control_.tloop_stagnation_stop = is_greedy_solver(ctrex_control_.solver_type);
    } else if (!ctrex_control_.tloop_stagnation_stop.value() &&
               is_greedy_solver(ctrex_control_.solver_type)) {
        CTREX_WARN(selector_name_ << ": tloop_stagnation_stop is disabled for a greedy solver. Greedy solvers "
                   "tend to run into a noise trap and select until all allowed dummies are selected. "
                   "Convergence without stagnation detection is not guaranteed. Consider re-enabling it.");
    }

    // A path solver on this many fixed dummies meets few of them per step, so the T-loop runs deep without the
    // stagnation stop, and there the estimated FDP falls below the realized one (numbers at LLoopStrategy)
    constexpr std::size_t deep_t_loop_multiplier = 10;
    if (ctrex_control_.lloop_strategy == LLoopStrategy::SKIPL &&
        ctrex_control_.max_dummy_multiplier >= deep_t_loop_multiplier &&
        !ctrex_control_.tloop_stagnation_stop.value() && !is_greedy_solver(ctrex_control_.solver_type)) {
        CTREX_WARN(selector_name_ << ": lloop_strategy = SKIPL with max_dummy_multiplier = "
                   << ctrex_control_.max_dummy_multiplier << " and without tloop_stagnation_stop can exceed the "
                   "target FDR, because the T-loop runs deep and the estimated FDP falls below the realized one "
                   "there. Consider tloop_stagnation_stop = true or an L-loop strategy that calibrates the number "
                   "of dummies.");
    }

    // Claim the bytes of X before the first write: throws if a live writer holds any of them. Released
    // when X is denormalized (end of select(), restore() or destructor). No destructor runs for a
    // constructor that throws, so the scope guard gives X back (when it was normalized) and releases
    // the claim.
    claim_buffer_or_throw(X_->data(), static_cast<std::size_t>(X_->size()) * sizeof(ct::Scalar), selector_name_);
    struct ClaimGuard {
        CTRexSelector& selector;
        bool armed = true;
        ~ClaimGuard() {
            if (!armed) { return; }
            if (selector.X_is_normalized_) {
                selector.denormalize_and_release_X();
            } else {
                release_buffer(selector.X_->data());
            }
        }
    } claim_guard{*this};

    // Normalize X in place (invertible; see denormalize_and_release_X). The
    // internal working copy of y and the columns of X are centered only when
    // the model has an intercept to absorb (ctrex_control_.center — one statement,
    // applied to both or neither).
    // normalize_X validates the untouched X first (non-finite entry, dead
    // column by a relative test): a refusal leaves X bit for bit as it was.
    y_ = y;
    if (!dn::center_y(y_, norm_params_, ctrex_control_.center, selector_name_.c_str())) {
        CTREX_WARN(selector_name_ << ": center = true, and y has no variation. It counts as zero, and nothing is "
                                     "selected.");
    }
    dn::normalize_X(*X_, norm_params_, ctrex_control_.center, ctrex_control_.scaling_mode,
                   ctrex_control_.max_inner_threads, selector_name_.c_str());
    X_is_normalized_ = true;

    // The dummies keep the share of their mean that the columns of X have at most, measured against a
    // random column: none for centered columns, all of it for random ones.
    if (!ctrex_control_.center) {
        // Without centering the scale of a column is its norm, divided by sqrt(n - 1) under ZSCORE
        const bool norms_are_stored = ctrex_control_.scaling_mode != dn::ScalingMode::NONE;
        const std::string residue = residue_warning(norms_are_stored ? norm_params_.X_scales
                                                                     : ct::VectorXd(X_->colwise().norm()));
        if (!residue.empty()) { CTREX_WARN(selector_name_ << ": " << residue); }

        const ct::VectorXcd means = dn::relative_column_means(*X_, ctrex_control_.max_inner_threads);
        dummy_mean_share_ = std::min(1.0, means.cwiseAbs().maxCoeff());
        const std::string warning = column_mean_warning(*X_, means);
        if (!warning.empty()) { CTREX_WARN(selector_name_ << ": " << warning); }
    }

    // A matched dummy takes the circularity quotient of a working column of X
    if (ctrex_control_.dummy_distribution.get_type() == dummygen::DummyDistribution::Type::MATCHED) {
        dummy_quotients_ = dn::circularity_quotients(*X_, ctrex_control_.max_inner_threads);
    }

    // Resolve the 64-bit base seed: the user seed verbatim (no truncation —
    // seeds >= 2^32 must not alias), or two packed hardware-entropy draws so
    // unseeded runs get a full 64-bit base (a single random_device draw would
    // confine block seeds to a 2^32 subspace).
    seed_ = ctrex_control_.seed;
    resolved_base_seed_ = (seed_ < 0)
        ? ((static_cast<std::uint64_t>(std::random_device{}()) << 32)
           | static_cast<std::uint64_t>(std::random_device{}()))
        : static_cast<std::uint64_t>(seed_);

    experiment_runner_ = std::make_unique<er::ExperimentRunner>(static_cast<int>(ctrex_control_.K), p_);
    // The K-loop runs on max_outer_threads only when the experiments are parallel. The budget of the
    // solvers is max_inner_threads in both modes, and inert inside a parallel K-loop.
    experiment_runner_->set_thread_options(
        ctrex_control_.parallel_rnd_experiments ? ctrex_control_.max_outer_threads : 1,
        ctrex_control_.max_inner_threads);
    // User-seeded runs get deterministic per-experiment solver tie-break
    // shuffles; unseeded runs seed the solvers from std::random_device.
    experiment_runner_->set_tie_seed_base(static_cast<long long>(seed_));
    // Under center X, y and the dummy blocks are centered: the solvers then run on data of rank at most
    // n - 1 and count the intercept. Without center they do not, also on an X that the caller centered.
    experiment_runner_->set_precentered(ctrex_control_.center);
    // Route the configured solver type + hyperparameters to every fresh experiment solver (default CTLARS).
    // lambda2 is stated for columns of norm 1. The selector scaled the columns, so it converts lambda2, and its
    // solvers are readers that do not convert it again.
    disp::CTSolverParams working_params = ctrex_control_.solver_params;
    working_params.lambda2 *= dn::scaled_squared_norm(ctrex_control_.scaling_mode, n_);
    experiment_runner_->set_solver(ctrex_control_.solver_type, working_params);

    // Construction succeeded: keep the buffer claim (released on denormalize).
    claim_guard.armed = false;
}


// ============================================================================
// Destructor
// ============================================================================

CTRexSelector::~CTRexSelector() {
    // Restore X to the original scale (necessary because X is a Map).
    denormalize_and_release_X();
}


// ============================================================================
// Denormalize + release the shared-buffer claim (single source of truth)
// ============================================================================

ct::MatrixXd CTRexSelector::corr_distance_matrix() const {
    // One Eigen thread: Eigen splits a product by the team size, and the distances that the selectors
    // cluster on are the same for every thread count
    const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);
    return ctrex::ml_methods::stats::corr_distance_matrix(*X_);
}


ct::MatrixXd CTRexSelector::corr_distance_matrix(const std::vector<Eigen::Index>& cols) const {
    // One Eigen thread, as for the whole matrix
    const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);

    const auto size = static_cast<Eigen::Index>(cols.size());
    ct::MatrixXcd sub(n_, size);
    for (Eigen::Index c = 0; c < size; ++c) { sub.col(c) = X_->col(cols[static_cast<std::size_t>(c)]); }
    // A refusal names a column by its number in X, not by its place in the subset
    return ctrex::ml_methods::stats::corr_distance_matrix(sub, cols);
}


void CTRexSelector::denormalize_and_release_X() {
    if (X_is_normalized_) {
        dn::denormalize_X(*X_, norm_params_, ctrex_control_.max_inner_threads);
        X_is_normalized_ = false;
        release_buffer(X_->data());
    }
}


void CTRexSelector::restore() {
    if (X_is_normalized_) {
        denormalize_and_release_X();
        released_ = true;  // the normalized view is gone: select() must refuse
    }
}


// ============================================================================
// Shared helpers
// ============================================================================

ct::VectorXd CTRexSelector::create_voting_grid() const {
    // The grid of the T-Rex paper: 0.5, 0.5 + 1/K, ... up to the last point
    // below 1. Each point is ONE correctly rounded division (K + 2i) / (2K) of
    // exact integers, and Phi is the correctly rounded m / K (runner), so a
    // tie m / K == 0.5 + i / K is the identical double and the strict
    // Phi > v excludes it. A running sum of 1/K drifts off this lattice.
    const auto K = static_cast<double>(ctrex_control_.K);
    std::vector<double> grid;
    grid.reserve(ctrex_control_.K / 2 + 1);
    for (std::size_t i = 0;; ++i) {
        const double v = (K + 2.0 * static_cast<double>(i)) / (2.0 * K);
        if (v >= 1.0) { break; }
        grid.push_back(v);
    }
    ct::VectorXd voting_grid(static_cast<Eigen::Index>(grid.size()));
    for (std::size_t i = 0; i < grid.size(); ++i) {
        voting_grid(static_cast<Eigen::Index>(i)) = grid[i];
    }
    return voting_grid;
}


Eigen::Index CTRexSelector::optimization_point_index(const ct::VectorXd& voting_grid) const {
    // The last grid point <= opt_thresh (index 0 when the threshold lies
    // below the grid or is NaN). The grid points are exact, so a threshold on
    // the 1/K lattice is matched without a tolerance.
    Eigen::Index opt_point = 0;
    for (Eigen::Index i = 0; i < voting_grid.size(); ++i) {
        if (voting_grid(i) <= ctrex_control_.opt_thresh) { opt_point = i; } else { break; }
    }
    return opt_point;
}


std::uint64_t CTRexSelector::derive_block_seed64(std::size_t experiment_k,
                                               std::size_t l_tag) const {
    const std::uint64_t packed =
        (static_cast<std::uint64_t>(l_tag) << 32)
        | (static_cast<std::uint64_t>(experiment_k) & 0xFFFFFFFFULL);
    return dummygen::mix_seed64(resolved_base_seed_, packed);
}


// ============================================================================
// Design construction (default: plain CTRex dummies)
// ============================================================================

void CTRexSelector::prepare_dummies_for_L_step(Eigen::Index num_dummies, std::size_t L_iter) {
    std::vector<ct::MatrixXcd> blocks(ctrex_control_.K);

    // White dummy blocks follow the working columns of X: scaled as X, with the share of their mean that
    // the columns have (dummy_mean_share_). With an offset in y a centered dummy loses against a column
    // that has a mean, and a dummy with a mean wins against a column that has none. Under
    // ScalingMode::NONE the dummies have unit L2 norm. GVS overrides prepare_dummies_for_L_step (cluster-MVN dummies).
    const dn::ScalingMode dummy_mode =
        (ctrex_control_.scaling_mode == dn::ScalingMode::NONE)
            ? dn::ScalingMode::L2
            : ctrex_control_.scaling_mode;

    // One block of the working convention. The column offset is the global index of its first dummy, which
    // decides the seed of each dummy and, under MATCHED, the column of X whose quotient it takes.
    const bool matched = ctrex_control_.dummy_distribution.get_type() == dummygen::DummyDistribution::Type::MATCHED;
    const auto draw_block = [&](Eigen::Index cols, std::uint64_t block_seed, Eigen::Index col_offset) {
        ct::MatrixXcd block(n_, cols);
        const auto rows = static_cast<std::size_t>(n_);
        const auto num_cols = static_cast<std::size_t>(cols);
        const auto offset = static_cast<std::size_t>(col_offset);
        if (matched) {
            dummygen::generate_matched_dummies(block, rows, num_cols, block_seed, dummy_quotients_, offset,
                                         ctrex_control_.max_inner_threads);
        } else {
            dummygen::generate_dummies(block, rows, num_cols, block_seed, ctrex_control_.dummy_distribution, offset,
                                 ctrex_control_.max_inner_threads);
        }
        dn::shrink_column_means(block, dummy_mean_share_, ctrex_control_.max_inner_threads);
        dn::normalize_matrix(block, /*center=*/false, dummy_mode, ctrex_control_.max_inner_threads);
        return block;
    };

    if (ctrex_control_.lloop_strategy == LLoopStrategy::HCONCAT &&
        !stored_dummies_.empty()) {
        // Expand the retained standardized dummy blocks by the new columns.
        // Same per-experiment base as the initial block (l_tag = 0); fresh
        // columns are distinguished by their global column offset, so the
        // grown block lives in one injective seed domain (no duplicate
        // columns across expansions, prefix-stable vs a one-shot build).
        const Eigen::Index old_cols = stored_dummies_.front().cols();
        const Eigen::Index new_cols = num_dummies - old_cols;
        if (new_cols <= 0) {
            throw std::logic_error(
                selector_name_ + ": prepare_dummies_for_L_step(): HCONCAT needs more dummies than the step before. "
                "Got: " + std::to_string(num_dummies) + " after " + std::to_string(old_cols) + ".");
        }
        for (std::size_t k = 0; k < ctrex_control_.K; ++k) {
            const ct::MatrixXcd fresh = draw_block(new_cols, derive_block_seed64(k, /*l_tag=*/0), old_cols);
            ct::MatrixXcd block(n_, num_dummies);
            block << stored_dummies_[k], fresh;
            blocks[k] = std::move(block);
        }
    } else {
        // Fresh standardized dummy blocks (STANDARD / SKIPL / first HCONCAT).
        // HCONCAT blocks live in the prefix-stable l_tag = 0 seed domain so
        // later expansions continue it; the other strategies tag each
        // L-iteration (disjoint bit field in the block seed).
        const std::size_t l_tag =
            (ctrex_control_.lloop_strategy == LLoopStrategy::HCONCAT)
                ? 0
                : L_iter;
        for (std::size_t k = 0; k < ctrex_control_.K; ++k) {
            blocks[k] = draw_block(num_dummies, derive_block_seed64(k, l_tag), /*col_offset=*/0);
        }
    }

    if (ctrex_control_.lloop_strategy == LLoopStrategy::HCONCAT) {
        stored_dummies_ = blocks;  // keep standardized draws for expansion
    }

    experiment_runner_->set_design(
        Eigen::Map<const ct::MatrixXcd>(X_->data(), X_->rows(), X_->cols()),
        Eigen::Map<const ct::VectorXcd>(y_.data(),
                                           y_.size()),
        std::move(blocks));
}


// ============================================================================
// Experiment evaluation (default: plain Phi_prime / FDP_hat, no deflation)
// ============================================================================

StepView CTRexSelector::evaluate_step(
    const er::ExperimentResults& exp_results,
    Eigen::Index T_stop,
    Eigen::Index num_dummies,
    const ct::VectorXd& voting_grid) {

    StepView view;
    view.Phi = exp_results.Phi;
    view.Phi_prime = fdp::compute_Phi_prime(p_, T_stop, num_dummies, exp_results.phi_T_mat, exp_results.Phi);
    view.FDP_hat = fdp::compute_FDP_hat(voting_grid, exp_results.Phi, view.Phi_prime);
    return view;
}


// ============================================================================
// Jackknife of the FDP estimate over the K experiments
// ============================================================================

void CTRexSelector::run_FDP_hat_jackknife(CTRexResult& result, Eigen::Index v_index) {
    const auto relative_occurrences = [](const ct::MatrixXd& votes, double experiments) -> ct::MatrixXd {
        return votes / experiments;
    };
    jackknife_selected_cell(result, v_index, result.Phi_mat, relative_occurrences);
}


void CTRexSelector::jackknife_selected_cell(CTRexResult& result, Eigen::Index v_index, const ct::MatrixXd& Phi_mat,
                                            const OccurrencesOfVotes& occurrences) const {
    // The estimate of an empty selection is 0 from every set of experiments
    if (result.selected_indices.empty()) { return; }

    // The occurrences of the full run hold the selected variables and those above 0.5
    const auto T = static_cast<Eigen::Index>(result.T_star);
    const auto num_dummies = static_cast<Eigen::Index>(result.num_dummies);
    const ct::VectorXd Phi_held = Phi_mat.row(T - 1).transpose();
    const ct::VectorXd level = result.voting_grid.segment(v_index, 1);

    const auto estimate = [&](const ct::MatrixXd& votes, double experiments) {
        const ct::VectorXd Phi_prime =
            fdp::compute_Phi_prime(p_, T, num_dummies, occurrences(votes, experiments), Phi_held);
        return fdp::compute_FDP_hat(level, Phi_held, Phi_prime)(0);
    };
    const fj::JackknifeResult jackknife =
        fj::jackknife_over_experiments(experiment_runner_->get_experiment_records(), p_, T, estimate);
    result.mean_FDP_hat = std::clamp(jackknife.mean, 0.0, 1.0);
    result.sd_FDP_hat = jackknife.standard_error;
}


// ============================================================================
// Main selection algorithm
// ============================================================================

CTRexResult CTRexSelector::select() {
    // X is normalized at construction and restored at the end of select()
    // or by restore(); a run after that would silently operate on raw data.
    if (released_) {
        throw std::logic_error(
            selector_name_ + ": select(): restore() gave X back before select() ran, so this selector can "
            "no longer run. Construct a new one.");
    }
    if (has_run_) {
        throw std::logic_error(
            selector_name_ + ": select(): this selector has run already and can no longer run. A select() "
            "that ended with an error gave X back as well. Construct a new one.");
    }
    has_run_ = true;

    // An exception that leaves select() gives X back at once (original
    // values, claim released) and so retires the selector: a later select()
    // meets the check above. The destructor stays the last line of defense.
    struct GiveXBackOnError {
        CTRexSelector& selector;
        int pending = std::uncaught_exceptions();
        ~GiveXBackOnError() {
            if (std::uncaught_exceptions() <= pending) { return; }
            try {
                selector.denormalize_and_release_X();
            } catch (...) {
                // the destructor gives X back
            }
        }
    };
    const GiveXBackOnError give_x_back{*this};

    on_select_begin();

    // Voting grid and optimization point
    const ct::VectorXd voting_grid = create_voting_grid();
    const Eigen::Index v_len = voting_grid.size();

    const Eigen::Index opt_point = optimization_point_index(voting_grid);

    // ========================================================
    // L-loop: calibrate num_dummies at T_stop = 1
    // ========================================================
    std::size_t LL = (ctrex_control_.lloop_strategy == LLoopStrategy::SKIPL)
        ? ctrex_control_.max_dummy_multiplier : 1;
    Eigen::Index num_dummies = 0;
    er::ExperimentResults exp_results;
    StepView view;

    while (true) {
        num_dummies = static_cast<Eigen::Index>(LL) * p_;
        prepare_dummies_for_L_step(num_dummies, LL);
        exp_results = experiment_runner_->run(/*T_stop=*/1);

        view = evaluate_step(exp_results, 1, num_dummies, voting_grid);

        if (verbose_) {
            CTREX_INFO("[CTRex] L-loop: " << num_dummies << " dummies, FDP_hat(opt) = "
                       << view.FDP_hat(opt_point));
        }

        ++LL;
        if (ctrex_control_.lloop_strategy == LLoopStrategy::SKIPL) { break; }
        if (!(LL <= ctrex_control_.max_dummy_multiplier &&
              view.FDP_hat(opt_point) > tFDR_)) { break; }
    }
    const auto dummy_multiplier_L = static_cast<std::size_t>(num_dummies / p_);

    // A path that ended before a dummy joined has no vote, and it does not go on in the T-loop
    if (exp_results.num_paths_with_dummy < ctrex_control_.K) {
        CTREX_WARN(selector_name_ << ": no dummy joined the path in "
                   << ctrex_control_.K - exp_results.num_paths_with_dummy
                   << " of the " << ctrex_control_.K << " random experiments, so these experiments have no vote."
                   << (exp_results.num_paths_with_dummy == 0 ? " Nothing is selected." : "")
                   << " A path ends before a dummy joins where the active variables fit the response without a "
                      "residual, or where a large tolerance of the solver ends it.");
    }

    // ========================================================
    // T-loop: calibrate T_stop with warm-started solvers
    // ========================================================
    ct::MatrixXd FDP_hat_mat(1, v_len);
    FDP_hat_mat.row(0) = view.FDP_hat.transpose();
    ct::MatrixXd Phi_mat(1, p_);
    Phi_mat.row(0) = view.Phi.transpose();
    init_T_accumulators(view);

    const std::size_t max_T = ctrex_control_.use_max_T_stop
        ? static_cast<std::size_t>(std::min<Eigen::Index>(
              num_dummies,
              static_cast<Eigen::Index>(std::ceil(
                  static_cast<double>(n_) / 2.0))))
        : static_cast<std::size_t>(num_dummies);

    // Stagnation baseline from the seed row (v* = LARGEST feasible voting
    // level; the count below is the most conservative selection count — a
    // diagnostic for the greedy-solver noise trap, never used for the
    // final selection).
    std::size_t prev_num_selected = 0;
    std::size_t stagnant_iterations = 0;
    {
        Eigen::Index v_star_idx = 0;
        for (Eigen::Index i = 0; i < v_len; ++i) {
            if (view.FDP_hat(i) <= tFDR_) { v_star_idx = i; }
        }
        const double v_star = voting_grid(v_star_idx);
        prev_num_selected = static_cast<std::size_t>((view.Phi.array() > v_star).count());
    }

    // Without a vote at T_stop no experiment votes at a later one, so the loop ends there
    std::size_t T_stop = 1;
    while (view.FDP_hat(v_len - 1) <= tFDR_ && T_stop < max_T && exp_results.num_paths_with_vote > 0) {
        ++T_stop;
        exp_results = experiment_runner_->run(T_stop);

        view = evaluate_step(exp_results, static_cast<Eigen::Index>(T_stop),
                                  num_dummies, voting_grid);

        // Stagnation metric at the largest feasible voting level (fallback
        // index 0 when nothing is feasible; the count is then only used
        // for the comparison).
        Eigen::Index v_star_idx = 0;
        for (Eigen::Index i = 0; i < v_len; ++i) {
            if (view.FDP_hat(i) <= tFDR_) { v_star_idx = i; }
        }
        const double v_star = voting_grid(v_star_idx);
        const std::size_t num_selected = static_cast<std::size_t>((view.Phi.array() > v_star).count());

        // Accumulate the row BEFORE the stagnation check so Phi_mat rows
        // stay aligned with T_stop even when the early stop fires.
        Phi_mat.conservativeResize(Phi_mat.rows() + 1, Eigen::NoChange);
        Phi_mat.row(Phi_mat.rows() - 1) = view.Phi.transpose();

        FDP_hat_mat.conservativeResize(FDP_hat_mat.rows() + 1, Eigen::NoChange);
        FDP_hat_mat.row(FDP_hat_mat.rows() - 1) = view.FDP_hat.transpose();

        append_T_row(view);

        // Stagnation check (AUTO already resolved by solver family in the
        // constructor)
        bool stagnation_break = false;
        if (ctrex_control_.tloop_stagnation_stop.value_or(false)) {
            if (num_selected <= prev_num_selected) {
                ++stagnant_iterations;
                if (stagnant_iterations >= ctrex_control_.tloop_max_stagnant_steps) {
                    if (verbose_) {
                        CTREX_INFO("[CTRex] T-loop EARLY STOP: stagnation "
                                   "detected");
                    }
                    stagnation_break = true;
                }
            } else {
                stagnant_iterations = 0;
            }
        }
        prev_num_selected = num_selected;

        if (verbose_) {
            CTREX_INFO("[CTRex] T-loop: T_stop = " << T_stop
                       << ", FDP_hat(max V) = " << view.FDP_hat(v_len - 1)
                       << (stagnant_iterations > 0
                               ? " (stagnant: " +
                                     std::to_string(stagnant_iterations) + ")"
                               : ""));
        }

        if (stagnation_break) { break; }
    }

    // ========================================================
    // Final FDP-controlled variable selection
    // ========================================================
    const auto sel = fdp::selected_variables(
        p_, tFDR_, static_cast<Eigen::Index>(T_stop),
        FDP_hat_mat, Phi_mat, voting_grid);

    CTRexResult result;
    result.selected_var = sel.selected_var;
    result.selected_indices = selected_indices_of(sel.selected_var);
    result.v_thresh = sel.v_thresh;
    result.R_mat = sel.R_mat;
    result.T_stop = T_stop;
    result.T_star = sel.T_star;
    result.num_dummies = static_cast<std::size_t>(num_dummies);
    result.dummy_multiplier_L = dummy_multiplier_L;
    result.FDP_hat_mat = FDP_hat_mat;
    result.Phi_mat = Phi_mat;
    result.Phi_prime = view.Phi_prime;
    result.voting_grid = voting_grid;

    // Mean and standard error of the FDP estimate at the selected cell. Before the hook below, which copies
    // the base part.
    run_FDP_hat_jackknife(result, sel.v_index);

    // Variant-specific result widening (fires while X is still normalized,
    // so subclasses can rely on (*X_) reflecting the operating data).
    finalize_selection_result(result);
    result_ = std::move(result);

    if (verbose_) {
        CTREX_INFO("[CTRex] selected " << result_.selected_var.sum()
                   << " variables (T_stop = " << T_stop
                   << ", num_dummies = " << num_dummies
                   << ", v_thresh = " << result_.v_thresh << ")");
    }

    // Restore X to the original scale (necessary because X is a Map).
    denormalize_and_release_X();

    return result_;
}

// ============================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_core */
