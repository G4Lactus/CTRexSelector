// ===================================================================================
// ctrex_experiment_runner.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_EXPERIMENT_RUNNER_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_EXPERIMENT_RUNNER_HPP
// ===================================================================================
/**
 * @file ctrex_experiment_runner.hpp
 *
 * @brief K random experiments driver for the Complex T-Rex selector.
 *
 * @details Owns the per-experiment dummy blocks and warm-startable solvers
 * (of any CTSolverType), runs the K experiments (in sequence by default, in parallel on a
 * team of its own when asked), and aggregates the relative-occurrence statistics of
 * CTrex complex_random_experiments.R:
 *
 * - phi_T_mat (p x T_stop): for each experiment and each t = 1..T_stop, the
 *   FIRST path point with >= t active dummies votes for the active variables
 *   among the first p; the votes are counted exactly over the K experiments
 *   and divided by K once (entries are the correctly rounded m / K). Each
 *   path is reduced to an ExperimentSummary as soon as its solver finishes
 *   (streaming aggregation — no dense path is ever materialized).
 * - Phi (p): the last column of phi_T_mat.
 *
 * Two deliberate deviations from the R reference (harmonized with the
 * real-valued TRexSelector): dummy counts match with >= t instead of == t
 * (robust when several dummies join in one step), and a path that terminates
 * before reaching t dummies contributes NOTHING for that t (R falls back to
 * the last path column, inflating Phi with whatever was active at
 * termination; skipping is the conservative choice).
 *
 * Design-matrix convention: set_design() receives the ALREADY STANDARDIZED
 * shared X block, the working (possibly row-extended) response, and the
 * per-experiment ALREADY STANDARDIZED dummy blocks; solvers run as readers
 * (normalize = false, intercept = false). Standardizing once outside is numerically equivalent to
 * the R reference (which lets each ctlars learner re-standardize its own
 * cbind(X, dummies) copy — a no-op on already standardized columns) and lets
 * all experiments share one X block. In-memory warm starts across the T-loop
 * come from retaining the solvers (and their dummy buffers) between run()
 * calls, exactly like R's ctlars_learner_lst.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// ctsolvers includes
#include <ctsolvers/ctsolvers.hpp>

// selector methods includes
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_fdp_jackknife.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_region_error.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_solver_dispatch.hpp>

// utils includes
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_utils
namespace ctrex::ctrex_selector_methods::ad::ctrex_utils {

// ===================================================================================

/**
 * @brief Streaming reduction of one experiment's beta path: everything the
 * aggregation consumes, extracted as soon as the solver finishes so no dense
 * path is ever materialized.
 */
struct ExperimentSummary {
    /** @brief selected[t-1] = original-variable indices (< p) active at the
     *  first step with >= t dummies; empty when the path terminated before
     *  reaching t dummies (zero contribution — the conservative choice). */
    std::vector<std::vector<std::size_t>> selected;

    /** @brief The number of dummies in the path. A path with fewer than t has no vote at t. */
    std::size_t dummies{0};
};


/**
 * @brief Aggregated statistics of the K random experiments.
 */
struct ExperimentResults {
    /** @brief Cumulative relative occurrences (p x T_stop): vote counts over
     *  the K experiments divided by K once (the correctly rounded m / K). */
    ctrex::cutils::types::MatrixXd phi_T_mat;

    /** @brief Phi vector = phi_T_mat.col(T_stop - 1). */
    ctrex::cutils::types::VectorXd Phi;

    /** @brief The number of experiments whose path holds a dummy. The others ended before one joined, as a
     *  path does where the active variables fit the response without a residual. */
    std::size_t paths_with_a_dummy{0};

    /** @brief The number of experiments whose path holds T_stop dummies, so that they vote at T_stop. At 0
     *  no experiment votes at a later T_stop either: a path that ended stays ended. */
    std::size_t paths_with_a_vote{0};
};


/**
 * @brief Driver for the K warm-startable random experiments.
 */
class ExperimentRunner {
public:
    /**
     * @brief Construct a runner.
     *
     * @param K Number of random experiments.
     * @param p_original Number of original variables (occurrences are
     * computed over the FIRST p_original solver coefficients).
     */
    ExperimentRunner(int K, Eigen::Index p_original)
        : K_(K), p_original_(p_original) {
        if (K_ < 1) {
            throw std::invalid_argument(
                "CT-Rex selector (experiment runner): K must be >= 1. Got: " + std::to_string(K_));
        }
    }

    /** @brief Deleted copy (owns solver state). */
    ExperimentRunner(const ExperimentRunner&) = delete;
    ExperimentRunner& operator=(const ExperimentRunner&) = delete;

    /** @brief Virtual destructor (make_solver is an injection seam). */
    virtual ~ExperimentRunner() = default;

    /**
     * @brief Set the base for deterministic per-experiment tie-break seeds.
     *
     * @details Pass the user's selector seed: when >= 0, every freshly
     * constructed solver of experiment k gets the tie-break seed
     * mix_seed64(base, k), so reproducible runs get reproducible tie-break
     * shuffles in prune_tied_dummies. When < 0 (default), every solver gets
     * the tie seed -1 and seeds its engine from std::random_device.
     */
    void set_tie_seed_base(long long base) { tie_seed_base_ = base; }

    /** @brief Returns the base of the tie seeds (see set_tie_seed_base()), below 0 without a selector seed. */
    [[nodiscard]] long long get_tie_seed_base() const noexcept { return tie_seed_base_; }

    /** @brief States that X, y and the dummy blocks of the design are centered: every fresh solver then
     *  counts the intercept (CTSolverOptions::precentered). Default false. Call before set_design(). */
    void set_precentered(bool precentered) { precentered_ = precentered; }

    /** @brief Returns whether the design is stated as centered (see set_precentered()). */
    [[nodiscard]] bool get_precentered() const noexcept { return precentered_; }

    /** @brief Sets the threads of the K-loop and the thread budget of a fresh solver, both 1 by default.
     *  Above one outer thread the experiments run on a team of that size, capped at K, and every solver
     *  stays serial inside it. Solvers that exist keep their budget, so call before set_design().
     *  @throws std::invalid_argument if a value is below 1 (both stay). */
    void set_thread_options(int max_outer_threads, int max_inner_threads) {
        auto check = [](int value, const char* name) {
            if (value < 1) {
                throw std::invalid_argument(std::string("CT-Rex selector (experiment runner): ") + name +
                                            " must be >= 1. Got: " + std::to_string(value));
            }
        };
        check(max_outer_threads, "max_outer_threads");
        check(max_inner_threads, "max_inner_threads");
        max_outer_threads_ = max_outer_threads;
        max_inner_threads_ = max_inner_threads;
    }

    /** @brief Returns the threads of the K-loop (see set_thread_options()), 1 for experiments in sequence. */
    [[nodiscard]] int get_max_outer_threads() const noexcept { return max_outer_threads_; }

    /** @brief Returns the thread budget of a fresh solver (see set_thread_options()). */
    [[nodiscard]] int get_max_inner_threads() const noexcept { return max_inner_threads_; }

    /**
     * @brief Select the solver type (and its hyperparameters) used for
     * every fresh experiment solver.
     *
     * @details Default: CTLARS with default hyperparameters.
     * Existing warm-started solvers are NOT
     * rebuilt; call before set_design() (which clears them) so the choice
     * applies to the whole run.
     *
     * @param params Handed on as they are: lambda2 is the one on the columns of the design, which the selector
     * converted.
     * @param groups The groups of CTIENET and CTIENET_AUG (SolverConfig::groups), empty for the other solvers.
     */
    void set_solver_spec(solver_dispatch::CTSolverType type,
                       const solver_dispatch::CTSolverParams& params = {},
                       Eigen::VectorXi groups = {}) {
        solver_type_ = type;
        solver_params_ = params;
        solver_groups_ = std::move(groups);
    }

    /**
     * @brief (Re)set the experiment design; discards all existing solvers.
     *
     * @param X_block Standardized shared design block (n_aug x p_block),
     * viewed ZERO-COPY: the caller's buffer must stay alive AND unchanged
     * until the next set_design() call or the runner's destruction (solvers
     * keep non-owning maps into it; they never write through the view).
     * @param y Working (and possibly row-extended) response (n_aug),
     * likewise viewed zero-copy.
     * @param D_blocks K standardized per-experiment dummy blocks
     * (n_aug x num_dummies each); moved in and owned.
     */
    void set_design(Eigen::Map<const Eigen::MatrixXcd> X_block,
                   Eigen::Map<const Eigen::VectorXcd> y,
                   std::vector<ctrex::cutils::types::MatrixXcd> D_blocks) {
        if (static_cast<int>(D_blocks.size()) != K_) {
            throw std::invalid_argument(
                "CT-Rex selector (experiment runner): set_design(): D_blocks must hold one dummy block per "
                "experiment. Got: " + std::to_string(D_blocks.size()) + " blocks and K = " + std::to_string(K_));
        }
        if (X_block.rows() != y.size()) {
            throw std::invalid_argument(
                "CT-Rex selector (experiment runner): set_design(): y must have one entry per row of X. Got: " +
                std::to_string(y.size()) + " entries and " + std::to_string(X_block.rows()) + " rows.");
        }
        for (const auto& D : D_blocks) {
            if (D.rows() != X_block.rows()) {
                throw std::invalid_argument(
                    "CT-Rex selector (experiment runner): set_design(): a dummy block must have the rows of X. Got: " +
                    std::to_string(D.rows()) + " rows of the block and " + std::to_string(X_block.rows()) +
                    " rows of X.");
            }
        }

        // Reseat the non-owning views (Eigen::Map has no assignment that
        // rebinds, so use the canonical placement-new idiom).
        new (&X_block_) Eigen::Map<const Eigen::MatrixXcd>(
            X_block.data(), X_block.rows(), X_block.cols());
        new (&y_) Eigen::Map<const Eigen::VectorXcd>(y.data(), y.size());
        D_blocks_ = std::move(D_blocks);
        solvers_.clear();
        solvers_.resize(static_cast<std::size_t>(K_));
    }

    /** @brief Read-only view of the per-experiment dummy blocks (diagnostic;
     *  used by tests to pin the dummy standardization convention). */
    const std::vector<ctrex::cutils::types::MatrixXcd>&
    get_dummy_blocks() const noexcept { return D_blocks_; }

    /** @brief Returns the votes of the single experiments of the last run(), at t = 1, ..., T_stop dummies. The
     *  jackknife of the FDP estimate reads them. Empty before a run and after one that threw. */
    [[nodiscard]] const fdp_jackknife::ExperimentRecords& get_experiment_records() const noexcept {
        return records_;
    }

    /**
     * @brief Run (or warm-continue) all K experiments up to T_stop dummies
     * and aggregate the occurrence statistics.
     *
     * @details Keeps the votes of the single experiments, in place of those
     * of the run before (see get_experiment_records()).
     *
     * @param T_stop Number of dummies terminating each solution path.
     *
     * @return Aggregated ExperimentResults.
     */
    ExperimentResults run(std::size_t T_stop) {
        if (D_blocks_.empty()) {
            throw std::logic_error("CT-Rex selector (experiment runner): run() called before set_design().");
        }
        records_.clear();

        // An exception may not leave an OpenMP structured block — not even
        // when the region is inactive (if(false) still creates a region on a
        // single thread), so an escaping throw would std::terminate() the
        // whole process. Record the first exception, drain the remaining
        // iterations, and throw it again after the region.
        region_error::RegionError error;
        std::vector<ExperimentSummary> summaries(static_cast<std::size_t>(K_));

        // One owner of the cores: the K-loop takes its team from the outer option, capped at K. Inside the
        // team every solver stays serial (its regions test omp_in_parallel()), so no nested team forms.
        // With one thread the region is inactive and the budget of the solvers is live.
        const int outer_threads = std::min(max_outer_threads_, K_);
        [[maybe_unused]] const bool do_parallel = outer_threads > 1;

        #pragma omp parallel if(do_parallel) num_threads(outer_threads)
        {
            ctrex::cutils::openmp::team_probe::record();

            #pragma omp for schedule(dynamic)
            for (int k = 0; k < K_; ++k) {
                if (error.raised()) { continue; }
                try {
                    auto& solver = solvers_[static_cast<std::size_t>(k)];
                    if (!solver) { solver = make_solver(k); }
                    solver->execute_step(T_stop, /*early_stop=*/true);
                    // Streaming reduction: summarize this experiment's path right
                    // here (the sparse path itself stays inside the solver for
                    // warm starts; only the summary leaves the loop).
                    summaries[static_cast<std::size_t>(k)] =
                        summarize_path(solver->get_beta_path(), T_stop);
                } catch (...) {
                    error.capture();
                }
            }
        }
        error.rethrow();

        ExperimentResults results = aggregate_results(summaries, T_stop);
        records_.reserve(summaries.size());
        for (ExperimentSummary& summary : summaries) { records_.push_back(std::move(summary.selected)); }
        return results;
    }

protected:
    /**
     * @brief Construct and seed the solver of experiment k (fresh starts
     * only; warm-started solvers are reused by run() directly).
     *
     * @details Connects to the shared X block and this experiment's dummy
     * block (both standardized already). The solver API takes mutable maps,
     * but a reader (normalize = false, intercept = false) never writes through X/y (const_cast is
     * safe; the dummy block is owned and mutable anyway). Virtual as an
     * injection seam (tests, future solver variants); called inside the
     * parallel region, so overrides must be thread-safe.
     */
    virtual std::unique_ptr<ctrex::ctsolvers::ad::CTSolverBase>
    make_solver(int k) {
        namespace sd = solver_dispatch;

        Eigen::Map<Eigen::MatrixXcd> Xm(
            const_cast<ctrex::cutils::types::Scalar*>(X_block_.data()),
            X_block_.rows(), X_block_.cols());
        auto& D = D_blocks_[static_cast<std::size_t>(k)];
        Eigen::Map<Eigen::MatrixXcd> Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<Eigen::VectorXcd> ym(
            const_cast<ctrex::cutils::types::Scalar*>(y_.data()),
            y_.size());

        // Per-experiment deterministic tie-break seed (user-seeded runs);
        // tie_seed_base_ < 0 hands on -1: the solver seeds from std::random_device. Only
        // on fresh construction — warm-started solvers must keep their
        // tie-break stream across the T-loop. The dispatch factory applies
        // the seed (the AUG wrappers forward it to their inner solver).
        long long tie_seed = -1;
        if (tie_seed_base_ >= 0) {
            tie_seed = static_cast<long long>(
                ctrex::cutils::datageneration::dummygen::mix_seed64(
                    static_cast<std::uint64_t>(tie_seed_base_),
                    static_cast<std::uint64_t>(k))
                & 0x7FFFFFFFULL);
        }

        sd::SolverConfig cfg{
            Xm, Dm, ym,
            /*normalize=*/false, /*intercept=*/false, precentered_, /*verbose=*/false,
            ctrex::ctsolvers::ad::CTSolverScalingMode::L2,
            solver_params_,
            tie_seed,
            max_inner_threads_,
            solver_groups_};
        return sd::make_solver_by_type(solver_type_, cfg);
    }

private:
    /**
     * @brief Streaming reduction of one experiment's sparse beta path.
     *
     * @details For each t = 1..T_stop, records the original predictors that
     * are active at the FIRST step with >= t active dummies. A step of the
     * sparse path lists the active columns of the solver: after a step of
     * length 0 a column that has just joined is active with the coefficient
     * 0. When no step reaches t dummies (solver terminated early), the
     * experiment contributes nothing for that t — see the file doc for the
     * deliberate deviations from the R reference.
     *
     * @param bp Sparse beta path from the solver (consumed by value).
     * @param T_stop Number of dummies terminating each solution path.
     */
    ExperimentSummary summarize_path(ctrex::ctsolvers::ad::SparseBetaPath bp,
                                    std::size_t T_stop) const {
        const auto p = static_cast<std::size_t>(p_original_);

        ExperimentSummary summary;
        summary.selected.resize(T_stop);

        const std::size_t num_steps = bp.steps.size();
        if (num_steps == 0) { return summary; }

        // Count the active dummies of each step: the entries of the sparse path
        std::vector<int> dummy_count(num_steps, 0);
        for (std::size_t step = 0; step < num_steps; ++step) {
            const auto& st = bp.steps[step];
            for (std::size_t e = 0; e < st.idx.size(); ++e) {
                if (st.idx[e] >= p) {
                    ++dummy_count[step];
                }
            }
            summary.dummies = std::max(summary.dummies, static_cast<std::size_t>(dummy_count[step]));
        }

        for (std::size_t t = 1; t <= T_stop; ++t) {
            std::size_t step_idx = 0;
            bool found = false;
            for (std::size_t s = 0; s < num_steps; ++s) {
                if (static_cast<std::size_t>(dummy_count[s]) >= t) {
                    step_idx = s;
                    found = true;
                    break;
                }
            }
            if (!found) { continue; }

            const auto& st = bp.steps[step_idx];
            for (std::size_t e = 0; e < st.idx.size(); ++e) {
                if (st.idx[e] < p) {
                    summary.selected[t - 1].push_back(st.idx[e]);
                }
            }
        }
        return summary;
    }


    /**
     * @brief Merge the K experiment summaries into the final results.
     *
     * @details Counts the votes exactly (+1.0 per vote) and divides by K
     * once, so every entry of phi_T_mat is the correctly rounded m / K. A
     * share on the voting grid is then the identical double of its grid point
     * (one division each), and the strict Phi > v excludes the tie.
     */
    ExperimentResults aggregate_results(
        const std::vector<ExperimentSummary>& summaries,
        std::size_t T_stop) const {
        using ctrex::cutils::types::MatrixXd;

        ExperimentResults results;
        results.phi_T_mat = MatrixXd::Zero(
            p_original_, static_cast<Eigen::Index>(T_stop));

        for (const ExperimentSummary& summary : summaries) {
            results.paths_with_a_dummy += summary.dummies > 0 ? 1 : 0;
            results.paths_with_a_vote += summary.dummies >= T_stop ? 1 : 0;
            for (std::size_t t = 0; t < summary.selected.size(); ++t) {
                for (std::size_t j : summary.selected[t]) {
                    results.phi_T_mat(static_cast<Eigen::Index>(j),
                                      static_cast<Eigen::Index>(t)) += 1.0;
                }
            }
        }
        results.phi_T_mat /= static_cast<double>(K_);
        results.Phi = results.phi_T_mat.col(
            static_cast<Eigen::Index>(T_stop - 1));
        return results;
    }

    int K_;
    Eigen::Index p_original_;

    /** @brief Threads of the K-loop: 1 runs the experiments in sequence. */
    int max_outer_threads_ = 1;

    /** @brief Thread budget of a fresh solver. */
    int max_inner_threads_ = 1;

    /** @brief Base for per-experiment tie-break seeds (< 0 = nondeterministic). */
    long long tie_seed_base_ = -1;

    /** @brief The design is centered: fresh solvers count the intercept. */
    bool precentered_ = false;

    /** @brief Non-owning views of the shared design block and response
     *  (rebound by set_design via placement new). */
    Eigen::Map<const Eigen::MatrixXcd> X_block_{nullptr, 0, 0};
    Eigen::Map<const Eigen::VectorXcd> y_{nullptr, 0};
    std::vector<ctrex::cutils::types::MatrixXcd> D_blocks_{};
    std::vector<std::unique_ptr<ctrex::ctsolvers::ad::CTSolverBase>> solvers_{};

    /** @brief Votes of the single experiments of the last run(). */
    fdp_jackknife::ExperimentRecords records_{};

    /** @brief Solver type for fresh experiment solvers (default CTLARS). */
    solver_dispatch::CTSolverType solver_type_ =
        solver_dispatch::CTSolverType::CTLARS;

    /** @brief Hyperparameters forwarded to the dispatch factory. */
    solver_dispatch::CTSolverParams solver_params_{};

    /** @brief Group assignment forwarded to the dispatch factory (empty without a grouped solver). */
    Eigen::VectorXi solver_groups_{};
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_EXPERIMENT_RUNNER_HPP */
