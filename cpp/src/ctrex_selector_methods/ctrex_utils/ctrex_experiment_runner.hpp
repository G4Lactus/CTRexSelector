// ===================================================================================
// ctrex_experiment_runner.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_EXPERIMENT_RUNNER_HPP
#define CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_EXPERIMENT_RUNNER_HPP
// ===================================================================================
/**
 * @file ctrex_experiment_runner.hpp
 *
 * @brief K random experiments driver for the Complex T-Rex selector.
 *
 * @details Owns the per-experiment dummy blocks and warm-startable CT-LARS
 * solvers, runs the K experiments (optionally OpenMP-parallel), and
 * aggregates the relative-occurrence statistics of
 * CTrex complex_random_experiments.R:
 *
 * - phi_T_mat (p x T_stop): for each experiment and each c = 1..T_stop, the
 *   first path point where exactly c dummies are active contributes
 *   (|beta_{1..p}| > eps) / K; summed over the K experiments.
 * - Phi (p): relative occurrence at the end of the current path.
 *
 * Design-matrix convention: setDesign() receives the ALREADY STANDARDIZED
 * shared X block, the centered (possibly row-extended) response, and the
 * per-experiment ALREADY STANDARDIZED dummy blocks; solvers run with
 * normalize = false. Standardizing once outside is numerically equivalent to
 * the R reference (which lets each ctlars learner re-standardize its own
 * cbind(X, dummies) copy — a no-op on already standardized columns) and lets
 * all experiments share one X block. In-memory warm starts across the T-loop
 * come from retaining the solvers (and their dummy buffers) between run()
 * calls, exactly like R's ctlars_learner_lst.
 */
// ===================================================================================

// std includes
#include <atomic>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// ctsolvers includes
#include <ctsolvers/linear_model/lars_based/ctlars_solver.hpp>

// utils includes
#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/logging/logger.hpp>
#include <ctrex_utils/openmp/utils_openmp.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_utils
namespace ctrex::ctrex_selector_methods::ctrex_utils {

// ===================================================================================

/**
 * @brief Aggregated statistics of the K random experiments.
 */
struct ExperimentResults {
    /** @brief Cumulative relative occurrences (p x T_stop), summed over K. */
    ctrex::ctrex_utils::types::MatrixXd phi_T_mat;

    /** @brief Relative occurrences at the current path end (p). */
    ctrex::ctrex_utils::types::VectorXd Phi;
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
     * @param eps Numerical zero threshold for |beta| > eps occurrence tests.
     * @param parallel If true, run the K experiments OpenMP-parallel.
     * @param verbose Verbose diagnostics.
     */
    ExperimentRunner(int K, Eigen::Index p_original, double eps,
                     bool parallel = true, bool verbose = false)
        : K_(K), p_original_(p_original), eps_(eps),
          parallel_(parallel), verbose_(verbose) {
        if (K_ < 1) { throw std::invalid_argument("ExperimentRunner: K must be >= 1."); }
    }

    /** @brief Deleted copy (owns solver state). */
    ExperimentRunner(const ExperimentRunner&) = delete;
    ExperimentRunner& operator=(const ExperimentRunner&) = delete;

    /** @brief Virtual destructor (makeSolver is an injection seam). */
    virtual ~ExperimentRunner() = default;

    /**
     * @brief Set the base for deterministic per-experiment tie-break seeds.
     *
     * @details Pass the user's selector seed: when >= 0, every freshly
     * constructed solver of experiment k gets the tie-break seed
     * mix_seed64(base, k), so reproducible runs get reproducible tie-break
     * shuffles in pruneTiedDummies. When < 0 (default), solvers keep their
     * nondeterministic random_device tie-break seeding.
     */
    void setTieSeedBase(long long base) { tie_seed_base_ = base; }

    /**
     * @brief (Re)set the experiment design; discards all existing solvers.
     *
     * @param X_block Standardized shared design block (n_aug x p_block),
     * viewed ZERO-COPY: the caller's buffer must stay alive AND unchanged
     * until the next setDesign() call or the runner's destruction (solvers
     * keep non-owning maps into it; they never write through the view).
     * @param y Centered (and possibly row-extended) response (n_aug),
     * likewise viewed zero-copy.
     * @param D_blocks K standardized per-experiment dummy blocks
     * (n_aug x num_dummies each); moved in and owned.
     */
    void setDesign(Eigen::Map<const Eigen::MatrixXcd> X_block,
                   Eigen::Map<const Eigen::VectorXcd> y,
                   std::vector<ctrex::ctrex_utils::types::MatrixXcd> D_blocks) {
        if (static_cast<int>(D_blocks.size()) != K_) {
            throw std::invalid_argument(
                "ExperimentRunner::setDesign: need one dummy block per experiment.");
        }
        if (X_block.rows() != y.size()) {
            throw std::invalid_argument(
                "ExperimentRunner::setDesign: X rows and y length must match.");
        }
        for (const auto& D : D_blocks) {
            if (D.rows() != X_block.rows()) {
                throw std::invalid_argument(
                    "ExperimentRunner::setDesign: dummy block rows must match X.");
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

    /** @brief Number of dummy columns of the current design. */
    Eigen::Index numDummies() const {
        return D_blocks_.empty() ? 0 : D_blocks_.front().cols();
    }

    /**
     * @brief Run (or warm-continue) all K experiments up to T_stop dummies
     * and aggregate the occurrence statistics.
     *
     * @param T_stop Number of dummies terminating each solution path.
     *
     * @return Aggregated ExperimentResults.
     */
    ExperimentResults run(std::size_t T_stop) {
        if (D_blocks_.empty()) {
            throw std::runtime_error("ExperimentRunner::run: setDesign() first.");
        }

        // An exception may not leave an OpenMP structured block — not even
        // when the region is inactive (if(false) still creates a region on a
        // single thread), so an escaping throw would std::terminate() the
        // whole process. Capture the first exception, drain the remaining
        // iterations, and rethrow after the region.
        std::exception_ptr first_error = nullptr;
        std::atomic<bool> has_error{false};

        #pragma omp parallel for schedule(dynamic) if(parallel_)
        for (int k = 0; k < K_; ++k) {
            if (has_error.load(std::memory_order_relaxed)) { continue; }
            try {
                auto& solver = solvers_[static_cast<std::size_t>(k)];
                if (!solver) { solver = makeSolver(k); }
                solver->executeStep(T_stop, /*early_stop=*/true);
            } catch (...) {
                #pragma omp critical(ctrex_runner_error)
                {
                    if (!first_error) {
                        first_error = std::current_exception();
                        has_error.store(true, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (first_error) { std::rethrow_exception(first_error); }

        return collect(T_stop);
    }

protected:
    /**
     * @brief Construct and seed the solver of experiment k (fresh starts
     * only; warm-started solvers are reused by run() directly).
     *
     * @details Connects to the shared X block and this experiment's dummy
     * block (both standardized already). The solver API takes mutable maps,
     * but with normalize = false it never writes through X/y (const_cast is
     * safe; the dummy block is owned and mutable anyway). Virtual as an
     * injection seam (tests, future solver variants); called inside the
     * parallel region, so overrides must be thread-safe.
     */
    virtual std::unique_ptr<ctrex::ctsolvers::linear_model::lars_based::CTLARS_Solver>
    makeSolver(int k) {
        namespace lars = ctrex::ctsolvers::linear_model::lars_based;

        Eigen::Map<Eigen::MatrixXcd> Xm(
            const_cast<ctrex::ctrex_utils::types::Scalar*>(X_block_.data()),
            X_block_.rows(), X_block_.cols());
        auto& D = D_blocks_[static_cast<std::size_t>(k)];
        Eigen::Map<Eigen::MatrixXcd> Dm(D.data(), D.rows(), D.cols());
        Eigen::Map<Eigen::VectorXcd> ym(
            const_cast<ctrex::ctrex_utils::types::Scalar*>(y_.data()),
            y_.size());
        auto solver = std::make_unique<lars::CTLARS_Solver>(
            Xm, Dm, ym, /*normalize=*/false, /*intercept=*/false,
            /*verbose=*/false);
        // Per-experiment deterministic tie-break seed (user-seeded runs);
        // tie_seed_base_ < 0 keeps the solver's random_device default. Only
        // on fresh construction — warm-started solvers must keep their
        // tie-break stream across the T-loop.
        if (tie_seed_base_ >= 0) {
            solver->setTieSeed(static_cast<std::uint32_t>(
                ctrex::ctrex_utils::datageneration::dummygen::mix_seed64(
                    static_cast<std::uint64_t>(tie_seed_base_),
                    static_cast<std::uint64_t>(k))
                & 0x7FFFFFFFULL));
        }
        return solver;
    }

private:
    /** @brief Aggregate phi_T_mat and Phi from the K solution paths. */
    ExperimentResults collect(std::size_t T_stop) const {
        using ctrex::ctrex_utils::types::MatrixXd;
        using ctrex::ctrex_utils::types::VectorXd;

        ExperimentResults results;
        results.phi_T_mat = MatrixXd::Zero(
            p_original_, static_cast<Eigen::Index>(T_stop));
        results.Phi = VectorXd::Zero(p_original_);

        const double inv_K = 1.0 / static_cast<double>(K_);
        const Eigen::Index nd = numDummies();

        for (const auto& solver : solvers_) {
            const Eigen::MatrixXcd path = solver->getBetaPath();
            const Eigen::Index path_len = path.cols();

            // Number of active dummies along the path (|beta| > eps test on
            // the dummy rows, matching the R dummy detector)
            std::vector<Eigen::Index> dummy_num_path(
                static_cast<std::size_t>(path_len));
            for (Eigen::Index c = 0; c < path_len; ++c) {
                dummy_num_path[static_cast<std::size_t>(c)] =
                    (path.col(c).tail(nd).cwiseAbs().array() > eps_).count();
            }

            // First path point with exactly c active dummies (fallback: last)
            for (std::size_t c = 1; c <= T_stop; ++c) {
                Eigen::Index ind_sol_path = path_len - 1;
                bool found = false;
                for (Eigen::Index i = 0; i < path_len; ++i) {
                    if (dummy_num_path[static_cast<std::size_t>(i)] ==
                        static_cast<Eigen::Index>(c)) {
                        ind_sol_path = i;
                        found = true;
                        break;
                    }
                }
                if (!found && verbose_) {
                    CTREX_WARN("ExperimentRunner: path ended before selecting "
                               << c << " dummies; using last path point.");
                }
                for (Eigen::Index j = 0; j < p_original_; ++j) {
                    if (std::abs(path(j, ind_sol_path)) > eps_) {
                        results.phi_T_mat(j, static_cast<Eigen::Index>(c - 1)) +=
                            inv_K;
                    }
                }
            }

            // Relative occurrence at the current path end
            for (Eigen::Index j = 0; j < p_original_; ++j) {
                if (std::abs(path(j, path_len - 1)) > eps_) {
                    results.Phi(j) += inv_K;
                }
            }
        }
        return results;
    }

    int K_;
    Eigen::Index p_original_;
    double eps_;
    bool parallel_;
    bool verbose_;

    /** @brief Base for per-experiment tie-break seeds (< 0 = nondeterministic). */
    long long tie_seed_base_ = -1;

    /** @brief Non-owning views of the shared design block and response
     *  (rebound by setDesign via placement new). */
    Eigen::Map<const Eigen::MatrixXcd> X_block_{nullptr, 0, 0};
    Eigen::Map<const Eigen::VectorXcd> y_{nullptr, 0};
    std::vector<ctrex::ctrex_utils::types::MatrixXcd> D_blocks_{};
    std::vector<std::unique_ptr<ctrex::ctsolvers::linear_model::lars_based::CTLARS_Solver>>
        solvers_{};
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_utils */

#endif /* CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_EXPERIMENT_RUNNER_HPP */
