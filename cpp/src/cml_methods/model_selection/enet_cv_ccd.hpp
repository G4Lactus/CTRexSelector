// ===================================================================================
// enet_cv_ccd.hpp
// ===================================================================================
#ifndef CML_METHODS_MODEL_SELECTION_ENET_CV_CCD_HPP
#define CML_METHODS_MODEL_SELECTION_ENET_CV_CCD_HPP
// ===================================================================================
/**
 * @file enet_cv_ccd.hpp
 *
 * @brief Complex-valued cyclic coordinate-descent (CCD) elastic-net solver for
 * the Gaussian family, plus a K-fold cross-validation wrapper — the complex
 * analogue of the real-valued TRexSelector `enet_gaussian` / `enet_cv_ccd`
 * (a glmnet-style path solver).
 *
 * @details The algorithm is glmnet's pathwise coordinate descent, complexified:
 * - The real soft-threshold `sign(z) max(|z|-g, 0)` becomes the phase-preserving
 *   complex shrinkage `S(z, g) = (z/|z|) max(|z|-g, 0)` (0 for |z| <= g).
 * - Coordinate correlations use the Hermitian inner product `x_j^H r`; in Eigen
 *   `a.dot(b)` already conjugates its first argument, so `Xs.col(j).dot(r)` is
 *   exactly `x_j^H r`.
 * - The grid anchor uses `X_s^H y_c`; residual sums of squares, column norms,
 *   deviance ratio, CV-MSE and the mixing/penalty scalars all stay REAL.
 * - The intercept back-transform uses the NON-conjugated `X_means^T beta`
 *   (a plain column-mean · coefficient sum), NOT Eigen's conjugating `.dot()`.
 *
 * @note In both the R CTrex reference and the real-valued C++ reference the CCD
 * engine is used only as a lambda2 oracle (ridge CV), not as a T-Rex path
 * solver — it carries no dummy counting / T_stop machinery.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Core>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cml_methods::model_selection
namespace ctrex::cml_methods::model_selection {

// ===================================================================================

/**
 * @brief Complex cyclic coordinate-descent elastic-net path solver (Gaussian).
 *
 * @details Solves the elastic net over a descending log-spaced lambda grid with
 * warm starts, in standardized space, and back-scales coefficients to the
 * original predictor scale. `fit()` auto-builds a glmnet-style grid; the
 * explicit-grid overload evaluates a caller-supplied sequence.
 */
class ElasticNet {
public:
    using Scalar = ctrex::cutils::types::Scalar;         ///< std::complex<double>
    using MatrixXcd = ctrex::cutils::types::MatrixXcd;
    using VectorXcd = ctrex::cutils::types::VectorXcd;
    using VectorXd = ctrex::cutils::types::VectorXd;

    /** @brief Default constructor. */
    /** @brief Constructs the model with a thread budget for the Eigen product of predict() (default: the
     *  budget of the library). fit() has no product that Eigen runs on a team and takes one thread.
     *  @throws std::invalid_argument if @p n_threads is below 1. */
    explicit ElasticNet(int n_threads = ctrex::cutils::openmp::get_num_threads()) { set_num_threads(n_threads); }

    /** @brief Sets the thread budget of the Eigen product of predict().
     *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument("ElasticNet: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief Returns the thread budget of the Eigen product of predict(). */
    [[nodiscard]] int get_num_threads() const noexcept { return n_threads_; }

    /**
     * @brief Fit the elastic-net path over an auto-generated glmnet-style grid.
     *
     * @param X Complex predictor matrix (n x p).
     * @param y Complex response vector (n).
     * @param alpha Elastic-net mixing in [0, 1]; 1 = lasso, 0 = ridge.
     * @param n_lambda Number of grid points (default 100).
     * @param lambda_min_ratio lambda_min / lambda_max; negative (default)
     *        auto-selects glmnet's convention (1e-2 if n < p else 1e-4).
     * @param standardize Scale columns to unit population SD (default true).
     * @param intercept Fit an unpenalized intercept by centering X and y.
     * @param use_strong_rule Enable the sequential strong rule (default false).
     * @param max_iter Max CD sweeps per lambda (default 100000).
     * @param tol Convergence tolerance on the max coordinate change (1e-7).
     */
    void fit(Eigen::Ref<const MatrixXcd> X,
             Eigen::Ref<const VectorXcd> y,
             double alpha = 1.0,
             Eigen::Index n_lambda = 100,
             double lambda_min_ratio = -1.0,
             bool standardize = true,
             bool intercept = true,
             bool use_strong_rule = false,
             int max_iter = 100000,
             double tol = 1e-7) {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::cutils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        validate_inputs(X, y, alpha);
        preprocess(X, y, standardize, intercept);

        const double alpha_eff = (alpha > 1e-3) ? alpha : 1e-3;
        // yc_ is standardized (unit population SD); report lambda on glmnet's
        // original scale, i.e. internal lambda * y_scale_. The Hermitian anchor
        // max_j |x_{s,j}^H y_c| uses the adjoint, not the plain transpose.
        const double lambda_max =
            (Xs_.adjoint() * yc_).cwiseAbs().maxCoeff() /
            (static_cast<double>(n_) * alpha_eff) * y_scale_;

        // Guard the grid anchor: a constant y (or y orthogonal to X) gives
        // lambda_max == 0, and log(0) would poison the whole grid with NaNs.
        if (!ctrex::cutils::fp_classify::isfinite(lambda_max) || lambda_max <= 1e-12) {
            throw std::runtime_error(
                "ElasticNet: fit(): the lambda grid anchor is degenerate, "
                "because y is constant or (nearly) orthogonal to X.");
        }

        const double lmr = (lambda_min_ratio > 0.0)
                               ? lambda_min_ratio
                               : (n_ < p_ ? 1e-2 : 1e-4);

        lambdas_ = make_log_grid(lambda_max, lambda_max * lmr, n_lambda);
        solve(alpha, use_strong_rule, max_iter, tol, /*allow_early_stop=*/true);
    }

    /**
     * @brief Fit the elastic-net path at a caller-supplied lambda grid.
     *
     * @details The grid is sorted descending internally so warm starts remain
     * valid.
     */
    void fit(Eigen::Ref<const MatrixXcd> X,
             Eigen::Ref<const VectorXcd> y,
             Eigen::Ref<const VectorXd> lambda_grid,
             double alpha = 1.0,
             bool standardize = true,
             bool intercept = true,
             bool use_strong_rule = false,
             int max_iter = 100000,
             double tol = 1e-7) {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::cutils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        validate_inputs(X, y, alpha);
        if (lambda_grid.size() == 0) {
            throw std::invalid_argument("ElasticNet: fit(): lambda_grid must not be empty.");
        }
        preprocess(X, y, standardize, intercept);

        lambdas_ = lambda_grid;
        std::sort(lambdas_.data(), lambdas_.data() + lambdas_.size(),
                  std::greater<double>());
        solve(alpha, use_strong_rule, max_iter, tol, /*allow_early_stop=*/false);
    }

    // --- accessors ----------------------------------------------------------

    /** @brief Lambda grid actually used (descending). */
    const VectorXd& get_lambdas() const noexcept { return lambdas_; }

    /** @brief Complex coefficient path in ORIGINAL predictor scale (p x n_lambda). */
    const MatrixXcd& get_coef() const noexcept { return beta_; }

    /** @brief Complex intercepts per lambda (zero if intercept=false). */
    const VectorXcd& get_intercepts() const noexcept { return a0_; }

    /** @brief Fraction of null deviance explained at each fitted lambda. */
    const VectorXd& get_dev_ratio() const noexcept { return dev_ratio_; }

    /** @brief True if every lambda reached the convergence tolerance. */
    bool get_converged() const noexcept { return num_nonconverged_ == 0; }

    /** @brief Number of lambda points that hit max_iter without converging. */
    int get_num_nonconverged() const noexcept { return num_nonconverged_; }

    /** @brief Predictions for new data: (X_new * beta).colwise() + a0. */
    MatrixXcd predict(Eigen::Ref<const MatrixXcd> X_new) const {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::cutils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        return (X_new * beta_).rowwise() + a0_.transpose();
    }

private:
    /**
     * @brief Complex soft-threshold: phase-preserving magnitude shrinkage.
     *
     * @details S(z, gamma) = (z / |z|) * max(|z| - gamma, 0). Returns 0 when
     * |z| <= gamma (which covers z == 0, since gamma >= 0), so no division by
     * zero can occur.
     */
    static inline Scalar complex_soft_threshold(Scalar z, double gamma) noexcept {
        const double m = std::abs(z);
        return (m > gamma) ? (z / m) * (m - gamma) : Scalar(0.0, 0.0);
    }

    // Standardized-space coordinate descent over lambdas_; back-scales into
    // beta_ / a0_. Early-stop (auto grid only) uses glmnet's devmax/fdev rules.
    void solve(double alpha, bool use_strong_rule, int max_iter, double tol,
               bool allow_early_stop = false) {
        constexpr double fdev = 1.0e-5;   // fractional deviance change
        constexpr double dev_max = 0.999;  // max deviance ratio

        const Eigen::Index K = lambdas_.size();
        const double inv_n = 1.0 / static_cast<double>(n_);
        const bool is_ridge = (alpha == 0.0);

        // d_j = ||x_{s,j}||^2 / N (real; == 1 for standardized columns).
        VectorXd d(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            d(j) = Xs_.col(j).squaredNorm() * inv_n;
        }

        MatrixXcd Bs = MatrixXcd::Zero(p_, K);  // standardized-space path
        VectorXcd beta = VectorXcd::Zero(p_);   // warm-started across lambda
        VectorXcd r = yc_;                      // working residual (unit-SD y)
        std::vector<char> active(static_cast<std::size_t>(p_), 0);
        num_nonconverged_ = 0;

        // Deviance ratio per fitted lambda; null deviance == n_ (yc_ unit-SD).
        dev_ratio_ = VectorXd::Zero(K);
        double rsq_prev = 0.0;
        Eigen::Index n_fit = K;

        const double inv_yscale = 1.0 / y_scale_;
        for (Eigen::Index l = 0; l < K; ++l) {
            const double lambda = lambdas_(l) * inv_yscale;
            const double l1 = lambda * alpha;
            const double l2 = lambda * (1.0 - alpha);
            const double lambda_prev =
                (l == 0) ? lambda : lambdas_(l - 1) * inv_yscale;

            // --- strong-rule active set (lasso / EN only) -------------------
            std::fill(active.begin(), active.end(), 0);
            if (use_strong_rule && !is_ridge) {
                const double thresh = alpha * (2.0 * lambda - lambda_prev);
                for (Eigen::Index j = 0; j < p_; ++j) {
                    if (d(j) <= 1e-12) continue;
                    if (std::abs(beta(j)) > 0.0) {
                        active[static_cast<std::size_t>(j)] = 1;
                        continue;
                    }
                    if (std::abs(Xs_.col(j).dot(r) * inv_n) >= thresh) {
                        active[static_cast<std::size_t>(j)] = 1;
                    }
                }
            } else {
                for (Eigen::Index j = 0; j < p_; ++j) {
                    if (d(j) > 1e-12) active[static_cast<std::size_t>(j)] = 1;
                }
            }

            // --- coordinate descent with KKT re-admission -------------------
            bool kkt_ok = false;
            while (!kkt_ok) {
                bool converged = false;
                for (int iter = 0; iter < max_iter; ++iter) {
                    double max_change = 0.0;
                    for (Eigen::Index j = 0; j < p_; ++j) {
                        if (!active[static_cast<std::size_t>(j)]) continue;
                        const Scalar old_b = beta(j);
                        // z_j = x_j^H r / N + d_j * old_b (Hermitian correlation)
                        const Scalar z_j =
                            Xs_.col(j).dot(r) * inv_n + d(j) * old_b;
                        const Scalar new_b = is_ridge
                            ? z_j / (d(j) + l2)
                            : complex_soft_threshold(z_j, l1) / (d(j) + l2);
                        const Scalar diff = new_b - old_b;
                        if (diff != Scalar(0.0, 0.0)) {
                            r.noalias() -= Xs_.col(j) * diff;
                            beta(j) = new_b;
                            max_change = std::max(
                                max_change, std::abs(diff) * std::sqrt(d(j)));
                        }
                    }
                    if (max_change < tol) { converged = true; break; }
                }
                if (!converged) ++num_nonconverged_;

                if (!use_strong_rule || is_ridge) { kkt_ok = true; break; }

                kkt_ok = true;
                for (Eigen::Index j = 0; j < p_; ++j) {
                    if (active[static_cast<std::size_t>(j)] || d(j) <= 1e-12) {
                        continue;
                    }
                    if (std::abs(Xs_.col(j).dot(r) * inv_n) > l1 + 1e-9) {
                        active[static_cast<std::size_t>(j)] = 1;
                        kkt_ok = false;
                    }
                }
            }

            Bs.col(l) = beta;

            // --- glmnet deviance-based path early-termination ---------------
            const double rsq = 1.0 - r.squaredNorm() * inv_n;  // 1 - RSS/nulldev
            dev_ratio_(l) = rsq;
            if (allow_early_stop && l > 0) {
                if (rsq > dev_max || (rsq - rsq_prev) < fdev * rsq) {
                    n_fit = l + 1;
                    break;
                }
            }
            rsq_prev = rsq;
        }

        // Truncate the path to the lambdas actually fitted (early-stop case).
        if (n_fit != K) {
            lambdas_.conservativeResize(n_fit);
            dev_ratio_.conservativeResize(n_fit);
        }
        const Eigen::Index Kfit = n_fit;

        // --- back-scale to original predictor space + intercepts ------------
        beta_.resize(p_, Kfit);
        for (Eigen::Index j = 0; j < p_; ++j) {
            beta_.row(j) = Bs.row(j).head(Kfit) * (y_scale_ / X_scales_(j));
        }
        a0_.resize(Kfit);
        for (Eigen::Index l = 0; l < Kfit; ++l) {
            // a0 = y_mean - sum_j x_mean_j * beta_j (NON-conjugated: plain
            // column-mean times coefficient, so predict() re-centers correctly).
            const Scalar mb = (X_means_.transpose() * beta_.col(l)).value();
            a0_(l) = y_mean_ - mb;
        }
    }

    // Preprocessing: center (if intercept) + standardize (if requested).
    void preprocess(Eigen::Ref<const MatrixXcd> X,
                    Eigen::Ref<const VectorXcd> y,
                    bool standardize, bool intercept) {
        n_ = X.rows();
        p_ = X.cols();

        X_means_ = intercept ? X.colwise().mean().transpose().eval()
                            : VectorXcd::Zero(p_);
        y_mean_ = intercept ? y.mean() : Scalar(0.0, 0.0);

        Xs_ = X.rowwise() - X_means_.transpose();
        yc_ = y.array() - y_mean_;

        // glmnet standardizes the response to unit population SD internally
        // (independent of the predictor standardize flag) and reports lambda on
        // the original scale. sqrt(||yc||^2 / n) is real.
        y_scale_ = std::sqrt(yc_.squaredNorm() / static_cast<double>(n_));
        if (y_scale_ > 1e-12) { yc_ /= y_scale_; } else { y_scale_ = 1.0; }

        X_scales_ = VectorXd::Ones(p_);
        if (standardize) {
            const double inv_n = 1.0 / static_cast<double>(n_);
            for (Eigen::Index j = 0; j < p_; ++j) {
                const double sd = std::sqrt(Xs_.col(j).squaredNorm() * inv_n);
                if (sd > 1e-12) { X_scales_(j) = sd; Xs_.col(j) /= sd; }
            }
        }
    }

    static void validate_inputs(Eigen::Ref<const MatrixXcd> X,
                               Eigen::Ref<const VectorXcd> y,
                               double alpha) {
        if (X.rows() != y.size()) {
            throw std::invalid_argument(
                "ElasticNet: y must have one entry per row of X. Got: " + std::to_string(y.size()) +
                " entries and " + std::to_string(X.rows()) + " rows.");
        }
        if (X.rows() < 2) {
            throw std::invalid_argument(
                "ElasticNet: the number of rows of X must be >= 2. Got: " + std::to_string(X.rows()));
        }
        // the automatic grid is anchored at the largest correlation, which a design without columns lacks
        if (X.cols() < 1) {
            throw std::invalid_argument(
                "ElasticNet: the number of columns of X must be >= 1. Got: 0");
        }
        if (ctrex::cutils::fp_classify::isnan(alpha) || alpha < 0.0 || alpha > 1.0) {
            throw std::invalid_argument(
                "ElasticNet: alpha must be in [0, 1]. Got: " + ctrex::cutils::text::number(alpha));
        }
    }

    static VectorXd make_log_grid(double hi, double lo, Eigen::Index n_lambda) {
        if (n_lambda <= 0) {
            throw std::invalid_argument("ElasticNet: n_lambda must be >= 1. Got: " + std::to_string(n_lambda));
        }
        VectorXd g(n_lambda);
        if (n_lambda == 1) { g(0) = hi; return g; }
        const double log_hi = std::log(hi);
        const double log_lo = std::log(lo);
        for (Eigen::Index i = 0; i < n_lambda; ++i) {
            const double frac =
                static_cast<double>(i) / static_cast<double>(n_lambda - 1);
            g(i) = std::exp(log_hi - frac * (log_hi - log_lo));  // descending
        }
        return g;
    }

    // --- members ------------------------------------------------------------
    Eigen::Index n_ = 0;
    Eigen::Index p_ = 0;
    MatrixXcd Xs_;       ///< centered (+ standardized) predictors
    VectorXcd yc_;       ///< centered (+ y-standardized) response
    VectorXcd X_means_;   ///< column means (zero if intercept=false)
    VectorXd X_scales_;   ///< column SDs (ones if standardize=false)
    Scalar y_mean_ = Scalar(0.0, 0.0);
    double y_scale_ = 1.0;  ///< response population SD (glmnet scaling)

    VectorXd lambdas_;    ///< grid (descending)
    MatrixXcd beta_;      ///< original-scale coefficients (p x n_lambda)
    VectorXcd a0_;        ///< intercepts (n_lambda)
    VectorXd dev_ratio_;  ///< fraction of null deviance explained per lambda
    int num_nonconverged_ = 0;
    int n_threads_ = ctrex::cutils::openmp::get_num_threads();  ///< thread budget of the Eigen products
};

// ===================================================================================

/**
 * @brief K-fold cross-validated complex elastic net (glmnet cv.glmnet analogue).
 *
 * @details Builds the lambda grid once on the full data (glmnet semantics) and
 * reuses it across folds, each solved with ElasticNet. Fold MSE is the
 * mean squared modulus of the complex residual. Reports lambda.min and
 * lambda.1se.
 *
 * @note The 1-SE spread is computed ACROSS FOLDS (glmnet-correct SEM), which
 * deliberately differs from the existing complex-ridge lambda_cv (whose 1-SE
 * spread is across the grid — an R CTrex quirk kept there for parity).
 * For ridge (alpha = 0), lambda.1se over the root mean square of the centered
 * response is the lambda2 of the same fit on centered columns of norm 1.
 */
class ElasticNetCV {
public:
    using MatrixXcd = ctrex::cutils::types::MatrixXcd;
    using VectorXcd = ctrex::cutils::types::VectorXcd;
    using VectorXd = ctrex::cutils::types::VectorXd;

    /** @brief Default constructor. */
    ElasticNetCV() = default;

    /**
     * @brief Fit K-fold CV over a glmnet-style grid using CD per fold.
     *
     * @param X Complex predictor matrix (n x p).
     * @param y Complex response vector (n).
     * @param alpha Elastic-net mixing in [0, 1]; 0 = ridge (default).
     * @param n_folds Number of folds (default 10).
     * @param n_lambda Grid size (default 100).
     * @param lambda_min_ratio Negative (default) auto-selects glmnet's rule.
     * @param seed Fold-permutation RNG seed (default 0).
     * @param standardize glmnet standardize (default true).
     * @param intercept glmnet intercept (default true).
     * @param max_iter CD sweeps per lambda (default 100000).
     * @param tol CD tolerance (default 1e-7).
     *
     * @details A refit that the argument checks refuse leaves the earlier fit
     * as it was; a refit that throws after them leaves no fit (get_cv_min() and
     * get_cv_1se() throw, the vectors are empty, the indices 0).
     */
    void fit(Eigen::Ref<const MatrixXcd> X,
             Eigen::Ref<const VectorXcd> y,
             double alpha = 0.0,
             int n_folds = 10,
             Eigen::Index n_lambda = 100,
             double lambda_min_ratio = -1.0,
             unsigned int seed = 0,
             bool standardize = true,
             bool intercept = true,
             int max_iter = 100000,
             double tol = 1e-7) {
        // One Eigen thread: Eigen splits a product by the team size, and the CV numbers are the same for
        // every thread count
        const ctrex::cutils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);
        if (X.rows() != y.size()) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): y must have one entry per row of X. Got: " + std::to_string(y.size()) +
                " entries and " + std::to_string(X.rows()) + " rows.");
        }
        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();
        if (p < 1) {
            throw std::invalid_argument("ElasticNetCV: fit(): the number of columns of X must be >= 1. Got: 0");
        }
        if (n_folds < 2) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): n_folds must be >= 2. Got: " + std::to_string(n_folds));
        }
        if (static_cast<Eigen::Index>(n_folds) > n) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): n_folds must be <= n, the number of rows of X. Got: n_folds = " +
                std::to_string(n_folds) + ", n = " + std::to_string(n));
        }
        if (n_lambda <= 0) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): n_lambda must be >= 1. Got: " + std::to_string(n_lambda));
        }
        // the fit of a fold needs two rows, and the largest test fold holds ceil(n / n_folds)
        const Eigen::Index n_train_min = n - (n + n_folds - 1) / n_folds;
        if (n_train_min < 2) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): the smallest training fold, n - ceil(n / n_folds) rows, must have >= 2 rows. "
                "Got: n = " + std::to_string(n) + ", n_folds = " + std::to_string(n_folds) + ", so " +
                std::to_string(n_train_min) + ".");
        }

        reset_fit();  // a fit that throws from here on leaves no result of an earlier fit

        // ---- full-data grid (descending), reused across folds --------------
        {
            ElasticNet full(/*n_threads=*/1);  // a fit inside the CV stays at one thread
            full.fit(X, y, alpha, n_lambda, lambda_min_ratio, standardize,
                     intercept, /*use_strong_rule=*/false, max_iter, tol);
            lambdas_ = full.get_lambdas();
        }
        const Eigen::Index K = lambdas_.size();

        // ---- deterministic folds (portable shuffle: same folds on every
        //      platform; std::shuffle is implementation-defined) ------------
        std::vector<Eigen::Index> perm(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), Eigen::Index{0});
        std::mt19937 rng(seed);
        ctrex::cutils::random::shuffle(perm.begin(), perm.end(), rng);

        std::vector<std::vector<Eigen::Index>> fold_idx(
            static_cast<std::size_t>(n_folds));
        for (Eigen::Index i = 0; i < n; ++i) {
            fold_idx[static_cast<std::size_t>(i % n_folds)]
                .push_back(perm[static_cast<std::size_t>(i)]);
        }

        Eigen::MatrixXd fold_mse(K, n_folds);
        fold_mse.setZero();

        for (int f = 0; f < n_folds; ++f) {
            const auto& test_idx = fold_idx[static_cast<std::size_t>(f)];
            const Eigen::Index n_test = static_cast<Eigen::Index>(test_idx.size());
            const Eigen::Index n_tr = n - n_test;

            std::vector<bool> in_test(static_cast<std::size_t>(n), false);
            for (Eigen::Index t : test_idx) {
                in_test[static_cast<std::size_t>(t)] = true;
            }

            MatrixXcd X_tr(n_tr, p), X_te(n_test, p);
            VectorXcd y_tr(n_tr), y_te(n_test);
            for (Eigen::Index i = 0, itr = 0, ite = 0; i < n; ++i) {
                if (in_test[static_cast<std::size_t>(i)]) {
                    X_te.row(ite) = X.row(i); y_te(ite) = y(i); ++ite;
                } else {
                    X_tr.row(itr) = X.row(i); y_tr(itr) = y(i); ++itr;
                }
            }

            // Fit CD path on the training fold at the SHARED full-data grid.
            ElasticNet en(/*n_threads=*/1);
            en.fit(X_tr, y_tr, lambdas_, alpha, standardize, intercept,
                   /*use_strong_rule=*/false, max_iter, tol);

            // Predict held-out fold; per-lambda MSE = mean squared modulus.
            const MatrixXcd preds = en.predict(X_te);  // n_test x K
            fold_mse.col(f) =
                (preds.colwise() - y_te).colwise().squaredNorm().transpose() /
                static_cast<double>(n_test);
        }

        // ---- aggregate mean + SEM across folds -----------------------------
        cv_mse_.setZero(K);
        cv_sem_.setZero(K);
        const double inv_F = 1.0 / static_cast<double>(n_folds);
        const double inv_Fminus = 1.0 / static_cast<double>(n_folds - 1);
        for (Eigen::Index k = 0; k < K; ++k) {
            const double mean = fold_mse.row(k).mean();
            cv_mse_(k) = mean;
            double var = 0.0;
            for (int f = 0; f < n_folds; ++f) {
                const double dd = fold_mse(k, f) - mean;
                var += dd * dd;
            }
            cv_sem_(k) = std::sqrt(var * inv_Fminus * inv_F);
        }

        // ---- lambda.min and lambda.1se (grid DESCENDING) -------------------
        Eigen::Index k_min = 0;
        double best = std::numeric_limits<double>::max();
        for (Eigen::Index k = 0; k < K; ++k) {
            if (cv_mse_(k) < best) { best = cv_mse_(k); k_min = k; }
        }
        index_min_ = k_min;

        const double thresh = cv_mse_(k_min) + cv_sem_(k_min);
        // Largest lambda whose mean MSE <= threshold == smallest index here.
        Eigen::Index k_1se = k_min;
        for (Eigen::Index k = 0; k < K; ++k) {
            if (cv_mse_(k) <= thresh) { k_1se = k; break; }
        }
        index_1se_ = k_1se;

        fitted_ = true;
    }

    // --- accessors ----------------------------------------------------------
    const VectorXd& get_lambdas() const noexcept { return lambdas_; }
    const VectorXd& get_cv_mse() const noexcept { return cv_mse_; }
    const VectorXd& get_cv_sem() const noexcept { return cv_sem_; }

    double get_cv_min() const { check_fitted("get_cv_min"); return lambdas_(index_min_); }
    double get_cv_1se() const { check_fitted("get_cv_1se"); return lambdas_(index_1se_); }

    Eigen::Index get_index_min() const noexcept { return index_min_; }
    Eigen::Index get_index_1se() const noexcept { return index_1se_; }

private:
    void check_fitted(const char* getter) const {
        if (!fitted_) {
            throw std::logic_error(std::string("ElasticNetCV: ") + getter + "() called before fit().");
        }
    }

    /** @brief Drops every fitted quantity, so the object reads as before a first fit. */
    void reset_fit() {
        fitted_ = false;
        lambdas_.resize(0);
        cv_mse_.resize(0);
        cv_sem_.resize(0);
        index_min_ = 0;
        index_1se_ = 0;
    }

    bool fitted_ = false;
    VectorXd lambdas_;
    VectorXd cv_mse_;
    VectorXd cv_sem_;
    Eigen::Index index_min_ = 0;
    Eigen::Index index_1se_ = 0;
};

// ===================================================================================

} /* End of namespace ctrex::cml_methods::model_selection */

#endif /* CML_METHODS_MODEL_SELECTION_ENET_CV_CCD_HPP */
