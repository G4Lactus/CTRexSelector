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
 * analogue of the real-valued TRexSelector `ElasticNet` / `ElasticNetCV`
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
 * @note As in the real-valued C++ reference, the CCD engine is used only as a
 * lambda2 oracle (ridge CV), not as a T-Rex path solver — it carries no dummy
 * counting / T_stop machinery.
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

// Embedded into namespace ctrex::ml_methods::model_selection
namespace ctrex::ml_methods::model_selection {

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
    using Scalar = ct::Scalar;         ///< std::complex<double>
    using MatrixXcd = ct::MatrixXcd;
    using VectorXcd = ct::VectorXcd;
    using VectorXd = ct::VectorXd;

    /** @brief Constructs the model with a thread budget for the Eigen product of predict() (default: the
     *  budget of the library). fit() has no product that Eigen runs on a team and takes one thread.
     *  @throws std::invalid_argument if @p n_threads is below 1. */
    explicit ElasticNet(int n_threads = ctrex::utils::openmp::get_num_threads()) { set_num_threads(n_threads); }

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
     * @param n_lambda Number of grid points, >= 2 (default 100).
     * @param lambda_min_ratio lambda_min / lambda_max in (0, 1); negative (default)
     *        auto-selects glmnet's convention (1e-2 if n < p else 1e-4).
     * @param standardize Scale columns to unit population SD (default true),
     *        to unit root mean square without an intercept.
     * @param intercept Fit an unpenalized intercept by centering X and y.
     * @param max_iter Max CD sweeps per lambda, >= 1 (default 100000).
     * @param tol Convergence tolerance on the max coordinate change, positive and finite (1e-7).
     * @return This object, so that calls chain.
     */
    ElasticNet& fit(Eigen::Ref<const MatrixXcd> X,
                    Eigen::Ref<const VectorXcd> y,
                    double alpha = 1.0,
                    Eigen::Index n_lambda = 100,
                    double lambda_min_ratio = -1.0,
                    bool standardize = true,
                    bool intercept = true,
                    int max_iter = 100000,
                    double tol = 1e-7) {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        validate_inputs(X, y, alpha, max_iter, tol);
        if (n_lambda < 2) {
            throw std::invalid_argument("ElasticNet: n_lambda must be >= 2. Got: " + std::to_string(n_lambda));
        }
        if (!is_grid_ratio(lambda_min_ratio)) {
            throw std::invalid_argument(
                "ElasticNet: lambda_min_ratio must be in (0, 1) and at least " +
                ctrex::utils::text::number(std::numeric_limits<double>::min()) +
                ", or negative for the automatic one. Got: " + ctrex::utils::text::number(lambda_min_ratio));
        }
        preprocess(X, y, standardize, intercept);

        const double alpha_eff = (alpha > 1e-3) ? alpha : 1e-3;
        // yc_ is standardized (unit population SD); report lambda on glmnet's
        // original scale, i.e. internal lambda * y_scale_. The Hermitian anchor
        // max_j |x_{s,j}^H y_c| uses the adjoint, not the plain transpose.
        const VectorXd correlations = (Xs_.adjoint() * yc_).cwiseAbs();
        const double lambda_max =
            correlations.maxCoeff() /
            (static_cast<double>(n_) * alpha_eff) * y_scale_;

        // Guard the grid anchor: a constant y (or y orthogonal to X) gives
        // lambda_max == 0 up to rounding, and log(0) would poison the whole
        // grid with NaNs. The test is relative, so it holds in every unit.
        const bool orthogonal = (correlations.array() <= orthogonal_cosine * yc_.norm() *
                                                         Xs_.colwise().norm().transpose().array()).all();
        if (!ctrex::utils::fp_classify::isfinite(lambda_max) || orthogonal) {
            throw std::runtime_error(
                std::string("ElasticNet: fit(): the lambda grid anchor is degenerate, because y is ") +
                (intercept ? "constant" : "zero") + " or (nearly) orthogonal to X.");
        }

        const double lmr = (lambda_min_ratio > 0.0)
                               ? lambda_min_ratio
                               : (n_ < p_ ? 1e-2 : 1e-4);
        if (lambda_max * lmr <= 0.0) {
            throw std::invalid_argument(
                "ElasticNet: fit(): the smallest lambda of the grid underflows to 0. Got: lambda_min_ratio = " +
                ctrex::utils::text::number(lmr) + ", largest lambda = " + ctrex::utils::text::number(lambda_max));
        }

        lambdas_ = make_log_grid(lambda_max, lambda_max * lmr, n_lambda);
        solve(alpha, max_iter, tol, /*allow_early_stop=*/true);
        return *this;
    }

    /**
     * @brief Fit the elastic-net path at a caller-supplied lambda grid.
     *
     * @details The grid is sorted descending internally so warm starts remain
     * valid.
     * @return This object, so that calls chain.
     */
    ElasticNet& fit(Eigen::Ref<const MatrixXcd> X,
                    Eigen::Ref<const VectorXcd> y,
                    Eigen::Ref<const VectorXd> lambda_grid,
                    double alpha = 1.0,
                    bool standardize = true,
                    bool intercept = true,
                    int max_iter = 100000,
                    double tol = 1e-7) {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        validate_inputs(X, y, alpha, max_iter, tol);
        if (lambda_grid.size() == 0) {
            throw std::invalid_argument("ElasticNet: fit(): lambda_grid must not be empty.");
        }
        preprocess(X, y, standardize, intercept);

        lambdas_ = lambda_grid;
        std::sort(lambdas_.data(), lambdas_.data() + lambdas_.size(),
                  std::greater<double>());
        solve(alpha, max_iter, tol, /*allow_early_stop=*/false);
        return *this;
    }

    /** @brief Fit the elastic-net path at a caller-supplied lambda grid, under the name of Python. The same as the
     *  grid overload of fit().
     *  @return This object, so that calls chain. */
    ElasticNet& fit_grid(Eigen::Ref<const MatrixXcd> X,
                         Eigen::Ref<const VectorXcd> y,
                         Eigen::Ref<const VectorXd> lambda_grid,
                         double alpha = 1.0,
                         bool standardize = true,
                         bool intercept = true,
                         int max_iter = 100000,
                         double tol = 1e-7) {
        fit(X, y, lambda_grid, alpha, standardize, intercept, max_iter, tol);
        return *this;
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

    /** @brief Returns whether @p ratio gives an automatic grid that descends to a positive value: in (0, 1), or
     *  negative for the automatic ratio. A ratio of 1 or more turns the grid, and 0 (also a subnormal number, whose
     *  product with the largest lambda can be 0) empties it. */
    [[nodiscard]] static bool is_grid_ratio(double ratio) noexcept {
        return !ctrex::utils::fp_classify::isnan(ratio) &&
               (ratio < 0.0 || (ratio >= std::numeric_limits<double>::min() && ratio < 1.0));
    }

    /** @brief Predictions for new data: (X_new * beta).colwise() + a0.
     *  @throws std::invalid_argument if X_new has another number of columns than the fit, also before a fit. */
    MatrixXcd predict(Eigen::Ref<const MatrixXcd> X_new) const {
        // a release build has no size assertion of Eigen, so a product of other sizes reads outside beta_
        if (X_new.cols() != beta_.rows()) {
            throw std::invalid_argument(
                "ElasticNet: predict(): X_new must have one column per coefficient of the fit. Got: " +
                std::to_string(X_new.cols()) + " columns and " + std::to_string(beta_.rows()) + " coefficients.");
        }
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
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
    static inline Scalar soft_threshold(Scalar z, double gamma) noexcept {
        const double m = std::abs(z);
        return (m > gamma) ? (z / m) * (m - gamma) : Scalar(0.0, 0.0);
    }

    // Standardized-space coordinate descent over lambdas_; back-scales into
    // beta_ / a0_. Early-stop (auto grid only) uses glmnet's devmax/fdev rules.
    void solve(double alpha, int max_iter, double tol,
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
        // A column without variation, which preprocess() set to zero, is not swept and keeps the coefficient 0
        std::vector<Eigen::Index> varying;
        for (Eigen::Index j = 0; j < p_; ++j) {
            if (d(j) > 0.0) { varying.push_back(j); }
        }

        MatrixXcd Bs = MatrixXcd::Zero(p_, K);  // standardized-space path
        VectorXcd beta = VectorXcd::Zero(p_);   // warm-started across lambda
        VectorXcd r = yc_;                      // working residual (unit-SD y)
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

            // --- coordinate descent ------------------------------------------
            bool converged = false;
            for (int iter = 0; iter < max_iter; ++iter) {
                double max_change = 0.0;
                for (const Eigen::Index j : varying) {
                    const Scalar old_b = beta(j);
                    // z_j = x_j^H r / N + d_j * old_b (Hermitian correlation)
                    const Scalar z_j =
                        Xs_.col(j).dot(r) * inv_n + d(j) * old_b;
                    const Scalar new_b = is_ridge
                        ? z_j / (d(j) + l2)
                        : soft_threshold(z_j, l1) / (d(j) + l2);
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
        if (is_constant(yc_, y_mean_)) { yc_.setZero(); y_scale_ = 1.0; } else { yc_ /= y_scale_; }

        X_scales_ = VectorXd::Ones(p_);
        const double inv_n = 1.0 / static_cast<double>(n_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            if (is_constant(Xs_.col(j), X_means_(j))) {
                Xs_.col(j).setZero();
            } else if (standardize) {
                const double sd = std::sqrt(Xs_.col(j).squaredNorm() * inv_n);
                X_scales_(j) = sd;
                Xs_.col(j) /= sd;
            }
        }
    }

    // Whether v, a column or the response minus its mean, has no variation: at most the rounding error of the mean
    // is left, by the bound of center_response() of the solvers. With the mean 0, as without an intercept, only a
    // zero v has none.
    static bool is_constant(Eigen::Ref<const VectorXcd> v, Scalar mean) {
        const double rows = static_cast<double>(v.size());
        return v.norm() <= std::max(std::numeric_limits<double>::epsilon() * rows, 0x1p-53 * rows * std::sqrt(rows)) *
                               std::abs(mean);
    }

    static void validate_inputs(Eigen::Ref<const MatrixXcd> X,
                               Eigen::Ref<const VectorXcd> y,
                               double alpha, int max_iter, double tol) {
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
        if (ctrex::utils::fp_classify::isnan(alpha) || alpha < 0.0 || alpha > 1.0) {
            throw std::invalid_argument(
                "ElasticNet: alpha must be in [0, 1]. Got: " + ctrex::utils::text::number(alpha));
        }
        // without a sweep every coefficient stays 0
        if (max_iter < 1) {
            throw std::invalid_argument("ElasticNet: max_iter must be >= 1. Got: " + std::to_string(max_iter));
        }
        // no change lies below a tolerance of 0, and every change lies below an infinite one
        if (!ctrex::utils::fp_classify::isfinite(tol) || tol <= 0.0) {
            throw std::invalid_argument(
                "ElasticNet: tol must be positive and finite. Got: " + ctrex::utils::text::number(tol));
        }
    }

    // The grid of n_lambda >= 2 values from hi down to lo
    static VectorXd make_log_grid(double hi, double lo, Eigen::Index n_lambda) {
        VectorXd g(n_lambda);
        const double log_hi = std::log(hi);
        const double log_lo = std::log(lo);
        for (Eigen::Index i = 0; i < n_lambda; ++i) {
            const double frac =
                static_cast<double>(i) / static_cast<double>(n_lambda - 1);
            g(i) = std::exp(log_hi - frac * (log_hi - log_lo));  // descending
        }
        return g;
    }

    /// Cosine up to which a column counts as orthogonal to the response, so that nothing anchors a grid
    static constexpr double orthogonal_cosine = 100.0 * std::numeric_limits<double>::epsilon();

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
    int n_threads_ = ctrex::utils::openmp::get_num_threads();  ///< thread budget of the Eigen products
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
 * @note The 1-SE spread is computed ACROSS FOLDS (glmnet-correct SEM), not
 * along the lambda grid.
 * For ridge (alpha = 0), lambda.1se over the root mean square of the response
 * is the lambda2 of the same fit on columns of norm 1. With an intercept the
 * response and the columns are the centered ones, without one they are as given.
 */
class ElasticNetCV {
public:
    using MatrixXcd = ct::MatrixXcd;
    using VectorXcd = ct::VectorXcd;
    using VectorXd = ct::VectorXd;

    /** @brief Default constructor. */
    ElasticNetCV() = default;

    /**
     * @brief Fit K-fold CV over a glmnet-style grid using CD per fold.
     *
     * @param X Complex predictor matrix (n x p).
     * @param y Complex response vector (n).
     * @param alpha Elastic-net mixing in [0, 1]; 0 = ridge (default).
     * @param n_folds Number of folds (default 10).
     * @param n_lambda Grid size, >= 2 (default 100).
     * @param lambda_min_ratio lambda_min / lambda_max in (0, 1). Negative (default) auto-selects glmnet's rule.
     * @param seed Fold-permutation RNG seed (default 0).
     * @param standardize glmnet standardize (default true).
     * @param intercept glmnet intercept (default true).
     * @param max_iter Max CD sweeps per lambda, >= 1 (default 100000).
     * @param tol CD tolerance, positive and finite (default 1e-7).
     * @return This object, so that calls chain.
     *
     * @details A refit that the argument checks refuse leaves the earlier fit
     * as it was; a refit that throws after them leaves no fit (get_cv_min() and
     * get_cv_1se() throw, the vectors are empty, the indices and the count of
     * fits without convergence 0).
     */
    ElasticNetCV& fit(Eigen::Ref<const MatrixXcd> X,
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
        const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);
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
        if (n_lambda < 2) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): n_lambda must be >= 2. Got: " + std::to_string(n_lambda));
        }
        if (!ElasticNet::is_grid_ratio(lambda_min_ratio)) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): lambda_min_ratio must be in (0, 1) and at least " +
                ctrex::utils::text::number(std::numeric_limits<double>::min()) +
                ", or negative for the automatic one. Got: " + ctrex::utils::text::number(lambda_min_ratio));
        }
        if (max_iter < 1) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): max_iter must be >= 1. Got: " + std::to_string(max_iter));
        }
        if (!ctrex::utils::fp_classify::isfinite(tol) || tol <= 0.0) {
            throw std::invalid_argument(
                "ElasticNetCV: fit(): tol must be positive and finite. Got: " + ctrex::utils::text::number(tol));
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
                     intercept, max_iter, tol);
            lambdas_ = full.get_lambdas();
            num_nonconverged_ = full.get_num_nonconverged();
        }
        const Eigen::Index K = lambdas_.size();

        // ---- deterministic folds (portable shuffle: same folds on every
        //      platform; std::shuffle is implementation-defined) ------------
        std::vector<Eigen::Index> perm(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), Eigen::Index{0});
        std::mt19937 rng(seed);
        ctrex::utils::random::shuffle(perm.begin(), perm.end(), rng);

        std::vector<std::vector<Eigen::Index>> fold_idx(
            static_cast<std::size_t>(n_folds));
        for (Eigen::Index i = 0; i < n; ++i) {
            fold_idx[static_cast<std::size_t>(i % n_folds)]
                .push_back(perm[static_cast<std::size_t>(i)]);
        }

        ct::MatrixXd fold_mse(K, n_folds);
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
                   max_iter, tol);
            num_nonconverged_ += en.get_num_nonconverged();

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
        return *this;
    }

    // --- accessors ----------------------------------------------------------
    /** @brief Lambda grid of the cross-validation (descending). Empty before a fit. */
    const VectorXd& get_lambdas() const noexcept { return lambdas_; }

    /** @brief Mean over the folds of the squared modulus of the residual, per lambda. Empty before a fit. */
    const VectorXd& get_cv_mse() const noexcept { return cv_mse_; }

    /** @brief Standard error of that mean over the folds, per lambda. Empty before a fit. */
    const VectorXd& get_cv_sem() const noexcept { return cv_sem_; }

    /** @brief The lambda with the smallest mean error (`lambda.min`). Throws std::logic_error before a fit. */
    double get_cv_min() const { check_fitted("get_cv_min"); return lambdas_(index_min_); }

    /** @brief The largest lambda whose mean error lies within one standard error of the smallest one
     *  (`lambda.1se`). Throws std::logic_error before a fit. */
    double get_cv_1se() const { check_fitted("get_cv_1se"); return lambdas_(index_1se_); }

    /** @brief Index of get_cv_min() on the grid. 0 before a fit. */
    Eigen::Index get_index_min() const noexcept { return index_min_; }

    /** @brief Index of get_cv_1se() on the grid. 0 before a fit. */
    Eigen::Index get_index_1se() const noexcept { return index_1se_; }

    /** @brief Number of fits, one per lambda on the full data and on every fold, that stopped at max_iter without
     *  convergence. The curve and the picks then carry an error that the tolerance does not bound. 0 before a fit. */
    Eigen::Index get_num_nonconverged() const noexcept { return num_nonconverged_; }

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
        num_nonconverged_ = 0;
    }

    bool fitted_ = false;
    VectorXd lambdas_;
    VectorXd cv_mse_;
    VectorXd cv_sem_;
    Eigen::Index index_min_ = 0;
    Eigen::Index index_1se_ = 0;
    Eigen::Index num_nonconverged_ = 0;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::model_selection */

#endif /* CML_METHODS_MODEL_SELECTION_ENET_CV_CCD_HPP */
