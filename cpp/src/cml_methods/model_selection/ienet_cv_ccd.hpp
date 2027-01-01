// ===================================================================================
// ienet_cv_ccd.hpp
// ===================================================================================
#ifndef CML_METHODS_MODEL_SELECTION_IENET_CV_CCD_HPP
#define CML_METHODS_MODEL_SELECTION_IENET_CV_CCD_HPP
// ===================================================================================
/**
 * @file ienet_cv_ccd.hpp
 *
 * @brief Complex informed elastic net by cyclic coordinate descent, and its
 * K-fold cross-validation, which selects lambda2 over a DIRECT grid by
 * profiling the lambda1 path. Complex port of the real-valued reference's
 * `ienet_cv_ccd` (sped-up variant) — companion of `ElasticNetCV`. The selected
 * lambda2 is stated for columns of norm 1, the unit of `CTSolverIENET` /
 * `CTSolverIENETAug`. They are centered with an intercept, and as given
 * without one.
 *
 * @details
 *   **Criterion.** `InformedElasticNet` minimizes, up to its tolerance,
 *
 *       F(beta) = 1/2 ||y_c - X_s beta||^2 + lambda1 ||beta||_1
 *                 + (lambda2/2) beta^H W beta
 *
 *   on columns of norm 1, NOT in glmnet's 1/(2n) parameterization. With an
 *   intercept (the default) y_c and the columns are centered first.
 *   CT-IENET shares its lambda2 and minimizes no criterion. The L1
 *   norm is the complex modulus sum. W = sum_m 1_m 1_m^T / p_m is the IEN
 *   group-mean penalty of `CTSolverIENET`, maintained through the O(M)
 *   complex group-sum bookkeeping sigma_m = sum_{i in G_m} beta_i (O(1) per
 *   coordinate update).
 *
 *   The coordinate update is the penalized phase-preserving soft-threshold
 *   step (Wirtinger gradient wrt conj(beta_j))
 *
 *       beta_j <- S( x_j^H r + d_j beta_j - lambda2 [(W beta)_j - W_jj beta_j],
 *                    lambda1 ) / (d_j + lambda2 W_jj) ,
 *
 *   with S(z, g) = (z/|z|) max(|z| - g, 0), whose fixed points satisfy
 *   the complex KKT conditions of F with the modified correlation
 *   c_j = x_j^H r - lambda2 (W beta)_j.
 *
 *   **The path in lambda1.** Every point of it has lambda1 > 0. At
 *   lambda1 = 0 the system is singular for p > n_train + M.
 *
 *   **CV wrapper.** `InformedElasticNetCV` transplants the speed mechanisms of
 *   `ElasticNetCV` / cv.glmnet onto the 2D (lambda2 x lambda1) scan:
 *
 *   1. GRID-ONCE: a warm-started full-data reference scan over the ascending
 *      lambda2 grid truncates each descending lambda1 path with glmnet's
 *      fdev/devmax/dfmax rules and fixes the informative lambda1 prefix per
 *      lambda2; every fold then evaluates exactly that (ragged) grid.
 *   2. WARM STARTS across lambda2: each (lambda2, lambda1_l) fit starts from
 *      the previous lambda2's solution at the same lambda1 (the CD fixed
 *      point is unchanged; only the iteration count shrinks).
 *   3. TRUNCATION: folds never fit the deviance-saturated lambda1 tail; the
 *      held-out MSE surface is constant-extended there (duplicating the last
 *      computed value, which cannot create a spurious minimum).
 *   4. SUPPORT CAP (glmnet `dfmax`): the path additionally stops once the
 *      support exceeds `dfmax_ratio * n_train`. The contrasts within the
 *      groups are rank-deficient once nnz > n_train.
 *      `get_diagnostics()` counts the lambda2 whose
 *      profiled optimum landed on a truncation edge, and says whether the
 *      returned one did.
 *
 *   Held-out MSE (mean squared modulus of the complex residual) is scored at
 *   every (lambda2, lambda1) of the fixed grid and PROFILED over lambda1:
 *
 *       cv_mse(lambda2) = min_{lambda1}  mean-fold MSE(lambda2, lambda1) .
 *
 *   `lambda.min` / `lambda.1se` are applied to the profiled curve (1se:
 *   largest lambda2 within one SE of the minimum, using the fold-SEM at the
 *   profiled lambda1). The lambda1 grid is anchored once on the full data
 *   (lambda1_max = c_max = max_j |x_{s,j}^H y_c|, shared across folds and
 *   lambda2 — cv.glmnet semantics); the lambda2 grid is anchored at the same
 *   c_max so both parameters live on the solver correlation scale.
 *
 *   **Units of y.** The lambda2 of the criterion has no unit, but c_max has the
 *   unit of y. So the grid of lambda2, and with it both picks, follow the units
 *   of y: for y times 1,000 the search covers values 1,000 times as large.
 *
 *   **Use.** The rules are options of the IEN track. Its default is the fixed
 *   lambda2 of the selector. The power of the IEN track falls with lambda2, so
 *   the one-standard-error value, the larger of the two, is no gain for the
 *   selection.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Core>

// ml_methods includes
#include <cml_methods/model_selection/lambda2_cv_diagnostics.hpp>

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
 * @brief Complex informed elastic net by coordinate descent on columns of
 * norm 1 (fixed lambda2, descending lambda1 grid, warm starts), with the
 * group-mean penalty. The columns are centered first when an intercept is fitted.
 */
class InformedElasticNet {
public:
    using Scalar = ct::Scalar;  ///< std::complex<double>

    /** @brief Constructs the model with a thread budget for the Eigen product of predict() (default: the
     *  budget of the library). fit() has no product that Eigen runs on a team and takes one thread.
     *  @throws std::invalid_argument if @p n_threads is below 1. */
    explicit InformedElasticNet(int n_threads = ctrex::utils::openmp::get_num_threads()) {
        set_num_threads(n_threads);
    }

    /** @brief Sets the thread budget of the Eigen product of predict().
     *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument(
                "InformedElasticNet: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief Returns the thread budget of the Eigen product of predict(). */
    [[nodiscard]] int get_num_threads() const noexcept { return n_threads_; }

    /**
     * @brief Fit the IEN path with the group-mean penalty (CTIENET geometry).
     *
     * @param X            Complex predictor matrix (n x p).
     * @param y            Complex response vector (n).
     * @param lambda2      Group-mean (L2) penalty weight (>= 0).
     * @param groups       0-based contiguous group ids in [0, M-1], length p.
     * @param lambda1_grid Explicit lambda1 values (> 0, any order; sorted
     *                     descending internally for warm starts).
     * @param max_iter     Max CD sweeps per lambda1, >= 1 (default 100000).
     * @param tol          Convergence tolerance on the max coordinate change
     *                     in standardized units of the unit-SD response,
     *                     positive and finite (default 1e-7).
     * @param fdev         glmnet-style path truncation: stop once the
     *                     fractional deviance gain between consecutive
     *                     lambda1 points drops below `fdev` (0 = disabled,
     *                     the default; glmnet's factory value is 1e-5).
     * @param devmax       Companion truncation rule: stop once the fraction
     *                     of null deviance explained exceeds `devmax`
     *                     (1 = disabled, the default; glmnet uses 0.999).
     *                     Truncated path columns are constant-extended with
     *                     the last computed solution; `get_num_computed()` reports
     *                     the number of genuinely fitted points.
     * @param dfmax        glmnet-style SUPPORT cap: stop once the number of
     *                     nonzero coefficients exceeds `dfmax` (negative =
     *                     disabled, the default). The trigger point itself
     *                     is retained. Same constant-extension semantics as
     *                     fdev/devmax.
     * @param intercept    Fit an unpenalized intercept by centering X and y
     *                     (default). Without one neither is centered, and the
     *                     columns are scaled to norm 1 as given.
     * @return This object, so that calls chain.
     */
    InformedElasticNet& fit(Eigen::Ref<const ct::MatrixXcd> X,
                            Eigen::Ref<const ct::VectorXcd> y,
                            double lambda2,
                            const ct::VectorXi& groups,
                            Eigen::Ref<const ct::VectorXd> lambda1_grid,
                            int max_iter = 100000,
                            double tol = 1e-7,
                            double fdev = 0.0,
                            double devmax = 1.0,
                            Eigen::Index dfmax = -1,
                            bool intercept = true) {
        // The warm start belongs to this fit alone, also when it throws
        const ct::MatrixXcd* warm = std::exchange(warm_, nullptr);
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        validate(X, y, lambda2, lambda1_grid, max_iter, tol);
        setup_group_penalty(groups, X.cols());
        preprocess(X, y, intercept);
        solve(lambda2, lambda1_grid, max_iter, tol, fdev, devmax, dfmax, warm);
        return *this;
    }

    /**
     * @brief Provide a warm-start path for the NEXT fit() call. That fit
     * clears it, also when it throws.
     *
     * @details `warm` must be on the STANDARDIZED scale (a previous
     * fit's `get_coef_std()` on the same data, e.g. at a neighboring lambda2)
     * with p rows; path point l is initialized from column min(l, cols-1),
     * so a shorter (truncated) warm path extends with its last column.
     * The matrix must stay alive through the fit() call. The CD fixed point
     * is unchanged — warm starts only shorten the iteration.
     */
    void set_warm_start(const ct::MatrixXcd* warm) noexcept { warm_ = warm; }

    // --- accessors ----------------------------------------------------------

    /** @brief lambda1 grid actually used (descending, for columns of norm 1). */
    const ct::VectorXd& get_lambda1s() const noexcept { return lambda1s_; }

    /** @brief Coefficient path in ORIGINAL predictor scale (p x n_lambda1). */
    const ct::MatrixXcd& get_coef() const noexcept { return beta_; }

    /** @brief Coefficient path on the STANDARDIZED scale
     *  (p x n_lambda1) — the scale on which the penalty acts. */
    const ct::MatrixXcd& get_coef_std() const noexcept { return beta_std_; }

    /** @brief Intercepts per lambda1 (n_lambda1), zero without an intercept. */
    const ct::VectorXcd& get_intercepts() const noexcept { return a0_; }

    /** @brief True if every lambda1 reached the convergence tolerance. */
    bool get_converged() const noexcept { return num_nonconverged_ == 0; }

    /** @brief Number of lambda1 points that hit `max_iter`. */
    int get_num_nonconverged() const noexcept { return num_nonconverged_; }

    /** @brief Total CD sweeps of the last fit (diagnostic). */
    long get_num_sweeps() const noexcept { return num_sweeps_; }

    /** @brief Number of lambda1 points genuinely fitted (== grid size unless
     *  the fdev/devmax/dfmax rules truncated the path). */
    Eigen::Index get_num_computed() const noexcept { return num_computed_; }

    /** @brief True if the fitted prefix ended on the `dfmax` support cap
     *  rather than on a deviance rule or the end of the grid. */
    bool is_stopped_on_dfmax() const noexcept { return stopped_on_dfmax_; }

    /** @brief Returns whether @p v, a column or the response minus its @p mean, has no variation: at most the
     *  rounding error of the mean is left, by the bound of center_response() of the solvers. With the mean 0, as
     *  without an intercept, only a zero vector has none. */
    [[nodiscard]] static bool is_constant(Eigen::Ref<const ct::VectorXcd> v, Scalar mean) {
        const double rows = static_cast<double>(v.size());
        return v.norm() <= std::max(std::numeric_limits<double>::epsilon() * rows, 0x1p-53 * rows * std::sqrt(rows)) *
                               std::abs(mean);
    }

    /** @brief Predictions for new data: (X_new * beta).colwise() + a0.
     *  @throws std::invalid_argument if X_new has another number of columns than the fit, also before a fit. */
    ct::MatrixXcd predict(Eigen::Ref<const ct::MatrixXcd> X_new) const {
        // a release build has no size assertion of Eigen, so a product of other sizes reads outside beta_
        if (X_new.cols() != beta_.rows()) {
            throw std::invalid_argument(
                "InformedElasticNet: predict(): X_new must have one column per coefficient of the fit. Got: " +
                std::to_string(X_new.cols()) + " columns and " + std::to_string(beta_.rows()) + " coefficients.");
        }
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        return (X_new * beta_).rowwise() + a0_.transpose();
    }

private:
    // ---- penalty configuration ---------------------------------------------

    void setup_group_penalty(const ct::VectorXi& groups, Eigen::Index p) {
        if (groups.size() != p) {
            throw std::invalid_argument(
                "InformedElasticNet: groups must have one entry per column of X. Got: " +
                std::to_string(groups.size()) + " entries and " + std::to_string(p) + " columns.");
        }
        const int M = groups.size() > 0 ? groups.maxCoeff() + 1 : 0;
        if (M <= 0) {
            throw std::invalid_argument(
                "InformedElasticNet: the group ids must run from 0 to M - 1 without gaps. "
                "No column has an id >= 0.");
        }
        std::vector<double> psz(static_cast<std::size_t>(M), 0.0);
        for (Eigen::Index j = 0; j < p; ++j) {
            const int m = groups(j);
            if (m < 0) {
                throw std::invalid_argument(
                    "InformedElasticNet: the group ids must run from 0 to M - 1 without gaps. Got: id = " +
                    std::to_string(m) + ", M = " + std::to_string(M));
            }
            psz[static_cast<std::size_t>(m)] += 1.0;
        }
        for (double s : psz) {
            if (s <= 0.0) {
                throw std::invalid_argument(
                    "InformedElasticNet: the group ids must run from 0 to M - 1 without gaps. "
                    "An id has no member.");
            }
        }
        group_of_.assign(static_cast<std::size_t>(p), 0);
        for (Eigen::Index j = 0; j < p; ++j) {
            group_of_[static_cast<std::size_t>(j)] = groups(j);
        }
        inv_pm_.resize(static_cast<std::size_t>(M));
        for (int m = 0; m < M; ++m) {
            inv_pm_[static_cast<std::size_t>(m)] =
                1.0 / psz[static_cast<std::size_t>(m)];
        }
    }

    // ---- preprocessing: center (if intercept) + column-L2-normalize ---------
    //
    // The response is additionally scaled to unit population SD INTERNALLY:
    // with beta~ = beta_s / y_scale and lambda1~ = lambda1 / y_scale the
    // problem is an exact reparameterization with the SAME lambda2 (the
    // quadratic terms scale together), so the reported lambda2 remains on the
    // scale of the unscaled y while the CD tolerance acts in unit-SD units.
    void preprocess(Eigen::Ref<const ct::MatrixXcd> X,
                    Eigen::Ref<const ct::VectorXcd> y, bool intercept) {
        n_ = X.rows();
        p_ = X.cols();

        X_means_ = intercept ? X.colwise().mean().transpose().eval()
                            : ct::VectorXcd::Zero(p_);
        y_mean_ = intercept ? y.mean() : Scalar(0.0, 0.0);

        Xs_ = X.rowwise() - X_means_.transpose();
        X_scales_ = ct::VectorXd::Ones(p_);
        varying_.clear();
        for (Eigen::Index j = 0; j < p_; ++j) {
            if (is_constant(Xs_.col(j), X_means_(j))) { Xs_.col(j).setZero(); continue; }
            varying_.push_back(j);
            X_scales_(j) = Xs_.col(j).norm();
            Xs_.col(j) /= X_scales_(j);
        }

        yc_ = y.array() - y_mean_;
        y_scale_ = std::sqrt(yc_.squaredNorm() / static_cast<double>(n_));
        if (is_constant(yc_, y_mean_)) { yc_.setZero(); y_scale_ = 1.0; } else { yc_ /= y_scale_; }
    }

    // ---- pathwise CD core ---------------------------------------------------

    void solve(double lambda2, Eigen::Ref<const ct::VectorXd> grid, int max_iter,
               double tol, double fdev, double devmax, Eigen::Index dfmax, const ct::MatrixXcd* warm) {
        lambda1s_ = grid;
        std::sort(lambda1s_.data(), lambda1s_.data() + lambda1s_.size(),
                  std::greater<double>());
        const Eigen::Index K1 = lambda1s_.size();

        // d_j = ||x_{s,j}||^2 (== 1 after normalization; kept general).
        ct::VectorXd d(p_);
        for (Eigen::Index j = 0; j < p_; ++j) {
            d(j) = Xs_.col(j).squaredNorm();
        }

        ct::VectorXcd beta = ct::VectorXcd::Zero(p_);  // internal scale
        ct::VectorXcd r = yc_;
        beta_std_.setZero(p_, K1);
        num_nonconverged_ = 0;
        num_sweeps_ = 0;
        num_computed_ = K1;
        stopped_on_dfmax_ = false;
        const bool allow_early_stop = (fdev > 0.0) || (devmax < 1.0);
        const bool allow_dfmax_stop = (dfmax >= 0);
        double rsq_prev = 0.0;
        if (warm != nullptr && (warm->rows() != p_ || warm->cols() == 0)) {
            throw std::invalid_argument(
                "InformedElasticNet: the warm-start matrix must be p x k with k >= 1, on "
                "the standardized scale of the solver.");
        }

        // penalty state: the complex group sums
        std::vector<Scalar> sigma(inv_pm_.size(), Scalar(0.0, 0.0));

        const auto pen_grad_excl = [&](Eigen::Index j) -> Scalar {
            // lambda2 * [(W beta)_j - W_jj beta_j]
            const auto m = static_cast<std::size_t>(
                group_of_[static_cast<std::size_t>(j)]);
            return lambda2 * (sigma[m] - beta(j)) * inv_pm_[m];
        };
        const auto pen_diag = [&](Eigen::Index j) -> double {
            const auto m = static_cast<std::size_t>(
                group_of_[static_cast<std::size_t>(j)]);
            return lambda2 * inv_pm_[m];
        };
        const auto pen_update = [&](Eigen::Index j, Scalar delta) {
            sigma[static_cast<std::size_t>(
                group_of_[static_cast<std::size_t>(j)])] += delta;
        };

        // one coordinate update; returns the standardized |change|.
        const auto update_coord = [&](Eigen::Index j, double l1) -> double {
            const Scalar old_b = beta(j);
            // z_j = x_j^H r + d_j old_b - pen (Eigen .dot conjugates its
            // first argument, so col(j).dot(r) is exactly x_j^H r).
            const Scalar z =
                Xs_.col(j).dot(r) + d(j) * old_b - pen_grad_excl(j);
            const Scalar new_b =
                soft_threshold(z, l1) / (d(j) + pen_diag(j));
            const Scalar diff = new_b - old_b;
            if (diff != Scalar(0.0, 0.0)) {
                r.noalias() -= Xs_.col(j) * diff;
                beta(j) = new_b;
                pen_update(j, diff);
                return std::abs(diff) * std::sqrt(d(j));
            }
            return 0.0;
        };

        // Inner-loop support buffer, hoisted out of the path loop: the
        // active set is rebuilt every outer sweep, but the allocation is not.
        std::vector<Eigen::Index> active;
        active.reserve(static_cast<std::size_t>(p_));

        const double inv_yscale = 1.0 / y_scale_;
        for (Eigen::Index l = 0; l < K1; ++l) {
            const double l1 = lambda1s_(l) * inv_yscale;  // internal scale

            // Warm start: initialize this path point from the caller-provided
            // neighboring-lambda2 solution at the SAME lambda1 (column
            // min(l, cols-1)); residual and penalty state are rebuilt to
            // match. The fixed point is unchanged — only the iteration count
            // shrinks.
            if (warm != nullptr) {
                const Eigen::Index wl = std::min(l, warm->cols() - 1);
                beta.setZero();
                for (const Eigen::Index j : varying_) { beta(j) = (*warm)(j, wl) * inv_yscale; }
                // Residual rebuilt via level-1 column ops, NOT a GEMV: a
                // threaded BLAS gemv is not run-to-run deterministic at the
                // ULP level, and this feeds the CD iteration (would break
                // the same-seed => identical-curves contract of the CV
                // wrapper).
                r = yc_;
                for (Eigen::Index j = 0; j < p_; ++j) {
                    if (beta(j) != Scalar(0.0, 0.0)) {
                        r.noalias() -= Xs_.col(j) * beta(j);
                    }
                }
                std::fill(sigma.begin(), sigma.end(), Scalar(0.0, 0.0));
                for (Eigen::Index j = 0; j < p_; ++j) {
                    if (beta(j) != Scalar(0.0, 0.0)) {
                        sigma[static_cast<std::size_t>(group_of_[
                            static_cast<std::size_t>(j)])] += beta(j);
                    }
                }
            }

            // Full sweeps with an inner active-set loop (glmnet's covariance-
            // free scheme without the strong rule): a full sweep both makes
            // progress and certifies the KKT conditions at the fixed point.
            bool converged = false;
            int it = 0;
            while (it < max_iter) {
                double max_change = 0.0;
                // a column without variation is not swept and keeps the coefficient 0
                for (const Eigen::Index j : varying_) {
                    max_change = std::max(max_change, update_coord(j, l1));
                }
                ++it;
                if (max_change < tol) { converged = true; break; }

                // inner loop on the current support
                active.clear();
                for (Eigen::Index j = 0; j < p_; ++j) {
                    if (beta(j) != Scalar(0.0, 0.0)) { active.push_back(j); }
                }
                while (it < max_iter) {
                    double mc = 0.0;
                    for (Eigen::Index j : active) {
                        mc = std::max(mc, update_coord(j, l1));
                    }
                    ++it;
                    if (mc < tol) { break; }
                }
            }
            if (!converged && it >= max_iter) { ++num_nonconverged_; }
            num_sweeps_ += it;

            beta_std_.col(l) = beta * y_scale_;  // solver (unscaled-y) scale

            // glmnet path truncation (only when fdev/devmax/dfmax are armed).
            // Null deviance == n (yc_ has unit population SD). Truncated
            // columns are constant-extended with this solution.
            const double rsq = 1.0 - r.squaredNorm() / static_cast<double>(n_);
            const bool dev_stop = allow_early_stop && l > 0 &&
                (rsq > devmax || (rsq - rsq_prev) < fdev * rsq);
            const bool df_stop = allow_dfmax_stop &&
                (beta.array().abs() != 0.0).count() > dfmax;
            if (dev_stop || df_stop) {
                num_computed_ = l + 1;
                stopped_on_dfmax_ = df_stop && !dev_stop;
                for (Eigen::Index ll = l + 1; ll < K1; ++ll) {
                    beta_std_.col(ll) = beta_std_.col(l);
                }
                break;
            }
            rsq_prev = rsq;
        }

        // back-scale to original predictor space + intercepts
        beta_.resize(p_, K1);
        for (Eigen::Index j = 0; j < p_; ++j) {
            beta_.row(j) = beta_std_.row(j) / X_scales_(j);
        }
        a0_.resize(K1);
        for (Eigen::Index l = 0; l < K1; ++l) {
            // a0 = y_mean - sum_j x_mean_j * beta_j (NON-conjugated: plain
            // column-mean times coefficient, so predict() re-centers
            // correctly; Eigen's .dot() would conjugate).
            const Scalar mb = (X_means_.transpose() * beta_.col(l)).value();
            a0_(l) = y_mean_ - mb;
        }
    }

    static void validate(Eigen::Ref<const ct::MatrixXcd> X,
                         Eigen::Ref<const ct::VectorXcd> y,
                         double lambda2,
                         Eigen::Ref<const ct::VectorXd> grid, int max_iter, double tol) {
        if (X.rows() != y.size()) {
            throw std::invalid_argument(
                "InformedElasticNet: y must have one entry per row of X. Got: " + std::to_string(y.size()) +
                " entries and " + std::to_string(X.rows()) + " rows.");
        }
        if (X.rows() < 2) {
            throw std::invalid_argument(
                "InformedElasticNet: the number of rows of X must be >= 2. Got: " + std::to_string(X.rows()));
        }
        if (ctrex::utils::fp_classify::isnan(lambda2) || lambda2 < 0.0) {
            throw std::invalid_argument(
                "InformedElasticNet: lambda2 must be >= 0. Got: " + ctrex::utils::text::number(lambda2));
        }
        if (grid.size() == 0) {
            throw std::invalid_argument("InformedElasticNet: lambda1_grid must not be empty.");
        }
        if (grid.minCoeff() <= 0.0) {
            throw std::invalid_argument(
                "InformedElasticNet: every lambda1 must be > 0, because the problem at lambda1 = 0 is "
                "ill-posed for p > n. Got: " + ctrex::utils::text::number(grid.minCoeff()));
        }
        // without a sweep every coefficient stays at its start
        if (max_iter < 1) {
            throw std::invalid_argument(
                "InformedElasticNet: max_iter must be >= 1. Got: " + std::to_string(max_iter));
        }
        // no change lies below a tolerance of 0, and every change lies below an infinite one
        if (!ctrex::utils::fp_classify::isfinite(tol) || tol <= 0.0) {
            throw std::invalid_argument(
                "InformedElasticNet: tol must be positive and finite. Got: " + ctrex::utils::text::number(tol));
        }
    }

    /** @brief Complex soft-threshold: phase-preserving magnitude shrinkage.
     *  S(z, gamma) = (z / |z|) max(|z| - gamma, 0); 0 for |z| <= gamma. */
    static inline Scalar soft_threshold(Scalar z, double gamma) noexcept {
        const double m = std::abs(z);
        return (m > gamma) ? (z / m) * (m - gamma) : Scalar(0.0, 0.0);
    }

    // --- members ------------------------------------------------------------
    Eigen::Index n_ = 0;
    Eigen::Index p_ = 0;
    ct::MatrixXcd Xs_;
    ct::VectorXcd yc_;
    ct::VectorXcd X_means_;
    ct::VectorXd X_scales_;
    Scalar y_mean_ = Scalar(0.0, 0.0);
    double y_scale_ = 1.0;

    std::vector<Eigen::Index> varying_;  ///< the columns with variation, ascending
    std::vector<int> group_of_;
    std::vector<double> inv_pm_;

    ct::VectorXd lambda1s_;
    ct::MatrixXcd beta_;      ///< original scale (p x K1)
    ct::MatrixXcd beta_std_;  ///< standardized scale (p x K1)
    ct::VectorXcd a0_;
    Eigen::Index num_computed_ = 0;  ///< genuinely fitted path length
    long num_sweeps_ = 0;
    int num_nonconverged_ = 0;
    int n_threads_ = ctrex::utils::openmp::get_num_threads();  ///< thread budget of the Eigen products
    bool stopped_on_dfmax_ = false;

    /// Optional warm-start path (standardized scale) for the next fit();
    /// non-owning, cleared by that fit. See set_warm_start().
    const ct::MatrixXcd* warm_ = nullptr;
};

// ===================================================================================

/**
 * @brief K-fold cross-validated lambda2 selection for the complex Informed
 * Elastic Net via the CCD `InformedElasticNet` engine: per lambda2 candidate
 * the full lambda1 path is fitted per fold and profiled out. The picks follow
 * the units of y (see the head of this file).
 */
class InformedElasticNetCV {
public:
    using Scalar = ct::Scalar;

    /** @brief Coordinate-descent tolerance of the tuner. The CV compares predictions on a grid, which needs
     *  fewer digits than a reported path: the fit() of InformedElasticNet keeps 1e-7 (reference: 1e-4). */
    static constexpr double default_tolerance = 1e-4;

    /** @brief Default constructor. */
    InformedElasticNetCV() = default;

    /**
     * @brief Fit K-fold CV with the group-mean penalty (CTIENET geometry).
     *
     * @param X                 Complex predictor matrix (n x p).
     * @param y                 Complex response vector (n).
     * @param groups            0-based contiguous group ids, length p.
     * @param n_folds           Number of folds (default 10).
     * @param n_lambda2         lambda2 grid size, >= 2 (default 100, as in
     *                          the real-valued reference). The scan is
     *                          warm-started across lambda2.
     * @param lambda2_ratio     Grid spans `[l2_max / ratio, l2_max]` with
     *                          l2_max = c_max = max_j |x_{s,j}^H y_c|,
     *                          finite and > 1 (default 1e4).
     * @param n_lambda1         lambda1 path length, >= 2 (default 40, as in
     *                          the real-valued reference). lambda1 is a
     *                          NUISANCE parameter: the best one counts for
     *                          each lambda2.
     * @param lambda1_min_ratio lambda1_min / lambda1_max in (0, 1). Negative
     *                          (default) selects 1e-2 in BOTH dimensional regimes —
     *                          deliberately not glmnet's n-vs-p rule, since
     *                          lambda1 is profiled out rather than reported
     *                          and the deep tail only spends grid points
     *                          where the CV profile never looks.
     * @param seed              Fold-permutation seed (default 0).
     * @param max_iter          Max CD sweeps per lambda1, >= 1 (default 100000).
     * @param tol               CD tolerance, positive and finite (default
     *                          default_tolerance).
     * @param dfmax_ratio       Support cap as a fraction of the (smallest)
     *                          fold training size: the reference scan stops
     *                          each lambda1 path at the first point with
     *                          nnz > dfmax_ratio * n_train (default 0.8;
     *                          <= 0 disables the cap).
     * @param intercept         Fit an unpenalized intercept by centering X and
     *                          y, on the full data and in every fold (default).
     *                          Without one neither is centered.
     * @return This object, so that calls chain.
     *
     * @details Every fit drops the earlier fit first. A fit that throws, wherever it
     * does, leaves the object as before a first fit (get_cv_min() and the profiled
     * getters throw, the vectors are empty).
     */
    InformedElasticNetCV& fit(Eigen::Ref<const ct::MatrixXcd> X,
                              Eigen::Ref<const ct::VectorXcd> y,
                              const ct::VectorXi& groups,
                              int n_folds = 10,
                              Eigen::Index n_lambda2 = 100,
                              double lambda2_ratio = 1e4,
                              Eigen::Index n_lambda1 = 40,
                              double lambda1_min_ratio = -1.0,
                              unsigned int seed = 0,
                              int max_iter = 100000,
                              double tol = default_tolerance,
                              double dfmax_ratio = 0.8,
                              bool intercept = true) {
        reset_fit();
        try {
            groups_ = groups;
            run_cv(X, y, n_folds, n_lambda2, lambda2_ratio, n_lambda1,
                  lambda1_min_ratio, seed, max_iter, tol, dfmax_ratio, intercept);
        } catch (...) {
            reset_fit();  // the grids and the path lengths are written before the fits that can throw
            throw;
        }
        return *this;
    }

    // --- accessors ----------------------------------------------------------

    /** @brief lambda2 grid that was searched (ascending, for columns of norm 1). */
    const ct::VectorXd& get_lambdas() const noexcept { return lambdas_; }

    /** @brief Profiled mean CV-MSE per lambda2 (min over the lambda1 path). */
    const ct::VectorXd& get_cv_mse() const noexcept { return cv_mse_; }

    /** @brief SEM of the CV-MSE mean at the profiled lambda1, per lambda2. */
    const ct::VectorXd& get_cv_sem() const noexcept { return cv_sem_; }

    /** @brief lambda2 minimising the profiled CV-MSE (`lambda.min`),
     *  directly consumable by CTSolverIENET / CTSolverIENETAug. */
    double get_cv_min() const { check_fitted("get_cv_min"); return lambdas_(index_min_); }

    /** @brief Largest lambda2 within one SE of the CV-min (`lambda.1se`). */
    double get_cv_1se() const { check_fitted("get_cv_1se"); return lambdas_(index_1se_); }

    /** @brief Index of the lambda2 minimising the profiled CV-MSE. */
    Eigen::Index get_index_min() const noexcept { return index_min_; }

    /** @brief Index of the largest lambda2 within one SE of the minimum. */
    Eigen::Index get_index_1se() const noexcept { return index_1se_; }

    /** @brief Shared lambda1 path (descending, for columns of norm 1). */
    const ct::VectorXd& get_lambda1s() const noexcept { return lambda1s_; }

    /** @brief Profiled lambda1 (argmin of the path CV-MSE) per lambda2. */
    const ct::VectorXd& get_lambda1_profile() const noexcept {
        return lambda1_profile_;
    }

    /** @brief Profiled lambda1 that belongs to get_cv_min(). Throws std::logic_error before a fit. */
    double get_lambda1_at_min() const {
        check_fitted("get_lambda1_at_min");
        return lambda1_profile_(index_min_);
    }

    /** @brief Profiled lambda1 that belongs to get_cv_1se(). Throws std::logic_error before a fit. */
    double get_lambda1_at_1se() const {
        check_fitted("get_lambda1_at_1se");
        return lambda1_profile_(index_1se_);
    }

    /** @brief Full mean CV-MSE surface (n_lambda2 x n_lambda1). */
    const ct::MatrixXd& get_cv_mse_full() const noexcept {
        return cv_mse_full_;
    }

    /** @brief Genuinely fitted lambda1 prefix length per lambda2, as decided
     *  once by the full-data reference scan (fdev/devmax/dfmax). Entries
     *  below `get_lambda1s().size()` mark a truncated path whose MSE row is
     *  constant-extended. */
    const ct::VectorXi& get_path_lengths() const noexcept {
        return path_lengths_;
    }

    /** @brief Number of fits, one per lambda1 and lambda2 on the full data and on every fold, that stopped at
     *  max_iter without convergence. The surface and the picks then carry an error that the tolerance does not
     *  bound. 0 before a fit. */
    Eigen::Index get_num_nonconverged() const noexcept { return num_nonconverged_; }

    /** @brief The tuner health record of one pick: that of get_cv_1se() (default) or, with
     *  @p one_se = false, that of get_cv_min(). `seconds` is the caller's to fill (this class
     *  does not time itself). Before a fit and after one that threw it is the record of no run. */
    Lambda2CVDiagnostics get_diagnostics(bool one_se = true) const {
        if (!fitted_) { return {}; }
        const Eigen::Index pick = one_se ? index_1se_ : index_min_;
        Lambda2CVDiagnostics d;
        d.ran = true;
        d.num_profile_at_edge = num_profile_at_edge_;
        d.profile_at_edge = profile_at_edge_[static_cast<std::size_t>(pick)];
        d.profile_at_support_cap = d.profile_at_edge && stopped_on_cap_[static_cast<std::size_t>(pick)];
        d.support_cap = support_cap_;
        d.dfmax_ratio = dfmax_ratio_;
        d.low_dimensional = low_dimensional_;
        d.num_nonconverged = num_nonconverged_;
        record_grid_pick(d, pick, lambdas_.size());
        return d;
    }

private:
    void run_cv(Eigen::Ref<const ct::MatrixXcd> X,
               Eigen::Ref<const ct::VectorXcd> y,
               int n_folds, Eigen::Index n_lambda2, double lambda2_ratio,
               Eigen::Index n_lambda1, double lambda1_min_ratio,
               unsigned int seed, int max_iter, double tol,
               double dfmax_ratio, bool intercept) {
        // One Eigen thread for both fits: Eigen splits a product by the team size, and the CV numbers are
        // the same for every thread count
        const ctrex::utils::openmp::EigenThreadBudgetGuard one_eigen_thread(1);
        if (X.rows() != y.size()) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): y must have one entry per row of X. Got: " +
                std::to_string(y.size()) + " entries and " + std::to_string(X.rows()) + " rows.");
        }
        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();
        // the grids are anchored at the largest correlation, which a design without columns lacks
        if (p < 1) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): the number of columns of X must be >= 1. Got: 0");
        }
        if (n_folds < 2) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): n_folds must be >= 2. Got: " + std::to_string(n_folds));
        }
        if (static_cast<Eigen::Index>(n_folds) > n) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): n_folds must be <= n, the number of rows of X. Got: n_folds = " +
                std::to_string(n_folds) + ", n = " + std::to_string(n));
        }
        if (n_lambda2 < 2 || n_lambda1 < 2) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): n_lambda1 and n_lambda2 must be >= 2. Got: n_lambda1 = " +
                std::to_string(n_lambda1) + ", n_lambda2 = " + std::to_string(n_lambda2));
        }
        // a ratio of 1 puts every value of a grid on one point, and one on the other side of 1 turns the grid
        if (!ctrex::utils::fp_classify::isfinite(lambda2_ratio) || lambda2_ratio <= 1.0) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): lambda2_ratio must be finite and > 1. Got: " +
                ctrex::utils::text::number(lambda2_ratio));
        }
        // a subnormal ratio counts as 0: its product with the largest lambda1 can be 0
        if (ctrex::utils::fp_classify::isnan(lambda1_min_ratio) || lambda1_min_ratio >= 1.0 ||
            (lambda1_min_ratio >= 0.0 && lambda1_min_ratio < std::numeric_limits<double>::min())) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): lambda1_min_ratio must be in (0, 1) and at least " +
                ctrex::utils::text::number(std::numeric_limits<double>::min()) +
                ", or negative for the automatic one. Got: " + ctrex::utils::text::number(lambda1_min_ratio));
        }
        if (max_iter < 1) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): max_iter must be >= 1. Got: " + std::to_string(max_iter));
        }
        if (!ctrex::utils::fp_classify::isfinite(tol) || tol <= 0.0) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): tol must be positive and finite. Got: " +
                ctrex::utils::text::number(tol));
        }
        // The fit of a fold needs two rows. Round-robin assignment gives a
        // largest test fold of ceil(n / n_folds); the support cap below is
        // sized on the same smallest training fold.
        const Eigen::Index n_test_max = (n + n_folds - 1) / n_folds;
        const Eigen::Index n_train_min = n - n_test_max;
        if (n_train_min < 2) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): the smallest training fold, n - ceil(n / n_folds) rows, must have "
                ">= 2 rows. Got: n = " + std::to_string(n) + ", n_folds = " + std::to_string(n_folds) + ", so " +
                std::to_string(n_train_min) + ".");
        }

        // ---- full-data anchor c_max = max |x_s^H y_c| -----------------------
        // Centered Hermitian correlation without materializing the centered
        // matrix: (x_j - m_j 1)^H (y - y_bar 1) = x_j^H y - n conj(m_j) y_bar.
        // Without an intercept both means count as zero.
        double c_max = 0.0;
        {
            const ct::VectorXcd X_means = intercept ? X.colwise().mean().transpose().eval()
                                                : ct::VectorXcd::Zero(p);
            const Scalar y_mean = intercept ? y.mean() : Scalar(0.0, 0.0);
            ct::VectorXd X_scales =
                (X.colwise().squaredNorm().transpose().real()
                 - static_cast<double>(n) * X_means.cwiseAbs2())
                    .cwiseMax(0.0)
                    .cwiseSqrt();
            ct::VectorXcd Xty = X.adjoint() * y;
            Xty -= static_cast<double>(n) * y_mean * X_means.conjugate();
            const ct::VectorXcd y_c = y.array() - y_mean;
            for (Eigen::Index j = 0; j < p; ++j) {
                const ct::VectorXcd centered = X.col(j).array() - X_means(j);
                if (InformedElasticNet::is_constant(centered, X_means(j))) {
                    // A constant column anchors nothing: what is left of it is rounding
                    X_scales(j) = 1.0;
                    Xty(j) = Scalar(0.0, 0.0);
                } else if (centered.norm() < 0x1p-10 * X.col(j).norm()) {
                    // The two differences above cancel for a large mean, so the centered column itself is read
                    X_scales(j) = centered.norm();
                    Xty(j) = centered.dot(y_c);
                }
            }
            c_max = (Xty.cwiseAbs().cwiseQuotient(X_scales)).maxCoeff();
            // Relative to y, so the test holds in every unit
            if (InformedElasticNet::is_constant(y_c, y_mean) || c_max <= orthogonal_cosine * y_c.norm()) {
                c_max = 0.0;
            }
        }
        if (!ctrex::utils::fp_classify::isfinite(c_max) || c_max == 0.0) {
            throw std::runtime_error(
                std::string("InformedElasticNetCV: fit(): the lambda grid anchor is degenerate, because y is ") +
                (intercept ? "constant" : "zero") + " or (nearly) orthogonal to X.");
        }

        // ---- lambda2 grid (ascending) and shared lambda1 path (descending) -
        lambdas_.resize(n_lambda2);
        {
            const double log_hi = std::log10(c_max);
            const double log_lo = std::log10(c_max / lambda2_ratio);
            for (Eigen::Index i = 0; i < n_lambda2; ++i) {
                lambdas_(i) = std::pow(
                    10.0, log_lo + (log_hi - log_lo)
                              * static_cast<double>(i)
                              / static_cast<double>(n_lambda2 - 1));
            }
        }

        // ---- support cap (glmnet dfmax) + dimensional regime ---------------
        // Sized on the SMALLEST fold training set: the reference scan only
        // decides path lengths, but those lengths are consumed by the folds,
        // whose active-set systems become rank-deficient at their own
        // n_train (n_train_min, computed with the checks above).

        // A huge ratio stops at the largest int, the bound of the group ids and so of p
        const Eigen::Index dfmax =
            (dfmax_ratio > 0.0)
                ? std::max<Eigen::Index>(
                      1, static_cast<Eigen::Index>(
                             std::min(dfmax_ratio * static_cast<double>(n_train_min),
                                      static_cast<double>(std::numeric_limits<int>::max()))))
                : Eigen::Index{-1};

        // LOW-DIMENSIONAL regime: if p <= dfmax the cap is structurally
        // INERT (the support can never exceed p) and only the deviance rules
        // truncate.
        low_dimensional_ = (dfmax < 0) || (p <= dfmax);
        support_cap_ = dfmax;
        dfmax_ratio_ = dfmax_ratio;

        // lambda1 range: DELIBERATELY NOT glmnet's (n < p ? 1e-2 : 1e-4)
        // rule — lambda1 is profiled out rather than reported, so the deep
        // tail only spends grid points where the CV profile never looks (see
        // the class doc; the reference's measurements found the deep range
        // slower AND less accurate at fixed grid size).
        const double l1mr =
            (lambda1_min_ratio > 0.0) ? lambda1_min_ratio : default_lambda1_min_ratio;
        if (c_max / lambda2_ratio <= 0.0 || c_max * l1mr <= 0.0) {
            throw std::invalid_argument(
                "InformedElasticNetCV: fit(): the smallest value of a grid underflows to 0. Got: lambda2_ratio = " +
                ctrex::utils::text::number(lambda2_ratio) + ", lambda1_min_ratio = " +
                ctrex::utils::text::number(l1mr) + ", largest value = " + ctrex::utils::text::number(c_max));
        }

        lambda1s_.resize(n_lambda1);
        {
            const double log_hi = std::log(c_max);
            const double log_lo = std::log(c_max * l1mr);
            for (Eigen::Index i = 0; i < n_lambda1; ++i) {
                lambda1s_(i) = std::exp(
                    log_hi - (log_hi - log_lo)
                                 * static_cast<double>(i)
                                 / static_cast<double>(n_lambda1 - 1));
            }
        }
        const Eigen::Index K2 = n_lambda2, K1 = n_lambda1;

        // ---- deterministic folds (identical scheme to ElasticNetCV;
        //      portable shuffle, same folds on every platform) --------------
        std::vector<Eigen::Index> perm(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), Eigen::Index{0});
        std::mt19937 rng(seed);
        ctrex::utils::random::shuffle(perm.begin(), perm.end(), rng);
        std::vector<std::vector<Eigen::Index>> fold_idx(
            static_cast<std::size_t>(n_folds));
        for (Eigen::Index i = 0; i < n; ++i) {
            fold_idx[static_cast<std::size_t>(i % n_folds)].push_back(
                perm[static_cast<std::size_t>(i)]);
        }

        // ---- full-data reference scan (cv.glmnet grid-once semantics) ------
        // One warm-started pass over the ASCENDING lambda2 grid on the full
        // data, truncating each lambda1 path with glmnet's fdev/devmax/dfmax
        // rules: this decides, once, the informative lambda1 prefix per
        // lambda2. The folds then evaluate exactly this fixed (ragged) grid
        // — no per-fold stopping decisions, full fold comparability.
        path_lengths_.resize(K2);
        stopped_on_cap_.assign(static_cast<std::size_t>(K2), false);
        std::vector<Eigen::Index> k1_len(static_cast<std::size_t>(K2), K1);
        {
            ct::MatrixXcd warm_ref;
            for (Eigen::Index k2 = 0; k2 < K2; ++k2) {
                InformedElasticNet ref(/*n_threads=*/1);  // a fit inside the CV stays at one thread
                if (k2 > 0) { ref.set_warm_start(&warm_ref); }
                ref.fit(X, y, lambdas_(k2), groups_, lambda1s_, max_iter,
                        tol, path_fdev, path_dev_max, dfmax, intercept);
                num_nonconverged_ += ref.get_num_nonconverged();
                k1_len[static_cast<std::size_t>(k2)] = ref.get_num_computed();
                path_lengths_(k2) = static_cast<int>(ref.get_num_computed());
                stopped_on_cap_[static_cast<std::size_t>(k2)] = ref.is_stopped_on_dfmax();
                warm_ref = ref.get_coef_std();
            }
        }

        // fold-wise MSE surfaces
        std::vector<ct::MatrixXd> fold_mse(
            static_cast<std::size_t>(n_folds));

        for (int f = 0; f < n_folds; ++f) {
            const auto& test_idx = fold_idx[static_cast<std::size_t>(f)];
            const auto n_test = static_cast<Eigen::Index>(test_idx.size());
            const Eigen::Index n_tr = n - n_test;

            std::vector<bool> in_test(static_cast<std::size_t>(n), false);
            for (Eigen::Index t : test_idx) {
                in_test[static_cast<std::size_t>(t)] = true;
            }

            ct::MatrixXcd X_tr(n_tr, p), X_te(n_test, p);
            ct::VectorXcd y_tr(n_tr), y_te(n_test);
            for (Eigen::Index i = 0, itr = 0, ite = 0; i < n; ++i) {
                if (in_test[static_cast<std::size_t>(i)]) {
                    X_te.row(ite) = X.row(i); y_te(ite) = y(i); ++ite;
                } else {
                    X_tr.row(itr) = X.row(i); y_tr(itr) = y(i); ++itr;
                }
            }

            // Warm-started ascending-lambda2 scan over the reference-fixed
            // ragged grid. Beyond a lambda2's truncated lambda1 prefix the
            // MSE row is constant-extended (duplicates the last computed
            // value — cannot create a spurious row minimum), keeping the
            // rectangular surface contract intact.
            ct::MatrixXd mse(K2, K1);
            ct::MatrixXcd warm_fold;
            for (Eigen::Index k2 = 0; k2 < K2; ++k2) {
                const Eigen::Index len = k1_len[static_cast<std::size_t>(k2)];
                InformedElasticNet en(/*n_threads=*/1);
                if (k2 > 0) { en.set_warm_start(&warm_fold); }
                en.fit(X_tr, y_tr, lambdas_(k2), groups_,
                       lambda1s_.head(len), max_iter, tol, /*fdev=*/0.0, /*devmax=*/1.0, /*dfmax=*/-1, intercept);
                num_nonconverged_ += en.get_num_nonconverged();
                warm_fold = en.get_coef_std();
                const ct::MatrixXcd preds = en.predict(X_te);  // n_test x len
                const Eigen::RowVectorXd row =
                    (preds.colwise() - y_te).colwise().squaredNorm()
                    / static_cast<double>(n_test);
                mse.row(k2).head(len) = row;
                if (len < K1) {
                    mse.row(k2).tail(K1 - len).setConstant(row(len - 1));
                }
            }
            fold_mse[static_cast<std::size_t>(f)] = std::move(mse);
        }

        // ---- aggregate mean + SEM over folds, per (lambda2, lambda1) -------
        cv_mse_full_.setZero(K2, K1);
        for (int f = 0; f < n_folds; ++f) {
            cv_mse_full_ += fold_mse[static_cast<std::size_t>(f)];
        }
        cv_mse_full_ /= static_cast<double>(n_folds);

        ct::MatrixXd sem_full(K2, K1);
        {
            const double inv_F = 1.0 / static_cast<double>(n_folds);
            const double inv_Fminus = 1.0 / static_cast<double>(n_folds - 1);
            for (Eigen::Index k2 = 0; k2 < K2; ++k2) {
                for (Eigen::Index k1 = 0; k1 < K1; ++k1) {
                    double var = 0.0;
                    for (int f = 0; f < n_folds; ++f) {
                        const double dd =
                            fold_mse[static_cast<std::size_t>(f)](k2, k1)
                            - cv_mse_full_(k2, k1);
                        var += dd * dd;
                    }
                    sem_full(k2, k1) = std::sqrt(var * inv_Fminus * inv_F);
                }
            }
        }

        // ---- profile over lambda1 per lambda2 ------------------------------
        // The row minimum is taken over the FULL grid, but past a truncation
        // the row is constant, so the argmin can only land on the last
        // COMPUTED point (index len - 1) — never deeper. A profiled optimum
        // sitting exactly there means the truncation was binding for that
        // lambda2; get_diagnostics() surfaces that instead of hiding it.
        cv_mse_.resize(K2);
        cv_sem_.resize(K2);
        lambda1_profile_.resize(K2);
        num_profile_at_edge_ = 0;
        profile_at_edge_.assign(static_cast<std::size_t>(K2), false);
        for (Eigen::Index k2 = 0; k2 < K2; ++k2) {
            Eigen::Index k1_best = 0;
            double best = std::numeric_limits<double>::max();
            for (Eigen::Index k1 = 0; k1 < K1; ++k1) {
                if (cv_mse_full_(k2, k1) < best) {
                    best = cv_mse_full_(k2, k1);
                    k1_best = k1;
                }
            }
            cv_mse_(k2) = best;
            cv_sem_(k2) = sem_full(k2, k1_best);
            lambda1_profile_(k2) = lambda1s_(k1_best);
            if (k1_best == k1_len[static_cast<std::size_t>(k2)] - 1) {
                profile_at_edge_[static_cast<std::size_t>(k2)] = true;
                ++num_profile_at_edge_;
            }
        }

        // ---- lambda.min / lambda.1se on the profiled curve -----------------
        Eigen::Index k_min = 0;
        double best = std::numeric_limits<double>::max();
        for (Eigen::Index k = 0; k < K2; ++k) {
            if (cv_mse_(k) < best) { best = cv_mse_(k); k_min = k; }
        }
        index_min_ = k_min;

        const double thresh = cv_mse_(k_min) + cv_sem_(k_min);
        Eigen::Index k_1se = k_min;
        for (Eigen::Index k = K2 - 1; k >= 0; --k) {
            if (cv_mse_(k) <= thresh) { k_1se = k; break; }
            if (k == 0) { break; }
        }
        index_1se_ = k_1se;

        fitted_ = true;
    }

    void check_fitted(const char* getter) const {
        if (!fitted_) {
            throw std::logic_error(std::string("InformedElasticNetCV: ") + getter + "() called before fit().");
        }
    }

    /** @brief Drops every fitted quantity, so the object reads as before a first fit. */
    void reset_fit() {
        fitted_ = false;
        groups_.resize(0);
        lambdas_.resize(0);
        lambda1s_.resize(0);
        cv_mse_.resize(0);
        cv_sem_.resize(0);
        lambda1_profile_.resize(0);
        cv_mse_full_.resize(0, 0);
        path_lengths_.resize(0);
        index_min_ = 0;
        index_1se_ = 0;
        num_profile_at_edge_ = 0;
        num_nonconverged_ = 0;
        profile_at_edge_.clear();
        stopped_on_cap_.clear();
        support_cap_ = -1;
        dfmax_ratio_ = 0.0;
        low_dimensional_ = false;
    }

    // glmnet factory truncation constants for the full-data reference scan
    // (glmnet.control: fdev = 1e-5, devmax = 0.999). Folds never truncate —
    // they inherit the reference scan's per-lambda2 path lengths.
    static constexpr double path_fdev = 1.0e-5;
    static constexpr double path_dev_max = 0.999;

    /// Cosine up to which a column counts as orthogonal to the response, so that nothing anchors the grids
    static constexpr double orthogonal_cosine = 100.0 * std::numeric_limits<double>::epsilon();

    /// Auto lambda1_min_ratio for BOTH dimensional regimes — not glmnet's
    /// n-vs-p rule: lambda1 is profiled out here, so the deep tail only
    /// wastes grid points (and in the low-dimensional regime nothing
    /// truncates it, because the support cap is inert once p <= dfmax).
    static constexpr double default_lambda1_min_ratio = 1.0e-2;

    // --- members ------------------------------------------------------------
    bool fitted_ = false;
    ct::VectorXi groups_;

    ct::VectorXd lambdas_;          ///< lambda2 grid (ascending)
    ct::VectorXd lambda1s_;         ///< shared lambda1 path (descending)
    ct::VectorXd cv_mse_;           ///< profiled curve
    ct::VectorXd cv_sem_;
    ct::VectorXd lambda1_profile_;
    ct::MatrixXd cv_mse_full_;   ///< K2 x K1 surface
    ct::VectorXi path_lengths_;  ///< fitted lambda1 prefix per lambda2
    Eigen::Index index_min_ = 0;
    Eigen::Index index_1se_ = 0;
    Eigen::Index num_profile_at_edge_ = 0;
    Eigen::Index num_nonconverged_ = 0;
    std::vector<bool> profile_at_edge_;  ///< per lambda2: the profiled lambda1 is the last fitted point
    std::vector<bool> stopped_on_cap_;   ///< per lambda2: the support cap ended the reference path
    Eigen::Index support_cap_ = -1;
    double dfmax_ratio_ = 0.0;
    bool low_dimensional_ = false;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::model_selection */

#endif /* CML_METHODS_MODEL_SELECTION_IENET_CV_CCD_HPP */
