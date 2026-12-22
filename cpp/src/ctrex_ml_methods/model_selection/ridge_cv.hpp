// ===================================================================================
// ridge_cv.hpp
// ===================================================================================
#ifndef CTREX_ML_METHODS_MODEL_SELECTION_RIDGE_CV_HPP
#define CTREX_ML_METHODS_MODEL_SELECTION_RIDGE_CV_HPP
// ===================================================================================
/**
 * @file ridge_cv.hpp
 *
 * @brief K-fold cross-validation for the complex ridge regularization
 * parameter (port of CTrex lambda_grid.R / lambda_cv.R).
 *
 * @details
 * - Grid: lambda_0 = max_j |x_j^H y| / n, then L + 1 log-spaced values
 *   lambda_0 * epsilon^(k / L), k = 0..L, sorted ascending.
 * - CV: folds are a random permutation of the repeated fold ids
 *   (R: sample(rep(1:nfolds, length.out = n))). Validation error is the mean
 *   squared modulus of the complex residual.
 * - Selection: best_lambda = argmin; lambda_1se = largest lambda with
 *   cv_error <= min + se where se = sd(cv_errors) / sqrt(L).
 *
 * @note Two quirks of the R reference are replicated deliberately:
 * 1. The "1-SE" spread is computed ACROSS THE LAMBDA GRID (not across folds) —
 *    a nonstandard 1-SE rule, kept for behavioral parity.
 * 2. R sizes cv_errors as numeric(L) but fills L + 1 entries (auto-extension);
 *    here the vector simply has L + 1 entries.
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// ml_methods includes
#include <ctrex_ml_methods/ridge_regression/ridge.hpp>

// utils includes
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_ml_methods::model_selection
namespace ctrex::ctrex_ml_methods::model_selection {

// ===================================================================================

/**
 * @brief Logarithmic regularization grid for complex ridge regression.
 *
 * @param X Complex predictor matrix (n x p).
 * @param y Complex response vector (n).
 * @param epsilon Ratio of smallest to largest lambda (0 < epsilon < 1).
 * @param L Number of lambda values minus 1 (produces L + 1 values).
 *
 * @return Ascending vector of L + 1 lambda values.
 *
 * @throws std::invalid_argument if X has no column, epsilon is not in (0, 1)
 * (NaN included), or L < 1.
 */
inline ctrex::ctrex_utils::types::VectorXd lambdaGrid(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXcd>& y,
    double epsilon,
    int L
) {
    using ctrex::ctrex_utils::types::VectorXd;

    // the grid is anchored at the largest correlation, which a design without columns lacks
    if (X.cols() < 1) {
        throw std::invalid_argument("lambdaGrid: the number of columns of X must be >= 1. Got: 0");
    }
    if (ctrex::ctrex_utils::fp_classify::isnan(epsilon) || epsilon <= 0.0 || epsilon >= 1.0) {
        throw std::invalid_argument("lambdaGrid: epsilon must be in (0, 1). Got: " + std::to_string(epsilon));
    }
    if (L < 1) {
        throw std::invalid_argument("lambdaGrid: L must be >= 1.");
    }

    const auto n = static_cast<double>(y.size());

    // lambda_0 = max_j |x_j^H y| / n
    const double lambda_0 = (X.adjoint() * y).cwiseAbs().maxCoeff() / n;

    // Descending powers epsilon^(k/L), k = 0..L, then sort ascending
    const double eps_power = std::pow(epsilon, 1.0 / static_cast<double>(L));
    VectorXd lambdas(L + 1);
    for (int k = 0; k <= L; ++k) {
        lambdas(L - k) = lambda_0 * std::pow(eps_power, static_cast<double>(k));
    }
    return lambdas;
}


/**
 * @brief Result of the ridge cross-validation.
 */
struct RidgeCVResult {
    /** @brief Lambda achieving the minimum cross-validated error. */
    double best_lambda{};

    /** @brief Largest lambda within one standard error of the minimum. */
    double lambda_1se{};

    /** @brief Mean validation error (|residual|^2) per lambda. */
    ctrex::ctrex_utils::types::VectorXd cv_errors;

    /** @brief Evaluated lambda grid (ascending). */
    ctrex::ctrex_utils::types::VectorXd lambdas;
};


namespace detail {

/**
 * @brief Throws std::invalid_argument unless 2 <= nfolds <= n.
 *
 * @param owner Name of the calling function; the error text starts with it.
 * @param n Number of samples (rows).
 * @param nfolds Number of folds.
 */
inline void checkFoldCount(const std::string& owner, Eigen::Index n, int nfolds) {
    if (nfolds < 2) {
        throw std::invalid_argument(owner + ": nfolds must be >= 2. Got: " + std::to_string(nfolds));
    }
    if (static_cast<Eigen::Index>(nfolds) > n) {
        throw std::invalid_argument(owner + ": nfolds must be <= n, the number of rows. Got: nfolds = " +
                                    std::to_string(nfolds) + ", n = " + std::to_string(n));
    }
}

/**
 * @brief Checks a caller-supplied fold vector for n rows; throws std::invalid_argument if it is unusable.
 *
 * @details Refused: an empty vector, a length other than n, an id below 1, fewer than 2 or more than n
 * folds, and an id of [1, nfolds] that no row carries (an empty validation fold).
 * @return The number of folds, i.e. the largest fold id.
 */
inline int checkFoldVector(const std::vector<int>& folds, Eigen::Index n) {
    if (folds.empty()) {
        throw std::invalid_argument("lambdaCV: folds must not be empty.");
    }
    if (static_cast<Eigen::Index>(folds.size()) != n) {
        throw std::invalid_argument("lambdaCV: folds must have one id per row of X. Got: " +
                                    std::to_string(folds.size()) + " ids for " + std::to_string(n) + " rows.");
    }
    const auto [min_it, max_it] = std::minmax_element(folds.begin(), folds.end());
    if (*min_it < 1) {
        throw std::invalid_argument("lambdaCV: every fold id must be >= 1. Got: " + std::to_string(*min_it) +
                                    " at row " + std::to_string(std::distance(folds.begin(), min_it)));
    }
    const int nfolds = *max_it;
    if (nfolds < 2) {
        throw std::invalid_argument("lambdaCV: the number of folds (the largest fold id) must be >= 2. Got: " +
                                    std::to_string(nfolds));
    }
    if (static_cast<Eigen::Index>(nfolds) > n) {
        throw std::invalid_argument("lambdaCV: the number of folds (the largest fold id) must be <= n, the "
                                    "number of rows. Got: " + std::to_string(nfolds) + ", n = " +
                                    std::to_string(n));
    }
    std::vector<char> used(static_cast<std::size_t>(nfolds), 0);
    for (const int f : folds) {
        used[static_cast<std::size_t>(f - 1)] = 1;
    }
    const auto unused = std::find(used.begin(), used.end(), 0);
    if (unused != used.end()) {
        throw std::invalid_argument("lambdaCV: every fold id in [1, " + std::to_string(nfolds) +
                                    "] must occur at least once. Got: no row in fold " +
                                    std::to_string(std::distance(used.begin(), unused) + 1));
    }
    return nfolds;
}

} // namespace detail


/**
 * @brief Random fold assignment: permutation of rep(1:nfolds, length.out = n).
 *
 * @param n Number of samples.
 * @param nfolds Number of folds, 2 <= nfolds <= n.
 * @param seed RNG seed.
 *
 * @return Vector of n fold ids in the range [1, nfolds].
 *
 * @throws std::invalid_argument if nfolds < 2 or nfolds > n.
 */
inline std::vector<int> makeFoldAssignment(Eigen::Index n, int nfolds,
                                           unsigned int seed) {
    detail::checkFoldCount("makeFoldAssignment", n, nfolds);
    std::vector<int> folds(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
        folds[static_cast<std::size_t>(i)] = static_cast<int>(i % nfolds) + 1;
    }
    std::mt19937 gen(seed);
    // Portable shuffle: the same fold assignment on every platform
    // (std::shuffle is implementation-defined).
    ctrex::ctrex_utils::random::shuffle(folds.begin(), folds.end(), gen);
    return folds;
}


/**
 * @brief K-fold cross-validation for the complex ridge lambda (lambda_cv.R).
 *
 * @param X Complex predictor matrix (n x p).
 * @param y Complex response vector (n).
 * @param folds Fold id per sample in [1, nfolds] (injectable for fixture
 * parity; use makeFoldAssignment for the R-equivalent random assignment).
 * Every id of [1, nfolds] must occur, and 2 <= nfolds <= n.
 * @param epsilon Grid ratio (default 1e-3, matching the CTrex call site).
 * @param L Grid density (default 100).
 *
 * @return RidgeCVResult with best_lambda, lambda_1se, cv_errors, lambdas.
 *
 * @throws std::invalid_argument if the fold vector is unusable (see detail::checkFoldVector).
 */
inline RidgeCVResult lambdaCV(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXcd>& y,
    const std::vector<int>& folds,
    double epsilon = 1e-3,
    int L = 100
) {
    using ctrex::ctrex_utils::types::MatrixXcd;
    using ctrex::ctrex_utils::types::VectorXcd;
    using ctrex::ctrex_utils::types::VectorXd;
    namespace ridge = ctrex::ctrex_ml_methods::ridge_regression;

    const Eigen::Index n = X.rows();
    const int nfolds = detail::checkFoldVector(folds, n);

    RidgeCVResult result;
    result.lambdas = lambdaGrid(X, y, epsilon, L);
    const auto num_lambdas = result.lambdas.size();
    result.cv_errors = VectorXd::Zero(num_lambdas);

    // Pre-split index sets per fold
    std::vector<std::vector<Eigen::Index>> train_idx(nfolds), val_idx(nfolds);
    for (Eigen::Index i = 0; i < n; ++i) {
        const int f = folds[static_cast<std::size_t>(i)] - 1;
        for (int k = 0; k < nfolds; ++k) {
            (k == f ? val_idx : train_idx)[static_cast<std::size_t>(k)]
                .push_back(i);
        }
    }

    // Materialize per-fold train/validation blocks once
    std::vector<MatrixXcd> X_train(nfolds), X_val(nfolds);
    std::vector<VectorXcd> y_train(nfolds), y_val(nfolds);
    for (int k = 0; k < nfolds; ++k) {
        const auto& tr = train_idx[static_cast<std::size_t>(k)];
        const auto& va = val_idx[static_cast<std::size_t>(k)];
        X_train[k].resize(static_cast<Eigen::Index>(tr.size()), X.cols());
        y_train[k].resize(static_cast<Eigen::Index>(tr.size()));
        X_val[k].resize(static_cast<Eigen::Index>(va.size()), X.cols());
        y_val[k].resize(static_cast<Eigen::Index>(va.size()));
        for (std::size_t r = 0; r < tr.size(); ++r) {
            X_train[k].row(static_cast<Eigen::Index>(r)) = X.row(tr[r]);
            y_train[k](static_cast<Eigen::Index>(r)) = y(tr[r]);
        }
        for (std::size_t r = 0; r < va.size(); ++r) {
            X_val[k].row(static_cast<Eigen::Index>(r)) = X.row(va[r]);
            y_val[k](static_cast<Eigen::Index>(r)) = y(va[r]);
        }
    }

    // CV loop: mean over folds of mean(|y_val - X_val beta|^2)
    for (Eigen::Index i = 0; i < num_lambdas; ++i) {
        const double lambda = result.lambdas(i);
        double error_sum = 0.0;
        for (int k = 0; k < nfolds; ++k) {
            const VectorXcd beta = ridge::RidgeSolver::solve(
                X_train[k], y_train[k], lambda);
            const VectorXcd residual = y_val[k] - X_val[k] * beta;
            error_sum += residual.squaredNorm() /
                         static_cast<double>(y_val[k].size());
        }
        result.cv_errors(i) = error_sum / static_cast<double>(nfolds);
    }

    // Spread across the grid (R quirk): se = sd(cv_errors) / sqrt(L)
    const double mean_err = result.cv_errors.mean();
    const double sd_err = std::sqrt(
        (result.cv_errors.array() - mean_err).square().sum() /
        static_cast<double>(num_lambdas - 1));
    const double se_errors = sd_err / std::sqrt(static_cast<double>(L));

    // Minimum and 1-SE selection
    Eigen::Index min_idx = 0;
    const double min_err = result.cv_errors.minCoeff(&min_idx);
    result.best_lambda = result.lambdas(min_idx);

    result.lambda_1se = result.lambdas(0);
    for (Eigen::Index i = 0; i < num_lambdas; ++i) {
        if (result.cv_errors(i) <= min_err + se_errors) {
            result.lambda_1se = std::max(result.lambda_1se, result.lambdas(i));
        }
    }
    return result;
}


/**
 * @brief Convenience overload with R-equivalent random fold assignment.
 *
 * @throws std::invalid_argument if nfolds < 2 or nfolds > X.rows().
 */
inline RidgeCVResult lambdaCV(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXcd>& y,
    double epsilon = 1e-3,
    int L = 100,
    int nfolds = 10,
    unsigned int seed = 0
) {
    detail::checkFoldCount("lambdaCV", X.rows(), nfolds);
    return lambdaCV(X, y, makeFoldAssignment(X.rows(), nfolds, seed),
                    epsilon, L);
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_ml_methods::model_selection */

#endif /* CTREX_ML_METHODS_MODEL_SELECTION_RIDGE_CV_HPP */
