// ===================================================================================
// metrics.hpp
// ===================================================================================
#ifndef CMETRICS_METRICS_HPP
#define CMETRICS_METRICS_HPP
// ===================================================================================
/**
 * @file metrics.hpp
 *
 * @brief Counts of true positives, false positives and false negatives, and the FDP, TPP,
 *        precision and recall of a selection.
 */
// ===================================================================================

// std includes
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// Eigen includes
#include <Eigen/Core>
#include <Eigen/Dense>

// ===================================================================================

// Embedded into namespace ctrex::cmetrics
namespace ctrex::cmetrics {

// ===================================================================================

/**
 * @brief Count for the number of true positives in a vector of selected indices.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Number of true positives.
 */
inline std::size_t true_positives(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty() || true_support.empty()) {
        return 0;
    }

    // Convert selected to set for O(1) lookup
    std::unordered_set<std::size_t> selected_set(
        selected_indices.begin(),
        selected_indices.end()
    );

    // Count true positives: in true_support AND selected
    std::size_t num_true_positives = 0;
    for (auto idx : true_support) {
        if (selected_set.find(idx) != selected_set.end()) {
            ++num_true_positives;
        }
    }

    return num_true_positives;
}


/**
 * @brief Count for the number of false positives in a vector of selected indices.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Number of false positives.
 */
inline std::size_t false_positives(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty()) {
        return 0;
    }

    // Convert true support to set for O(log n) lookup
    std::unordered_set<std::size_t> true_support_set(
        true_support.begin(), true_support.end()
    );

    // Count false positives: selected but not in true support
    std::size_t num_false_positives = 0;
    for (auto idx : selected_indices) {
        if (true_support_set.find(idx) == true_support_set.end()) {
            ++num_false_positives;
        }
    }

    return num_false_positives;
}


/**
 * @brief Count for the number of false negatives in a vector of selected indices.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Number of false negatives.
 */
inline std::size_t false_negatives(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (true_support.empty()) {
        return 0;
    }

    // Convert selected to set for O(log n) lookup
    std::unordered_set<std::size_t> selected_set(
        selected_indices.begin(),
        selected_indices.end()
    );

    // Count false negatives: in true_support but not selected
    std::size_t num_false_negatives = 0;
    for (auto idx : true_support) {
        if (selected_set.find(idx) == selected_set.end()) {
            ++num_false_negatives;
        }
    }

    return num_false_negatives;
}




// FDP and TPP computation
// ===========================================================


// Index-Based API
// ================================================

/**
 * @brief Compute FDP from index sets.
 *
 * @param selected_indices Indices of selected variables.
 * @param true_support Indices of true active variables.
 *
 * @return FDP = |false positives| / max(|selected variables|, 1)
 */
inline double fdp(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty()) {
        return 0.0;
    }

    // Count false positives: selected but not in true support
    // (empty true support means every selection is a false positive)
    std::size_t num_false_positives = false_positives(
        selected_indices, true_support
    );

    // Compute FDP
    return static_cast<double>(num_false_positives) /
           static_cast<double>(selected_indices.size());
}


/**
 * @brief Compute TPP from index sets.
 *
 * @param selected_indices Indices of selected variables.
 * @param true_support Indices of true active variables.
 *
 * @return TPP = |true positives| / max(|active variables|, 1), the same number as recall()
 */
inline double tpp(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (true_support.empty() || selected_indices.empty()) {
        return 0.0;
    }

    // Count true positives: in true_support AND selected
    std::size_t num_true_positives = true_positives(
        selected_indices, true_support
    );

    return static_cast<double>(num_true_positives) /
           static_cast<double>(true_support.size());
}



// Dense Coefficient Vector Based API
// ================================================

/**
 * @brief False Discovery Proportion (FDP)
 *
 * @details
 * Computes the FDP based on estimated and true regression coefficients.
 * FDP = (# false positives) / max(# selected variables, 1)
 *
 * @param beta_hat Estimated regression coefficient vector (Map-compatible)
 * @param beta True regeression coefficient vector (Map-compatible)
 * @param eps Absolute threshold: a coefficient with a modulus of at most eps counts as zero.
 *
 * @return False discovery proportion (FDP)
 */
template <typename Derived1, typename Derived2>
inline double fdp_dense(const Eigen::MatrixBase<Derived1>& beta_hat,
                   const Eigen::MatrixBase<Derived2>& beta,
                   double eps = std::numeric_limits<double>::epsilon()) {

    // Input validation
    if (beta_hat.size() != beta.size()) {
        throw std::invalid_argument("fdp_dense: beta_hat and beta must have the same size. Got: " +
                                    std::to_string(beta_hat.size()) + " and " + std::to_string(beta.size()) +
                                    ".");
    }

    // Count selected variables: |beta_hat| > eps
    int num_selected_var = (beta_hat.array().abs() > eps).count();

    // Count false positives: |beta| <= eps && AND |beta_hat| > eps
    int num_false_positives = ((beta.array().abs() <= eps) &&
                              (beta_hat.array().abs() > eps)).count();

    // Compute FDP
    if (num_selected_var == 0) {
        return 0.0; // Define FDP as 0 when no variables are selected
    } else {
        return static_cast<double>(num_false_positives) / static_cast<double>(num_selected_var);
    }
}


/**
 * @brief True Positive Proporiton (TPP)
 *
 * @details
 * Computes the TPP (sensitivity/recall) based on estimated and true regression coefficients
 * vectors.
 * TPP = (# true positives) / max(# active variables, 1)
 *
 * @param beta_hat Estimated regression coefficient vector (Map-compatible).
 * @param beta True regeression coefficient vector (Map-compatible).
 * @param eps Absolute threshold: a coefficient with a modulus of at most eps counts as zero.
 *
 * @return True positive proportion (TPP)
 */
template <typename Derived1, typename Derived2>
inline double tpp_dense(const Eigen::MatrixBase<Derived1>& beta_hat,
                   const Eigen::MatrixBase<Derived2>& beta,
                   double eps = std::numeric_limits<double>::epsilon()) {

    // Input validation
    if (beta_hat.size() != beta.size()) {
        throw std::invalid_argument("tpp_dense: beta_hat and beta must have the same size. Got: " +
                                    std::to_string(beta_hat.size()) + " and " + std::to_string(beta.size()) +
                                    ".");
    }

    // Count active variables: |beta| > eps
    int num_active_vars = (beta.array().abs() > eps).count();

    // Count true positives: |beta| > eps && AND |beta_hat| > eps
    int num_true_positives = ((beta.array().abs() > eps) &&
                              (beta_hat.array().abs() > eps)).count();

    // Compute TPP
    if (num_active_vars == 0) {
        return 0.0; // Define TPP as 0 when no active variables
    } else {
        return static_cast<double>(num_true_positives) / static_cast<double>(num_active_vars);
    }
}


// Precision and Recall
// ===========================================================

/**
 * @brief Computes the precision based on selected indices and true support.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Precision = |true positives| / |selected variables|. For distinct indices it is 1 - fdp(),
 *         except for an empty selection, where both are 0.
 */
inline double precision(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (selected_indices.empty()) {
        return 0.0;
    }

    // Count true positives
    std::size_t num_true_positives = true_positives(
        selected_indices, true_support
    );

    return static_cast<double>(num_true_positives) /
           static_cast<double>(selected_indices.size());
}


/**
 * @brief Computes the recall based on selected indices and true support.
 *
 * @param selected_indices Proposed selected variable indices.
 * @param true_support Indices of true active variables.
 *
 * @return Recall = |true positives| / max(|active variables|, 1), the same number as tpp()
 */
inline double recall(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    if (true_support.empty()) {
        return 0.0;
    }

    // Count true positives
    std::size_t num_true_positives = true_positives(
        selected_indices, true_support
    );

    return static_cast<double>(num_true_positives) /
           static_cast<double>(true_support.size());
}

// ===================================================================================

} /* End of namespace ctrex::cmetrics */

#endif /* CMETRICS_METRICS_HPP */
