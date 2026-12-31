// ===================================================================================
// metrics.hpp
// ===================================================================================
#ifndef CMETRICS_METRICS_HPP
#define CMETRICS_METRICS_HPP
// ===================================================================================
/** @file metrics.hpp
 *  @brief Counts of true positives, false positives and false negatives, and the FDP, TPP,
 *         precision, recall and F1 score of a selection, one by one and in one summary. */
// ===================================================================================

// std includes
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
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


// Summary and F1 score
// ===========================================================

/**
 * @brief The counts and the rates of a selection against the true support. The recall is left out, because it
 *        is the same number as the TPP.
 */
struct MetricsSummary {
    /** @brief Number of selected variables that are active, true_positives(). */
    std::size_t true_positives = 0;

    /** @brief Number of selected variables that are not active, false_positives(). */
    std::size_t false_positives = 0;

    /** @brief Number of active variables that are not selected, false_negatives(). */
    std::size_t false_negatives = 0;

    /** @brief False discovery proportion, fdp(). */
    double fdp = 0.0;

    /** @brief True positive proportion, tpp(). */
    double tpp = 0.0;

    /** @brief Precision, precision(). */
    double precision = 0.0;

    /** @brief F1 score, f1(). */
    double f1 = 0.0;
};


/** @brief Returns all counts and rates of a selection in one pass over it, for the loop of a simulation study.
 *  @details Every field has the value of the function of its name, also for an empty selection and an empty
 *  support: a rate with nothing to count in its denominator is 0. Port of summary() of the reference.
 *  @param selected_indices Indices of selected variables. @param true_support Indices of true active variables. */
[[nodiscard]] inline MetricsSummary summary(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    // The active variables that the pass has not met yet
    std::unordered_map<std::size_t, std::size_t> not_met;
    for (const std::size_t idx : true_support) { ++not_met[idx]; }

    MetricsSummary result;
    for (const std::size_t idx : selected_indices) {
        const auto active = not_met.find(idx);
        if (active == not_met.end()) {
            ++result.false_positives;
        } else {
            // An active index that is selected twice is one true positive
            result.true_positives += active->second;
            active->second = 0;
        }
    }
    result.false_negatives = true_support.size() - result.true_positives;

    const auto rate = [](std::size_t count, std::size_t total) {
        return total == 0 ? 0.0 : static_cast<double>(count) / static_cast<double>(total);
    };
    result.fdp = rate(result.false_positives, selected_indices.size());
    result.tpp = rate(result.true_positives, true_support.size());
    result.precision = rate(result.true_positives, selected_indices.size());
    result.f1 = rate(2 * result.true_positives, selected_indices.size() + true_support.size());
    return result;
}


/** @brief Computes the F1 score, the harmonic mean of the precision and the recall.
 *  @param selected_indices Indices of selected variables. @param true_support Indices of true active variables.
 *  @return F1 = 2 |true positives| / (|selected variables| + |active variables|), which is
 *          2 precision recall / (precision + recall) in one division, and 0 when no selected variable is active. */
[[nodiscard]] inline double f1(
    const std::vector<std::size_t>& selected_indices,
    const std::vector<std::size_t>& true_support
) {
    return summary(selected_indices, true_support).f1;
}

// ===================================================================================

} /* End of namespace ctrex::cmetrics */

#endif /* CMETRICS_METRICS_HPP */
