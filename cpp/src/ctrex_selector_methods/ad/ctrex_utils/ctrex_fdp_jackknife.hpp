// ===================================================================================
// ctrex_fdp_jackknife.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_FDP_JACKKNIFE_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_FDP_JACKKNIFE_HPP
// ===================================================================================
/** @file ctrex_fdp_jackknife.hpp
 *  @brief Jackknife of an estimate theta over the K random experiments of a Complex T-Rex selector. With theta_(-k)
 *  formed without experiment k and f_k = K theta - (K - 1) theta_(-k), the mean is sum f_k / K and the standard
 *  error sqrt(sum (f_k - mean)^2 / (K (K - 1))). No experiment is run again. Port of trex_fdp_jackknife.hpp of the
 *  real-valued TRexSelector, on vote counts with their number of experiments, which the deflation of T-Rex+DA needs. */
// ===================================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp_jackknife
namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp_jackknife {

// ===================================================================================

/** @brief Votes of the K random experiments: records[k][t - 1] lists the original variables (indices below p,
 *  each once) that are active in experiment k at t dummies. It is empty where the path ended before. */
using ExperimentRecords = std::vector<std::vector<std::vector<std::size_t>>>;


/** @brief Result of the jackknife. Both numbers are 0 for fewer than two experiments. */
struct JackknifeResult {
    /** @brief Mean of the pseudo-values. It is not cut to the range of the estimate. */
    double mean{};

    /** @brief Standard error of the estimate with respect to the random experiments. */
    double standard_error{};
};


/** @brief Adds the votes of one experiment at the first T stopping times to a p x T matrix of counts, each
 *  with the weight +1 (counted) or -1 (left out). The counts are whole numbers and exact. */
inline void add_votes(const std::vector<std::vector<std::size_t>>& experiment, double weight,
                      ctrex::cutils::types::MatrixXd& votes) {
    for (Eigen::Index t = 0; t < votes.cols() && t < static_cast<Eigen::Index>(experiment.size()); ++t) {
        for (const std::size_t j : experiment[static_cast<std::size_t>(t)]) {
            votes(static_cast<Eigen::Index>(j), t) += weight;
        }
    }
}


/** @brief Jackknife of @p estimate over the K experiments of @p records, left out in their order, so no thread
 *  count moves the result. With d_k = theta - theta_(-k) the mean is theta + (K - 1) mean(d_k) and the squared
 *  standard error (K - 1) / K sum (d_k - mean(d_k))^2, which has no difference of large numbers.
 *  @tparam Estimate Callable `double(const MatrixXd& votes, double experiments)` on the p x T vote counts of that
 *  many experiments. It holds the selection of the full run inside. Stopping times behind @p T are ignored. */
template <typename Estimate>
JackknifeResult jackknife_over_experiments(const ExperimentRecords& records, Eigen::Index p, Eigen::Index T,
                                           const Estimate& estimate) {
    if (records.size() < 2) { return {}; }
    const auto K = static_cast<double>(records.size());

    ctrex::cutils::types::MatrixXd votes = ctrex::cutils::types::MatrixXd::Zero(p, T);
    for (const auto& experiment : records) { add_votes(experiment, 1.0, votes); }
    const double theta = estimate(votes, K);

    std::vector<double> differences;
    differences.reserve(records.size());
    double sum = 0.0;
    for (const auto& experiment : records) {
        add_votes(experiment, -1.0, votes);
        differences.push_back(theta - estimate(votes, K - 1.0));
        add_votes(experiment, 1.0, votes);
        sum += differences.back();
    }

    const double mean_difference = sum / K;
    double squares = 0.0;
    for (const double d : differences) { squares += (d - mean_difference) * (d - mean_difference); }
    return {theta + (K - 1.0) * mean_difference, std::sqrt((K - 1.0) / K * squares)};
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp_jackknife */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_FDP_JACKKNIFE_HPP */
