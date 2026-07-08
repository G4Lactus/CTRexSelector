#include <gtest/gtest.h>

#include <vector>

#include <ctrex_utils/eval_metrics/utils_eval_counts.hpp>
#include <ctrex_utils/eval_metrics/utils_eval_rates.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

namespace counts = ctrex::ctrex_utils::eval::counts;
namespace rates = ctrex::ctrex_utils::eval::rates;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::utils {

TEST(EvalMetricsTest, CountsOnIndexSets) {
    const std::vector<std::size_t> selected = {0, 2, 5, 7};
    const std::vector<std::size_t> support = {2, 3, 7};

    EXPECT_EQ(counts::true_positives_count(selected, support), 2u);
    EXPECT_EQ(counts::false_positives_count(selected, support), 2u);
    EXPECT_EQ(counts::false_negatives_count(selected, support), 1u);

    EXPECT_EQ(counts::true_positives_count({}, support), 0u);
    EXPECT_EQ(counts::false_positives_count({}, support), 0u);
    EXPECT_EQ(counts::false_negatives_count({}, support), 3u);
}

TEST(EvalMetricsTest, RatesOnIndexSets) {
    const std::vector<std::size_t> selected = {0, 2, 5, 7};
    const std::vector<std::size_t> support = {2, 3, 7};

    EXPECT_DOUBLE_EQ(rates::compute_fdp(selected, support), 0.5);
    EXPECT_DOUBLE_EQ(rates::compute_tpp(selected, support), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(rates::compute_fdp({}, support), 0.0);
    EXPECT_DOUBLE_EQ(rates::compute_tpp(selected, {}), 0.0);
    EXPECT_DOUBLE_EQ(rates::compute_precision(selected, support), 0.5);
    EXPECT_DOUBLE_EQ(rates::compute_recall(selected, support), 2.0 / 3.0);
}

TEST(EvalMetricsTest, RatesOnComplexCoefficientVectors) {
    // True beta: active at 0 and 2; estimate: active at 0 and 3
    ct::VectorXcd beta = ct::VectorXcd::Zero(4);
    beta(0) = ct::Scalar(1.0, 1.0);
    beta(2) = ct::Scalar(0.0, -2.0);

    ct::VectorXcd beta_hat = ct::VectorXcd::Zero(4);
    beta_hat(0) = ct::Scalar(0.5, -0.5);
    beta_hat(3) = ct::Scalar(0.0, 1e-3);

    // FDP = 1 false positive / 2 selected; TPP = 1 true positive / 2 active
    EXPECT_DOUBLE_EQ(rates::compute_fdp(beta_hat, beta), 0.5);
    EXPECT_DOUBLE_EQ(rates::compute_tpp(beta_hat, beta), 0.5);

    // Size mismatch throws
    ct::VectorXcd shorter = ct::VectorXcd::Zero(3);
    EXPECT_THROW(rates::compute_fdp(shorter, beta), std::invalid_argument);
}

} /* End of namespace ctrex::test::utils */
