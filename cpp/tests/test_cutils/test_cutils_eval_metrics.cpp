#include <gtest/gtest.h>

#include <vector>

#include <cmetrics/metrics.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace counts = ctrex::cmetrics;
namespace rates = ctrex::cmetrics;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::utils {

TEST(MetricsTest, CountsOnIndexSets) {
    const std::vector<std::size_t> selected = {0, 2, 5, 7};
    const std::vector<std::size_t> support = {2, 3, 7};

    EXPECT_EQ(counts::true_positives(selected, support), 2u);
    EXPECT_EQ(counts::false_positives(selected, support), 2u);
    EXPECT_EQ(counts::false_negatives(selected, support), 1u);

    EXPECT_EQ(counts::true_positives({}, support), 0u);
    EXPECT_EQ(counts::false_positives({}, support), 0u);
    EXPECT_EQ(counts::false_negatives({}, support), 3u);
}

TEST(MetricsTest, RatesOnIndexSets) {
    const std::vector<std::size_t> selected = {0, 2, 5, 7};
    const std::vector<std::size_t> support = {2, 3, 7};

    EXPECT_DOUBLE_EQ(rates::fdp(selected, support), 0.5);
    EXPECT_DOUBLE_EQ(rates::tpp(selected, support), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(rates::fdp({}, support), 0.0);
    EXPECT_DOUBLE_EQ(rates::tpp(selected, {}), 0.0);
    EXPECT_DOUBLE_EQ(rates::precision(selected, support), 0.5);
    EXPECT_DOUBLE_EQ(rates::recall(selected, support), 2.0 / 3.0);
}

TEST(MetricsTest, RatesOnComplexCoefficientVectors) {
    // True beta: active at 0 and 2; estimate: active at 0 and 3
    ct::VectorXcd beta = ct::VectorXcd::Zero(4);
    beta(0) = ct::Scalar(1.0, 1.0);
    beta(2) = ct::Scalar(0.0, -2.0);

    ct::VectorXcd beta_hat = ct::VectorXcd::Zero(4);
    beta_hat(0) = ct::Scalar(0.5, -0.5);
    beta_hat(3) = ct::Scalar(0.0, 1e-3);

    // FDP = 1 false positive / 2 selected; TPP = 1 true positive / 2 active
    EXPECT_DOUBLE_EQ(rates::fdp_dense(beta_hat, beta), 0.5);
    EXPECT_DOUBLE_EQ(rates::tpp_dense(beta_hat, beta), 0.5);

    // Size mismatch throws
    ct::VectorXcd shorter = ct::VectorXcd::Zero(3);
    EXPECT_THROW(rates::fdp_dense(shorter, beta), std::invalid_argument);
}

} /* End of namespace ctrex::test::utils */
