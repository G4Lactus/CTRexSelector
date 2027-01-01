#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include <cmetrics/metrics.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

namespace ctrex::test::metrics {

// Inside the test namespace, whose last level has the same name
namespace metrics = ctrex::metrics;

TEST(MetricsTest, CountsOnIndexSets) {
    const std::vector<std::size_t> selected = {0, 2, 5, 7};
    const std::vector<std::size_t> support = {2, 3, 7};

    EXPECT_EQ(metrics::true_positives(selected, support), 2u);
    EXPECT_EQ(metrics::false_positives(selected, support), 2u);
    EXPECT_EQ(metrics::false_negatives(selected, support), 1u);

    EXPECT_EQ(metrics::true_positives({}, support), 0u);
    EXPECT_EQ(metrics::false_positives({}, support), 0u);
    EXPECT_EQ(metrics::false_negatives({}, support), 3u);
}

TEST(MetricsTest, RatesOnIndexSets) {
    const std::vector<std::size_t> selected = {0, 2, 5, 7};
    const std::vector<std::size_t> support = {2, 3, 7};

    EXPECT_DOUBLE_EQ(metrics::fdp(selected, support), 0.5);
    EXPECT_DOUBLE_EQ(metrics::tpp(selected, support), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(metrics::fdp({}, support), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp(selected, {}), 0.0);
    EXPECT_DOUBLE_EQ(metrics::precision(selected, support), 0.5);
    EXPECT_DOUBLE_EQ(metrics::recall(selected, support), 2.0 / 3.0);
}

/** @brief summary() has the numbers of the functions of its fields, also for an empty selection, an empty support
 *  and an index that is selected twice, and the F1 score is the harmonic mean of precision and recall. */
TEST(MetricsTest, TheSummaryHoldsTheNumbersOfTheSingleFunctions) {
    using Indices = std::vector<std::size_t>;
    const metrics::MetricsSummary counted = metrics::summary({0, 2, 5, 7, 9}, {2, 3, 7});
    EXPECT_EQ(counted.true_positives, 2u);
    EXPECT_EQ(counted.false_positives, 3u);
    EXPECT_EQ(counted.false_negatives, 1u);
    EXPECT_EQ(counted.f1, 0.5);  // 2 * 2 / (5 + 3)

    const std::vector<Indices> sets = {{}, {1}, {2, 3, 7}, {0, 2, 5, 7}, {7, 2, 7, 4, 2}, {0, 1, 2, 3, 4, 5, 6, 7}};
    for (const Indices& selected : sets) {
        for (const Indices& support : {Indices{}, Indices{1}, Indices{2, 3, 7}, Indices{0, 9}}) {
            const metrics::MetricsSummary all = metrics::summary(selected, support);
            EXPECT_EQ(all.true_positives, metrics::true_positives(selected, support));
            EXPECT_EQ(all.false_positives, metrics::false_positives(selected, support));
            EXPECT_EQ(all.false_negatives, metrics::false_negatives(selected, support));
            EXPECT_EQ(all.fdp, metrics::fdp(selected, support));
            EXPECT_EQ(all.tpp, metrics::tpp(selected, support));
            EXPECT_EQ(all.precision, metrics::precision(selected, support));
            EXPECT_EQ(all.f1, metrics::f1(selected, support));

            const double precision = metrics::precision(selected, support), recall = metrics::recall(selected, support);
            const double sum = precision + recall;
            EXPECT_DOUBLE_EQ(all.f1, sum == 0.0 ? 0.0 : 2.0 * precision * recall / sum);
        }
    }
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
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(beta_hat, beta), 0.5);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta_hat, beta), 0.5);

    // A coefficient with a modulus up to eps counts as zero: the entry of modulus 1e-3 leaves the selection,
    // and the true one of modulus sqrt(2) leaves the support at eps = 1.5
    EXPECT_DOUBLE_EQ(metrics::fdp_dense(beta_hat, beta, 1e-2), 0.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta, beta, 1.5), 1.0);
    EXPECT_DOUBLE_EQ(metrics::tpp_dense(beta_hat, beta, 0.75), 0.0);

    // Size mismatch throws
    ct::VectorXcd shorter = ct::VectorXcd::Zero(3);
    EXPECT_THROW(metrics::fdp_dense(shorter, beta), std::invalid_argument);
    EXPECT_THROW(metrics::tpp_dense(shorter, beta), std::invalid_argument);
}

/** @brief The convention 0/0 = 0: a measure with nothing to count in its denominator is 0. */
TEST(MetricsTest, ZeroOverZeroIsZero) {
    const std::vector<std::size_t> none;
    const std::vector<std::size_t> some = {1, 2, 5};
    EXPECT_EQ(metrics::fdp(none, some), 0.0);
    EXPECT_EQ(metrics::fdp(none, none), 0.0);
    EXPECT_EQ(metrics::precision(none, some), 0.0);
    EXPECT_EQ(metrics::precision(none, none), 0.0);
    EXPECT_EQ(metrics::tpp(some, none), 0.0);
    EXPECT_EQ(metrics::tpp(none, none), 0.0);
    EXPECT_EQ(metrics::recall(some, none), 0.0);
    EXPECT_EQ(metrics::recall(none, none), 0.0);

    // Coefficient vectors without a non-zero entry
    const ct::VectorXcd zero = ct::VectorXcd::Zero(4);
    ct::VectorXcd beta = zero;
    beta(1) = ct::Scalar(0.0, 1.0);
    EXPECT_EQ(metrics::fdp_dense(zero, beta), 0.0);
    EXPECT_EQ(metrics::fdp_dense(zero, zero), 0.0);
    EXPECT_EQ(metrics::tpp_dense(beta, zero), 0.0);
    EXPECT_EQ(metrics::tpp_dense(zero, zero), 0.0);
}

/** @brief Under the null model every selected variable is false, so the FDP of a selection is 1. */
TEST(MetricsTest, ASelectionUnderTheNullModelHasTheFdpOne) {
    const std::vector<std::size_t> none;
    const std::vector<std::size_t> some = {1, 2, 5};
    EXPECT_EQ(metrics::false_positives(some, none), 3u);
    EXPECT_EQ(metrics::fdp(some, none), 1.0);

    const ct::VectorXcd zero = ct::VectorXcd::Zero(4);
    ct::VectorXcd beta_hat = zero;
    beta_hat(1) = ct::Scalar(0.0, 1.0);
    EXPECT_EQ(metrics::fdp_dense(beta_hat, zero), 1.0);
}

} /* End of namespace ctrex::test::metrics */
