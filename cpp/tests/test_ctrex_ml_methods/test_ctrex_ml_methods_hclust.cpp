#include <gtest/gtest.h>

#include <limits>
#include <random>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

namespace hc = ctrex::ctrex_ml_methods::clustering::hierarchical;
namespace stats = ctrex::ctrex_ml_methods::stats;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;
namespace rnd = ctrex::ctrex_utils::random;

namespace ctrex::test::ml_methods {

class HClustTest : public ::testing::Test {
protected:
    // Two tight pairs {0,1} and {2,3} with large cross distances
    ct::MatrixXd D_;

    void SetUp() override {
        D_.resize(4, 4);
        D_ << 0.0, 0.1, 0.8, 0.9,
              0.1, 0.0, 0.7, 1.0,
              0.8, 0.7, 0.0, 0.2,
              0.9, 1.0, 0.2, 0.0;
    }
};

TEST_F(HClustTest, SingleLinkageHeights) {
    const auto merges = hc::hclust(D_, hc::LinkageMethod::Single);
    ASSERT_EQ(merges.size(), 3u);
    EXPECT_NEAR(merges[0].distance, 0.1, 1e-15);
    EXPECT_NEAR(merges[1].distance, 0.2, 1e-15);
    EXPECT_NEAR(merges[2].distance, 0.7, 1e-15);  // min cross distance

    // Canonical ids: pairs first, then the two pair-clusters
    EXPECT_EQ(std::min(merges[0].cluster1, merges[0].cluster2), 0);
    EXPECT_EQ(std::max(merges[0].cluster1, merges[0].cluster2), 1);
    EXPECT_EQ(std::min(merges[2].cluster1, merges[2].cluster2), 4);
    EXPECT_EQ(std::max(merges[2].cluster1, merges[2].cluster2), 5);
    EXPECT_EQ(merges[2].new_cluster_size, 4);
}

TEST_F(HClustTest, CompleteAndAverageLinkageHeights) {
    const auto complete = hc::hclust(D_, hc::LinkageMethod::Complete);
    EXPECT_NEAR(complete[2].distance, 1.0, 1e-15);  // max cross distance

    const auto average = hc::hclust(D_, hc::LinkageMethod::Average);
    EXPECT_NEAR(average[2].distance, 0.85, 1e-15);  // mean cross distance
}

TEST_F(HClustTest, WardD2HeightsAreMonotone) {
    const auto merges = hc::hclust(D_, hc::LinkageMethod::WardD2);
    ASSERT_EQ(merges.size(), 3u);
    EXPECT_NEAR(merges[0].distance, 0.1, 1e-15);
    EXPECT_NEAR(merges[1].distance, 0.2, 1e-15);
    // Ward.D2 recurrence on squared distances (hand-computed): sqrt(1.445)
    EXPECT_NEAR(merges[2].distance, std::sqrt(1.445), 1e-12);
    for (std::size_t t = 1; t < merges.size(); ++t) {
        EXPECT_GE(merges[t].distance, merges[t - 1].distance);
    }
}

TEST_F(HClustTest, CutreeMatchesRSemantics) {
    const auto merges = hc::hclust(D_, hc::LinkageMethod::Single);

    // Cut below all merges: singletons, numbered by observation order
    EXPECT_EQ(hc::cutreeByHeight(merges, 4, 0.05),
              (std::vector<int>{1, 2, 3, 4}));

    // Cut between pair merges and the final merge: two pair clusters
    EXPECT_EQ(hc::cutreeByHeight(merges, 4, 0.5),
              (std::vector<int>{1, 1, 2, 2}));

    // Cut at/above the last height: everything together (h <= applied)
    EXPECT_EQ(hc::cutreeByHeight(merges, 4, 0.7),
              (std::vector<int>{1, 1, 1, 1}));

    // Grouping helper
    const auto clusters =
        hc::clustersFromLabels(hc::cutreeByHeight(merges, 4, 0.5));
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_EQ(clusters[0], (std::vector<Eigen::Index>{0, 1}));
    EXPECT_EQ(clusters[1], (std::vector<Eigen::Index>{2, 3}));
}

TEST_F(HClustTest, RecoversCorrelatedComplexGroups) {
    // 3 groups of 4 columns; within-group columns are phase-rotated copies
    // plus small noise => coherence distance within groups is near 0
    constexpr Eigen::Index n = 60, p = 12;
    ct::MatrixXcd base(n, 3), noise(n, p);
    dg::generate_dummies(base, n, 3, 5);
    dg::generate_dummies(noise, n, p, 6);

    std::mt19937 gen(9);
    rnd::UniformReal phase(0.0, 6.28);
    ct::MatrixXcd X(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const double theta = phase(gen);
        X.col(j) = base.col(j / 4) *
                       ct::Scalar(std::cos(theta), std::sin(theta)) +
                   0.05 * noise.col(j);
    }

    const ct::MatrixXd dist = stats::correlationDistanceMatrix(X);
    for (auto method : {hc::LinkageMethod::Single, hc::LinkageMethod::Complete,
                        hc::LinkageMethod::Average, hc::LinkageMethod::WardD2}) {
        const auto merges = hc::hclust(dist, method);
        const auto labels = hc::cutreeByHeight(merges, p, 0.5);
        // First-appearance numbering => group g gets label g + 1
        for (Eigen::Index j = 0; j < p; ++j) {
            EXPECT_EQ(labels[static_cast<std::size_t>(j)],
                      static_cast<int>(j / 4) + 1)
                << "method failed at column " << j;
        }
    }
}

TEST_F(HClustTest, RejectsNonFiniteDistances) {
    // A NaN distance silently breaks the NN-chain invariant (no nearest
    // neighbor is ever found) and degenerates into out-of-range indexing —
    // the demo-07 crash class. The input must be rejected loudly.
    namespace fpc = ctrex::ctrex_utils::fp_classify;

    ct::MatrixXd bad = D_;
    bad(1, 3) = fpc::quiet_nan();
    bad(3, 1) = fpc::quiet_nan();
    EXPECT_THROW(hc::hclust(bad, hc::LinkageMethod::WardD2),
                 std::invalid_argument);

    ct::MatrixXd inf_dist = D_;
    inf_dist(0, 2) = std::numeric_limits<double>::infinity();
    inf_dist(2, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(hc::hclust(inf_dist, hc::LinkageMethod::Single),
                 std::invalid_argument);
}

} /* End of namespace ctrex::test::ml_methods */
