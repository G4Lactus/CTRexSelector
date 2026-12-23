#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cml_methods/clustering/hierarchical/hclust.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cutils/random/portable_distributions.hpp>

namespace hc = ctrex::cml_methods::clustering::hierarchical;
namespace stats = ctrex::cml_methods::stats;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace ct = ctrex::cutils::types;
namespace rnd = ctrex::cutils::random;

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
    const auto merges = hc::hclust(D_, hc::LinkageMethod::SINGLE);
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
    const auto complete = hc::hclust(D_, hc::LinkageMethod::COMPLETE);
    EXPECT_NEAR(complete[2].distance, 1.0, 1e-15);  // max cross distance

    const auto average = hc::hclust(D_, hc::LinkageMethod::AVERAGE);
    EXPECT_NEAR(average[2].distance, 0.85, 1e-15);  // mean cross distance
}

TEST_F(HClustTest, WardD2HeightsAreMonotone) {
    const auto merges = hc::hclust(D_, hc::LinkageMethod::WARD_D2);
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
    const auto merges = hc::hclust(D_, hc::LinkageMethod::SINGLE);

    // Cut below all merges: singletons, numbered by observation order
    EXPECT_EQ(hc::cut_tree_by_height(merges, 4, 0.05),
              (std::vector<int>{1, 2, 3, 4}));

    // Cut between pair merges and the final merge: two pair clusters
    EXPECT_EQ(hc::cut_tree_by_height(merges, 4, 0.5),
              (std::vector<int>{1, 1, 2, 2}));

    // Cut at/above the last height: everything together (h <= applied)
    EXPECT_EQ(hc::cut_tree_by_height(merges, 4, 0.7),
              (std::vector<int>{1, 1, 1, 1}));

    // Grouping helper
    const auto clusters =
        hc::clusters_from_labels(hc::cut_tree_by_height(merges, 4, 0.5));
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

    const ct::MatrixXd dist = stats::corr_distance_matrix(X);
    for (auto method : {hc::LinkageMethod::SINGLE, hc::LinkageMethod::COMPLETE,
                        hc::LinkageMethod::AVERAGE, hc::LinkageMethod::WARD_D2}) {
        const auto merges = hc::hclust(dist, method);
        const auto labels = hc::cut_tree_by_height(merges, p, 0.5);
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
    namespace fpc = ctrex::cutils::fp_classify;

    ct::MatrixXd bad = D_;
    bad(1, 3) = fpc::quiet_nan();
    bad(3, 1) = fpc::quiet_nan();
    EXPECT_THROW(hc::hclust(bad, hc::LinkageMethod::WARD_D2),
                 std::invalid_argument);

    ct::MatrixXd inf_dist = D_;
    inf_dist(0, 2) = std::numeric_limits<double>::infinity();
    inf_dist(2, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(hc::hclust(inf_dist, hc::LinkageMethod::SINGLE),
                 std::invalid_argument);
}

/** @brief WARD_D2 refuses a finite distance whose square overflows, at the entry. */
TEST_F(HClustTest, WardD2RefusesADistanceWhoseSquareOverflows) {
    const ct::MatrixXd huge = D_ * 1.4e155;  // entries 1.4e154 .. 1.4e155, all finite
    EXPECT_THROW(hc::hclust(huge, hc::LinkageMethod::WARD_D2), std::invalid_argument);
    // the other linkages work on the distances themselves and cluster them
    for (auto method : {hc::LinkageMethod::SINGLE, hc::LinkageMethod::COMPLETE, hc::LinkageMethod::AVERAGE}) {
        const auto merges = hc::hclust(huge, method);
        ASSERT_EQ(merges.size(), 3u);
        EXPECT_EQ(hc::cut_tree_by_height(merges, 4, 0.5e155), (std::vector<int>{1, 1, 2, 2}));
    }
}

/** @brief A linkage update that overflows throws instead of indexing with the no-neighbor sentinel. */
TEST_F(HClustTest, OverflowingLinkageUpdateThrows) {
    // squares finite (1.69e308 at most), the Ward recurrence (s_i + s_k) d_ik^2 overflows after the first merge
    EXPECT_THROW(hc::hclust(D_ * 1.3e154, hc::LinkageMethod::WARD_D2), std::runtime_error);

    // every off-diagonal entry at 1e308: the average of two of them overflows in its sum
    for (Eigen::Index p : {3, 4, 6}) {
        ct::MatrixXd dist = ct::MatrixXd::Constant(p, p, 1e308);
        dist.diagonal().setZero();
        EXPECT_THROW(hc::hclust(dist, hc::LinkageMethod::AVERAGE), std::runtime_error) << "p = " << p;
        const auto single = hc::hclust(dist, hc::LinkageMethod::SINGLE);
        ASSERT_EQ(single.size(), static_cast<std::size_t>(p - 1));
        EXPECT_EQ(single.back().distance, 1e308);
    }
}

/** @brief An asymmetric matrix whose nearest neighbors form a cycle ends in a throw, not in an endless chain. */
TEST_F(HClustTest, NearestNeighborCycleThrows) {
    // row-wise nearest neighbors 0 -> 1 -> 2 -> 0, each strictly nearer than the predecessor
    ct::MatrixXd dist(3, 3);
    dist << 0.0, 1.0, 2.0,
            2.0, 0.0, 1.0,
            1.0, 2.0, 0.0;
    EXPECT_THROW(hc::hclust(dist, hc::LinkageMethod::SINGLE), std::runtime_error);
}

namespace {

/** @brief Returns the distance matrix |x_i - x_j| of the five points x = {0, 2, 5, 10, 16}. */
ct::MatrixXd five_point_distances() {
    const double x[] = {0.0, 2.0, 5.0, 10.0, 16.0};
    ct::MatrixXd dist(5, 5);
    for (Eigen::Index i = 0; i < 5; ++i) {
        for (Eigen::Index j = 0; j < 5; ++j) {
            dist(i, j) = std::abs(x[i] - x[j]);
        }
    }
    return dist;
}

} // namespace

/** @brief Every malformed shape of a merge list throws before the cut indexes with it. */
TEST_F(HClustTest, CutreeRejectsMalformedMerges) {
    const auto merges = hc::hclust(five_point_distances(), hc::LinkageMethod::SINGLE);
    ASSERT_EQ(merges.size(), 4u);
    EXPECT_EQ(hc::cut_tree_by_height(merges, 5, 3.5), (std::vector<int>{1, 1, 1, 2, 3}));

    // A row count that does not fit p: a prefix of the tree, or the tree of 5 objects cut for 4 or 6
    const std::vector<hc::MergeStep> two(merges.begin(), merges.begin() + 2);
    EXPECT_THROW(hc::cut_tree_by_height(two, 5, 3.5), std::invalid_argument);
    EXPECT_THROW(hc::cut_tree_by_height(merges, 4, 3.5), std::invalid_argument);
    EXPECT_THROW(hc::cut_tree_by_height(merges, 6, 3.5), std::invalid_argument);

    // A cluster id that does not exist yet at that step (5 = p at merge 0), or a negative id
    auto bad = merges;
    bad[0].cluster2 = 5;
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);
    bad = merges;
    bad[0].cluster1 = -1;
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);
    bad = merges;
    bad[3].cluster1 = 8;  // the id merge 3 itself creates
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // A self-merge
    bad = merges;
    bad[0].cluster2 = bad[0].cluster1;
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // An id consumed twice (objects 0 and 1 were merged in step 0)
    bad = merges;
    bad[1].cluster1 = 0;
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // A non-finite height
    bad = merges;
    bad[1].distance = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);
    bad = merges;
    bad[3].distance = std::numeric_limits<double>::infinity();
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // Heights out of order are refused instead of cut as they stand
    bad = merges;
    std::swap(bad[0].distance, bad[3].distance);
    EXPECT_THROW(hc::cut_tree_by_height(bad, 5, 10.0), std::invalid_argument);
}

/** @brief The recorded sizes must be the sums of the two merged clusters, and p must be at least 1. */
TEST_F(HClustTest, CutreeChecksSizesAndTheObjectCount) {
    const auto merges = hc::hclust(five_point_distances(), hc::LinkageMethod::SINGLE);
    ASSERT_EQ(merges.size(), 4u);

    auto wrong = merges;
    wrong[0].new_cluster_size += 1;
    EXPECT_THROW(hc::cut_tree_by_height(wrong, 5, 3.5), std::invalid_argument);
    wrong = merges;
    wrong[2].new_cluster_size = 3;  // merge 2 joins the 3-object cluster with one object
    try {
        hc::cut_tree_by_height(wrong, 5, 3.5);
        ADD_FAILURE() << "a wrong recorded size passed";
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        EXPECT_NE(text.find("cut_tree_by_height: merge 2 records 3 objects, while its two clusters hold 4"),
                  std::string::npos) << text;
    }

    EXPECT_THROW(hc::cut_tree_by_height({}, 0, 1.0), std::invalid_argument);
    EXPECT_THROW(hc::cut_tree_by_height({}, -3, 1.0), std::invalid_argument);
    EXPECT_EQ(hc::cut_tree_by_height({}, 1, 1.0), (std::vector<int>{1}));
}

/** @brief A label below 1 is refused before it indexes the cluster list. */
TEST_F(HClustTest, ClustersFromLabelsRejectsLabelsBelowOne) {
    EXPECT_THROW(hc::clusters_from_labels({1, 2, 0}), std::invalid_argument);
    EXPECT_THROW(hc::clusters_from_labels({-1, 1}), std::invalid_argument);
    EXPECT_TRUE(hc::clusters_from_labels({}).empty());
    const auto clusters = hc::clusters_from_labels({2, 1, 2});
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_EQ(clusters[0], (std::vector<Eigen::Index>{1}));
    EXPECT_EQ(clusters[1], (std::vector<Eigen::Index>{0, 2}));
}

/**
 * @brief The merges of hclust() pass the cut's checks, also on tied distances where a rounding inversion lets
 * the height sort move a merge before the merge it builds on; every recorded size is then the sum of the two
 * clusters the merge joins in the emitted order.
 */
TEST_F(HClustTest, OwnMergesPassTheCutChecksOnTiedDistances) {
    for (int k = 300; k < 400; ++k) {
        // a close pair {0, 1}, every other distance equal to tie
        const double tie = k / 997.0;
        ct::MatrixXd dist = ct::MatrixXd::Constant(4, 4, tie);
        dist.diagonal().setZero();
        dist(0, 1) = dist(1, 0) = 0.1;
        for (auto method : {hc::LinkageMethod::SINGLE, hc::LinkageMethod::COMPLETE,
                            hc::LinkageMethod::AVERAGE, hc::LinkageMethod::WARD_D2}) {
            const auto merges = hc::hclust(dist, method);
            EXPECT_NO_THROW(hc::cut_tree_by_height(merges, 4, tie)) << "tie " << tie;
            std::vector<Eigen::Index> size(7, 1);
            for (std::size_t t = 0; t < merges.size(); ++t) {
                size[4 + t] = size[static_cast<std::size_t>(merges[t].cluster1)] +
                              size[static_cast<std::size_t>(merges[t].cluster2)];
                EXPECT_EQ(merges[t].new_cluster_size, size[4 + t]) << "tie " << tie << ", merge " << t;
            }
        }
    }
}

} /* End of namespace ctrex::test::ml_methods */
