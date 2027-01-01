#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace stats = ctrex::ml_methods::stats;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;
namespace rnd = ctrex::utils::random;

namespace ctrex::test::ml_methods {

class AgglomerativeClusterTest : public ::testing::Test {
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

TEST_F(AgglomerativeClusterTest, SingleLinkageHeights) {
    const auto merges = hac::agglomerative_cluster(D_, hac::LinkageMethod::SINGLE);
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

TEST_F(AgglomerativeClusterTest, CompleteAndAverageLinkageHeights) {
    const auto complete = hac::agglomerative_cluster(D_, hac::LinkageMethod::COMPLETE);
    EXPECT_NEAR(complete[2].distance, 1.0, 1e-15);  // max cross distance

    const auto average = hac::agglomerative_cluster(D_, hac::LinkageMethod::AVERAGE);
    EXPECT_NEAR(average[2].distance, 0.85, 1e-15);  // mean cross distance
}

/** @brief WPGMA gives the merges and the heights of R's hclust(method = "mcquitty") on seven objects without ties.
 *  Average linkage merges the pair {2, 6} with {1, 3, 4, 5} first there, WPGMA merges object 0 with these four.
 *  The numbers come from: d <- matrix(0, 7, 7); d[lower.tri(d)] <- v; fit <- hclust(as.dist(d), method = "mcquitty")
 *  with v the entries of below in the order of the columns, then fit$merge and sprintf("%.17g", fit$height). */
TEST_F(AgglomerativeClusterTest, WpgmaMatchesTheMcquittyLinkageOfR) {
    const std::vector<double> below = {0.7, 0.61, 0.83, 0.79, 0.45, 0.89, 0.75, 0.23, 0.07, 0.42, 0.62,
                                       0.51, 0.57, 0.8, 0.2, 0.3, 0.31, 0.77, 0.55, 0.58, 0.6};
    constexpr Eigen::Index p = 7;
    ct::MatrixXd dist = ct::MatrixXd::Zero(p, p);
    std::size_t entry = 0;
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = j + 1; i < p; ++i) { dist(i, j) = dist(j, i) = below[entry++]; }
    }

    // fit$merge: -i is object i, counted from 1, and t is the cluster of merge t. Here they are i - 1 and p + t - 1.
    const std::vector<std::pair<int, int>> merge = {{-2, -5}, {-3, -7}, {-4, 1}, {-6, 3}, {-1, 4}, {2, 5}};
    const std::vector<double> height = {0.070000000000000007, 0.20000000000000001, 0.26500000000000001,
                                        0.39749999999999996, 0.61875000000000002, 0.70874999999999999};
    const auto id = [](int r) { return r < 0 ? Eigen::Index{-r - 1} : p + r - 1; };

    const auto merges = hac::agglomerative_cluster(dist, hac::LinkageMethod::WPGMA);
    ASSERT_EQ(merges.size(), merge.size());
    for (std::size_t t = 0; t < merges.size(); ++t) {
        EXPECT_EQ(std::minmax({merges[t].cluster1, merges[t].cluster2}),
                  std::minmax({id(merge[t].first), id(merge[t].second)})) << "merge " << t;
        EXPECT_NEAR(merges[t].distance, height[t], 1e-15) << "merge " << t;
    }
}

TEST_F(AgglomerativeClusterTest, WardHeightsAreMonotone) {
    const auto merges = hac::agglomerative_cluster(D_, hac::LinkageMethod::WARD);
    ASSERT_EQ(merges.size(), 3u);
    EXPECT_NEAR(merges[0].distance, 0.1, 1e-15);
    EXPECT_NEAR(merges[1].distance, 0.2, 1e-15);
    // Ward's recurrence on squared distances (hand-computed): sqrt(1.445)
    EXPECT_NEAR(merges[2].distance, std::sqrt(1.445), 1e-12);
    for (std::size_t t = 1; t < merges.size(); ++t) {
        EXPECT_GE(merges[t].distance, merges[t - 1].distance);
    }
}

TEST_F(AgglomerativeClusterTest, CutreeMatchesRSemantics) {
    const auto merges = hac::agglomerative_cluster(D_, hac::LinkageMethod::SINGLE);

    // Cut below all merges: singletons, numbered by observation order
    EXPECT_EQ(hac::cut_tree_by_height(merges, 4, 0.05),
              (std::vector<int>{1, 2, 3, 4}));

    // Cut between pair merges and the final merge: two pair clusters
    EXPECT_EQ(hac::cut_tree_by_height(merges, 4, 0.5),
              (std::vector<int>{1, 1, 2, 2}));

    // Cut at/above the last height: everything together (h <= applied)
    EXPECT_EQ(hac::cut_tree_by_height(merges, 4, 0.7),
              (std::vector<int>{1, 1, 1, 1}));

    // Grouping helper
    const auto clusters =
        hac::group_indices_by_label(hac::cut_tree_by_height(merges, 4, 0.5));
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_EQ(clusters[0], (std::vector<Eigen::Index>{0, 1}));
    EXPECT_EQ(clusters[1], (std::vector<Eigen::Index>{2, 3}));
}

TEST_F(AgglomerativeClusterTest, RecoversCorrelatedComplexGroups) {
    // 3 groups of 4 columns; within-group columns are phase-rotated copies
    // plus small noise => coherence distance within groups is near 0
    constexpr Eigen::Index n = 60, p = 12;
    ct::MatrixXcd base(n, 3), noise(n, p);
    dummygen::generate_dummies(base, n, 3, 5);
    dummygen::generate_dummies(noise, n, p, 6);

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
    for (auto method : {hac::LinkageMethod::SINGLE, hac::LinkageMethod::COMPLETE,
                        hac::LinkageMethod::AVERAGE, hac::LinkageMethod::WARD}) {
        const auto merges = hac::agglomerative_cluster(dist, method);
        const auto labels = hac::cut_tree_by_height(merges, p, 0.5);
        // First-appearance numbering => group g gets label g + 1
        for (Eigen::Index j = 0; j < p; ++j) {
            EXPECT_EQ(labels[static_cast<std::size_t>(j)],
                      static_cast<int>(j / 4) + 1)
                << "method failed at column " << j;
        }
    }
}

TEST_F(AgglomerativeClusterTest, RejectsNonFiniteDistances) {
    // A NaN distance compares false with everything, so no closest pair is
    // found. The input must be rejected at the entry.
    namespace fpc = ctrex::utils::fp_classify;

    ct::MatrixXd bad = D_;
    bad(1, 3) = fpc::quiet_nan();
    bad(3, 1) = fpc::quiet_nan();
    EXPECT_THROW(hac::agglomerative_cluster(bad, hac::LinkageMethod::WARD),
                 std::invalid_argument);

    ct::MatrixXd inf_dist = D_;
    inf_dist(0, 2) = std::numeric_limits<double>::infinity();
    inf_dist(2, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(hac::agglomerative_cluster(inf_dist, hac::LinkageMethod::SINGLE),
                 std::invalid_argument);
}

/** @brief WARD refuses a finite distance whose square overflows, at the entry. */
TEST_F(AgglomerativeClusterTest, WardRefusesADistanceWhoseSquareOverflows) {
    const ct::MatrixXd huge = D_ * 1.4e155;  // entries 1.4e154 .. 1.4e155, all finite
    EXPECT_THROW(hac::agglomerative_cluster(huge, hac::LinkageMethod::WARD), std::invalid_argument);
    // the other linkages work on the distances themselves and cluster them
    for (auto method : {hac::LinkageMethod::SINGLE, hac::LinkageMethod::COMPLETE, hac::LinkageMethod::AVERAGE}) {
        const auto merges = hac::agglomerative_cluster(huge, method);
        ASSERT_EQ(merges.size(), 3u);
        EXPECT_EQ(hac::cut_tree_by_height(merges, 4, 0.5e155), (std::vector<int>{1, 1, 2, 2}));
    }
}

/** @brief A linkage update that overflows throws instead of indexing with the no-neighbor sentinel. */
TEST_F(AgglomerativeClusterTest, OverflowingLinkageUpdateThrows) {
    // squares finite (1.69e308 at most), the Ward recurrence (s_i + s_k) d_ik^2 overflows after the first merge
    EXPECT_THROW(hac::agglomerative_cluster(D_ * 1.3e154, hac::LinkageMethod::WARD), std::runtime_error);

    // every off-diagonal entry at 1e308: the average of two of them overflows in its sum
    for (Eigen::Index p : {3, 4, 6}) {
        ct::MatrixXd dist = ct::MatrixXd::Constant(p, p, 1e308);
        dist.diagonal().setZero();
        EXPECT_THROW(hac::agglomerative_cluster(dist, hac::LinkageMethod::AVERAGE), std::runtime_error) << "p = " << p;
        const auto single = hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE);
        ASSERT_EQ(single.size(), static_cast<std::size_t>(p - 1));
        EXPECT_EQ(single.back().distance, 1e308);
    }
}

/** @brief An asymmetric matrix is read by its lower triangle, as R's dist object holds it: its merges are those of
 *  the symmetric matrix with that triangle. The row-wise nearest neighbors of this one form a cycle. */
TEST_F(AgglomerativeClusterTest, AnAsymmetricMatrixIsReadByItsLowerTriangle) {
    ct::MatrixXd dist(3, 3);
    dist << 0.0, 1.0, 2.0,
            2.0, 0.0, 1.0,
            1.0, 2.0, 0.0;
    ct::MatrixXd symmetric(3, 3);
    symmetric << 0.0, 2.0, 1.0,
                 2.0, 0.0, 2.0,
                 1.0, 2.0, 0.0;
    for (auto method : {hac::LinkageMethod::SINGLE, hac::LinkageMethod::COMPLETE,
                        hac::LinkageMethod::AVERAGE, hac::LinkageMethod::WARD}) {
        const auto merges = hac::agglomerative_cluster(dist, method);
        const auto expected = hac::agglomerative_cluster(symmetric, method);
        ASSERT_EQ(merges.size(), 2u);
        for (std::size_t t = 0; t < 2; ++t) {
            EXPECT_EQ(merges[t].cluster1, expected[t].cluster1);
            EXPECT_EQ(merges[t].cluster2, expected[t].cluster2);
            EXPECT_EQ(merges[t].distance, expected[t].distance);
            EXPECT_EQ(merges[t].new_cluster_size, expected[t].new_cluster_size);
        }
        // objects 0 and 2 lie at the distance 1 of the lower triangle
        EXPECT_EQ(merges[0].cluster1, 0);
        EXPECT_EQ(merges[0].cluster2, 2);
        EXPECT_EQ(merges[0].distance, 1.0);
    }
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
TEST_F(AgglomerativeClusterTest, CutreeRejectsMalformedMerges) {
    const auto merges = hac::agglomerative_cluster(five_point_distances(), hac::LinkageMethod::SINGLE);
    ASSERT_EQ(merges.size(), 4u);
    EXPECT_EQ(hac::cut_tree_by_height(merges, 5, 3.5), (std::vector<int>{1, 1, 1, 2, 3}));

    // A row count that does not fit n_objects: a prefix of the tree, or the tree of 5 objects cut for 4 or 6
    const std::vector<hac::MergeStep> two(merges.begin(), merges.begin() + 2);
    EXPECT_THROW(hac::cut_tree_by_height(two, 5, 3.5), std::invalid_argument);
    EXPECT_THROW(hac::cut_tree_by_height(merges, 4, 3.5), std::invalid_argument);
    EXPECT_THROW(hac::cut_tree_by_height(merges, 6, 3.5), std::invalid_argument);

    // A cluster id that does not exist yet at that step (5 = n_objects at merge 0), or a negative id
    auto bad = merges;
    bad[0].cluster2 = 5;
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);
    bad = merges;
    bad[0].cluster1 = -1;
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);
    bad = merges;
    bad[3].cluster1 = 8;  // the id merge 3 itself creates
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // A self-merge
    bad = merges;
    bad[0].cluster2 = bad[0].cluster1;
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // An id consumed twice (objects 0 and 1 were merged in step 0)
    bad = merges;
    bad[1].cluster1 = 0;
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // A non-finite height
    bad = merges;
    bad[1].distance = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);
    bad = merges;
    bad[3].distance = std::numeric_limits<double>::infinity();
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 3.5), std::invalid_argument);

    // Heights out of order are refused instead of cut as they stand
    bad = merges;
    std::swap(bad[0].distance, bad[3].distance);
    EXPECT_THROW(hac::cut_tree_by_height(bad, 5, 10.0), std::invalid_argument);
}

/** @brief The recorded sizes must be the sums of the two merged clusters, and n_objects must be at least 1. */
TEST_F(AgglomerativeClusterTest, CutreeChecksSizesAndTheObjectCount) {
    const auto merges = hac::agglomerative_cluster(five_point_distances(), hac::LinkageMethod::SINGLE);
    ASSERT_EQ(merges.size(), 4u);

    auto wrong = merges;
    wrong[0].new_cluster_size += 1;
    EXPECT_THROW(hac::cut_tree_by_height(wrong, 5, 3.5), std::invalid_argument);
    wrong = merges;
    wrong[2].new_cluster_size = 3;  // merge 2 joins the 3-object cluster with one object
    try {
        hac::cut_tree_by_height(wrong, 5, 3.5);
        ADD_FAILURE() << "a wrong recorded size passed";
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        EXPECT_NE(text.find("cut_tree_by_height: merge 2 records 3 objects, while its two clusters hold 4"),
                  std::string::npos) << text;
    }

    EXPECT_THROW(hac::cut_tree_by_height({}, 0, 1.0), std::invalid_argument);
    EXPECT_THROW(hac::cut_tree_by_height({}, -3, 1.0), std::invalid_argument);
    EXPECT_EQ(hac::cut_tree_by_height({}, 1, 1.0), (std::vector<int>{1}));
}

/** @brief A label below 1 is refused before it indexes the cluster list. */
TEST_F(AgglomerativeClusterTest, GroupIndicesByLabelRejectsLabelsBelowOne) {
    EXPECT_THROW(hac::group_indices_by_label({1, 2, 0}), std::invalid_argument);
    EXPECT_THROW(hac::group_indices_by_label({-1, 1}), std::invalid_argument);
    EXPECT_TRUE(hac::group_indices_by_label({}).empty());
    const auto clusters = hac::group_indices_by_label({2, 1, 2});
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_EQ(clusters[0], (std::vector<Eigen::Index>{1}));
    EXPECT_EQ(clusters[1], (std::vector<Eigen::Index>{0, 2}));
}

/**
 * @brief The merges of agglomerative_cluster() pass the cut's checks, also on tied distances where a linkage
 * update rounds below the level it belongs to; every recorded size is then the sum of the two clusters the merge
 * joins in the emitted order.
 */
TEST_F(AgglomerativeClusterTest, OwnMergesPassTheCutChecksOnTiedDistances) {
    for (int k = 300; k < 400; ++k) {
        // a close pair {0, 1}, every other distance equal to tie
        const double tie = k / 997.0;
        ct::MatrixXd dist = ct::MatrixXd::Constant(4, 4, tie);
        dist.diagonal().setZero();
        dist(0, 1) = dist(1, 0) = 0.1;
        for (auto method : {hac::LinkageMethod::SINGLE, hac::LinkageMethod::COMPLETE,
                            hac::LinkageMethod::AVERAGE, hac::LinkageMethod::WARD}) {
            const auto merges = hac::agglomerative_cluster(dist, method);
            EXPECT_NO_THROW(hac::cut_tree_by_height(merges, 4, tie)) << "tie " << tie;
            std::vector<Eigen::Index> size(7, 1);
            for (std::size_t t = 0; t < merges.size(); ++t) {
                size[4 + t] = size[static_cast<std::size_t>(merges[t].cluster1)] +
                              size[static_cast<std::size_t>(merges[t].cluster2)];
                EXPECT_EQ(merges[t].new_cluster_size, size[4 + t]) << "tie " << tie << ", merge " << t;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Tied distances
// ------------------------------------------------------------------------------------------------

namespace {

const double tolerance = std::ldexp(1.0, -32);
const std::vector<hac::LinkageMethod> all_linkages = {hac::LinkageMethod::SINGLE, hac::LinkageMethod::COMPLETE,
                                                     hac::LinkageMethod::AVERAGE, hac::LinkageMethod::WPGMA,
                                                     hac::LinkageMethod::WARD};

/** @brief Returns the distances of four objects in a row: d01, d12 and d23 between neighbors, 1 between the
 *  objects two apart and 0.775 between the two ends. */
ct::MatrixXd four_in_a_row(double d01, double d12, double d23) {
    ct::MatrixXd dist = ct::MatrixXd::Zero(4, 4);
    const auto set = [&dist](Eigen::Index i, Eigen::Index j, double d) { dist(i, j) = dist(j, i) = d; };
    set(0, 1, d01); set(1, 2, d12); set(2, 3, d23);
    set(0, 2, 1.0); set(1, 3, 1.0); set(0, 3, 0.775);
    return dist;
}

/** @brief One merge by its members: the objects of the new cluster in ascending order, and its height. */
struct MemberMerge {
    std::vector<Eigen::Index> members;
    double height;
};

/** @brief Returns the merges of agglomerative_cluster() by their members. */
std::vector<MemberMerge> by_members(const std::vector<hac::MergeStep>& merges, Eigen::Index p) {
    std::vector<std::vector<Eigen::Index>> members(static_cast<std::size_t>(p));
    for (Eigen::Index i = 0; i < p; ++i) { members[static_cast<std::size_t>(i)] = {i}; }
    std::vector<MemberMerge> out;
    for (const hac::MergeStep& m : merges) {
        std::vector<Eigen::Index> joined = members[static_cast<std::size_t>(m.cluster1)];
        const auto& other = members[static_cast<std::size_t>(m.cluster2)];
        joined.insert(joined.end(), other.begin(), other.end());
        std::sort(joined.begin(), joined.end());
        members.push_back(joined);
        out.push_back({joined, m.distance});
    }
    return out;
}

/** @brief The rule of agglomerative_cluster() from its definition, with no recurrence: at each step the distance
 *  of every pair of clusters comes from their members, the pair with the smallest first and then second index
 *  within the tolerance of the smallest distance merges, and a tied level keeps the height of its first merge.
 *  @param between The distance of two clusters by their members, on the scale on which the linkage runs.
 *  @param height Maps that scale to the height of a merge. */
template <class Between, class Height>
std::vector<MemberMerge> merges_by_definition(Eigen::Index p, double tol, Between between, Height height) {
    std::vector<std::vector<Eigen::Index>> clusters;  // in the order of their smallest members
    for (Eigen::Index i = 0; i < p; ++i) { clusters.push_back({i}); }
    std::vector<MemberMerge> out;
    bool level_open = false;
    double level = 0.0;
    while (clusters.size() > 1) {
        double smallest = std::numeric_limits<double>::max();
        for (std::size_t a = 0; a < clusters.size(); ++a) {
            for (std::size_t b = a + 1; b < clusters.size(); ++b) {
                smallest = std::min(smallest, between(clusters[a], clusters[b]));
            }
        }
        std::size_t first = clusters.size(), second = clusters.size();
        for (std::size_t a = 0; a < clusters.size() && first == clusters.size(); ++a) {
            for (std::size_t b = a + 1; b < clusters.size(); ++b) {
                if (between(clusters[a], clusters[b]) <= smallest + tol) { first = a; second = b; break; }
            }
        }
        if (!level_open || smallest > level + tol) { level = smallest; level_open = true; }
        std::vector<Eigen::Index> joined = clusters[first];
        joined.insert(joined.end(), clusters[second].begin(), clusters[second].end());
        std::sort(joined.begin(), joined.end());
        clusters.erase(clusters.begin() + static_cast<std::ptrdiff_t>(second));
        clusters[first] = joined;
        out.push_back({joined, height(level)});
    }
    return out;
}

/** @brief The merges of the rule by a scan over all pairs at every step, with the updates of the library on a full
 *  matrix: what agglomerative_cluster() gives bit for bit, whatever its list of row minima holds. */
std::vector<hac::MergeStep> merges_by_scan(ct::MatrixXd D, hac::LinkageMethod method, double tol) {
    const Eigen::Index p = D.rows();
    const bool squared = method == hac::LinkageMethod::WARD;
    if (squared) { D = D.array().square().matrix(); }
    std::vector<Eigen::Index> active(static_cast<std::size_t>(p)), id(static_cast<std::size_t>(p));
    std::iota(active.begin(), active.end(), Eigen::Index{0});
    std::iota(id.begin(), id.end(), Eigen::Index{0});
    std::vector<Eigen::Index> count(static_cast<std::size_t>(p), 1);
    std::vector<hac::MergeStep> out;
    bool level_open = false;
    double level = 0.0;
    while (active.size() > 1) {
        double smallest = std::numeric_limits<double>::max();
        for (const Eigen::Index i : active) {
            for (const Eigen::Index j : active) { if (j > i) { smallest = std::min(smallest, D(j, i)); } }
        }
        Eigen::Index a = -1, b = -1;
        for (const Eigen::Index i : active) {
            for (const Eigen::Index j : active) {
                if (a < 0 && j > i && D(j, i) <= smallest + tol) { a = i; b = j; }
            }
        }
        if (!level_open || smallest > level + tol) { level = smallest; level_open = true; }
        const auto sa = static_cast<std::size_t>(a), sb = static_cast<std::size_t>(b);
        out.push_back({id[sa], id[sb], squared ? std::sqrt(level) : level, count[sa] + count[sb]});
        active.erase(std::find(active.begin(), active.end(), b));
        for (const Eigen::Index k : active) {
            if (k == a) { continue; }
            D(k, a) = D(a, k) = hac::detail::lance_williams_update(
                method, D(k, a), D(k, b), smallest, static_cast<double>(count[sa]), static_cast<double>(count[sb]),
                static_cast<double>(count[static_cast<std::size_t>(k)]));
        }
        count[sa] += count[sb];
        id[sa] = p + static_cast<Eigen::Index>(out.size()) - 1;
    }
    return out;
}

/** @brief Expects agglomerative_cluster() to give the merges of a scan over all pairs, bit for bit: ids, heights
 *  and sizes. */
void expect_the_merges_of_a_scan(const ct::MatrixXd& dist, hac::LinkageMethod method, double tol,
                                 const std::string& where) {
    const auto merges = hac::agglomerative_cluster(dist, method, tol);
    const auto expected = merges_by_scan(dist, method, tol);
    ASSERT_EQ(merges.size(), expected.size()) << where;
    for (std::size_t t = 0; t < merges.size(); ++t) {
        const bool same = merges[t].cluster1 == expected[t].cluster1 && merges[t].cluster2 == expected[t].cluster2 &&
                          merges[t].distance == expected[t].distance &&
                          merges[t].new_cluster_size == expected[t].new_cluster_size;
        ASSERT_TRUE(same) << where << ", linkage " << static_cast<int>(method) << ", tolerance " << tol
                          << ", merge " << t;
    }
}

/** @brief Expects the same members at every merge and heights that agree to 1e-9. */
void expect_same(const std::vector<MemberMerge>& merges, const std::vector<MemberMerge>& expected,
                 const std::string& where) {
    ASSERT_EQ(merges.size(), expected.size()) << where;
    for (std::size_t t = 0; t < merges.size(); ++t) {
        EXPECT_EQ(merges[t].members, expected[t].members) << where << ", merge " << t;
        EXPECT_NEAR(merges[t].height, expected[t].height, 1e-9) << where << ", merge " << t;
    }
}

}  // namespace

/** @brief Among exactly tied distances the pair with the smaller indices merges first, with every linkage and
 *  without a tolerance. Four neighbors of a uniform grid tie in their three neighbor distances. */
TEST(AgglomerativeClusterTies, TheSmallerPairMergesFirst) {
    const ct::MatrixXd dist = four_in_a_row(0.359375, 0.359375, 0.359375);
    for (const hac::LinkageMethod method : all_linkages) {
        const auto merges = hac::agglomerative_cluster(dist, method);
        EXPECT_EQ(merges[0].cluster1, 0);
        EXPECT_EQ(merges[0].cluster2, 1);
        EXPECT_EQ(merges[0].distance, 0.359375);
    }
    // Complete linkage then merges 2 and 3, and a cut at 0.5 gives two pairs
    const auto complete = hac::agglomerative_cluster(dist, hac::LinkageMethod::COMPLETE);
    EXPECT_EQ(complete[1].cluster1, 2);
    EXPECT_EQ(complete[1].cluster2, 3);
    EXPECT_EQ(hac::cut_tree_by_height(complete, 4, 0.5), (std::vector<int>{1, 1, 2, 2}));
}

/** @brief A gap of 2^-33 lies within the tolerance 2^-32 and is a tie, a gap of 2^-31 is not. Without a tolerance
 *  one last bit picks the pair, and with it the groups of the cut. */
TEST(AgglomerativeClusterTies, AGapBelowTheToleranceIsATieAndAGapAboveItIsNot) {
    const double d = 0.359375;
    const std::vector<int> pairs = {1, 1, 2, 2}, middle = {1, 2, 2, 3};
    const auto groups = [](const ct::MatrixXd& dist, double tol) {
        return hac::cut_tree_by_height(hac::agglomerative_cluster(dist, hac::LinkageMethod::COMPLETE, tol), 4, 0.5,
                                       tol);
    };
    const double one_bit_less = std::nextafter(d, 0.0);
    EXPECT_EQ(groups(four_in_a_row(d, one_bit_less, d), 0.0), middle);
    EXPECT_EQ(groups(four_in_a_row(d, one_bit_less, d), tolerance), pairs);
    EXPECT_EQ(groups(four_in_a_row(d, d - std::ldexp(1.0, -33), d), 0.0), middle);
    EXPECT_EQ(groups(four_in_a_row(d, d - std::ldexp(1.0, -33), d), tolerance), pairs);
    EXPECT_EQ(groups(four_in_a_row(d, d - std::ldexp(1.0, -31), d), tolerance), middle);
    // the tie is taken from either side of the smallest distance
    EXPECT_EQ(groups(four_in_a_row(d - std::ldexp(1.0, -33), d, d), tolerance), pairs);
    EXPECT_EQ(groups(four_in_a_row(d, d, d - std::ldexp(1.0, -33)), tolerance), pairs);
}

/** @brief All merges of a tied level have one height, the smallest distance of the level, and a cut takes the level
 *  whole or not at all. Without a tolerance the level has four heights, and a cut between them splits it. */
TEST(AgglomerativeClusterTies, ATiedLevelHasOneHeightAndACutTakesItWhole) {
    // five objects in a row, neighbors at 1 up to 3e-11, the others at the sum of the gaps between them
    const double gap[] = {1.0, 1.0 + 3e-11, 1.0 - 2e-11, 1.0 + 1e-11};
    ct::MatrixXd dist = ct::MatrixXd::Zero(5, 5);
    for (Eigen::Index i = 0; i < 5; ++i) {
        for (Eigen::Index j = i + 1; j < 5; ++j) {
            for (Eigen::Index k = i; k < j; ++k) { dist(i, j) += gap[k]; }
            dist(j, i) = dist(i, j);
        }
    }
    const std::vector<int> whole = {1, 1, 1, 1, 1}, apart = {1, 2, 3, 4, 5};
    const auto tied = hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE, tolerance);
    ASSERT_EQ(tied.size(), 4u);
    for (const hac::MergeStep& m : tied) { EXPECT_EQ(m.distance, gap[2]); }
    EXPECT_EQ(tied[0].cluster1, 0);  // the smaller pair first, not the closest one
    EXPECT_EQ(tied[0].cluster2, 1);
    EXPECT_EQ(hac::cut_tree_by_height(tied, 5, gap[2]), whole);
    EXPECT_EQ(hac::cut_tree_by_height(tied, 5, 1.0 - 1e-10), apart);
    EXPECT_EQ(hac::cut_tree_by_height(tied, 5, 1.0 - 1e-10, tolerance), whole);  // the cut reaches the level
    EXPECT_EQ(hac::cut_tree_by_height(tied, 5, 1.0 - 1e-9, tolerance), apart);

    const auto exact = hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE);
    for (std::size_t t = 1; t < exact.size(); ++t) { EXPECT_GT(exact[t].distance, exact[t - 1].distance); }
    EXPECT_EQ(hac::cut_tree_by_height(exact, 5, 1.0), (std::vector<int>{1, 1, 2, 2, 3}));
}

/** @brief A level is measured from its first merge: four pairs at 0, 0.75, 1.5 and 2.25 tolerances above 0.25 form
 *  two levels, the first two at 0.25 and the last two at 1.5 tolerances above it. Measured from the merge before,
 *  a chain of near ties would be one level over any length. */
TEST(AgglomerativeClusterTies, ALevelIsMeasuredFromItsFirstMerge) {
    ct::MatrixXd dist = ct::MatrixXd::Constant(8, 8, 0.75);
    dist.diagonal().setZero();
    for (Eigen::Index k = 0; k < 4; ++k) {
        dist(2 * k, 2 * k + 1) = dist(2 * k + 1, 2 * k) = 0.25 + 0.75 * static_cast<double>(k) * tolerance;
    }
    const auto merges = hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE, tolerance);
    ASSERT_EQ(merges.size(), 7u);
    EXPECT_EQ(merges[0].distance, 0.25);
    EXPECT_EQ(merges[1].distance, 0.25);
    EXPECT_EQ(merges[2].distance, 0.25 + 1.5 * tolerance);
    EXPECT_EQ(merges[3].distance, 0.25 + 1.5 * tolerance);
    EXPECT_EQ(hac::cut_tree_by_height(merges, 8, 0.25), (std::vector<int>{1, 1, 2, 2, 3, 4, 5, 6}));
}

/** @brief Under WARD the tolerance acts on the squared distances: at 0.9 a gap of 0.9 tolerances is no tie, because
 *  the squares differ by 1.6 tolerances, and at 0.3 a gap of 1.5 tolerances is one, because they differ by 0.9. */
TEST(AgglomerativeClusterTies, UnderWardTheToleranceActsOnTheSquares) {
    const auto first_pair = [](double low, double gap, hac::LinkageMethod method) {
        ct::MatrixXd dist(3, 3);
        dist << 0.0, low + gap, 1.0,
                low + gap, 0.0, low,
                1.0, low, 0.0;
        const hac::MergeStep first = hac::agglomerative_cluster(dist, method, tolerance)[0];
        return std::vector<Eigen::Index>{first.cluster1, first.cluster2};
    };
    const std::vector<Eigen::Index> smaller = {0, 1}, closest = {1, 2};
    EXPECT_EQ(first_pair(0.9, 0.9 * tolerance, hac::LinkageMethod::WARD), closest);
    EXPECT_EQ(first_pair(0.3, 1.5 * tolerance, hac::LinkageMethod::WARD), smaller);
    // the other linkages take the distances themselves
    EXPECT_EQ(first_pair(0.9, 0.9 * tolerance, hac::LinkageMethod::COMPLETE), smaller);
    EXPECT_EQ(first_pair(0.3, 1.5 * tolerance, hac::LinkageMethod::COMPLETE), closest);
}

/** @brief The merges are those of the definition of the rule, which takes every distance between two clusters from
 *  their members. The distances are small integers and those of points on a small grid, so many of them tie. A
 *  second matrix has one object that is the nearest of all others, where the rows wait with their scans. */
TEST(AgglomerativeClusterTies, TheMergesAreThoseOfTheDefinition) {
    constexpr Eigen::Index p = 9;
    std::mt19937 gen(20);
    for (int trial = 0; trial < 150; ++trial) {
        // any symmetric matrix for single, complete and average linkage
        ct::MatrixXd dist = ct::MatrixXd::Zero(p, p);
        for (Eigen::Index i = 0; i < p; ++i) {
            for (Eigen::Index j = i + 1; j < p; ++j) {
                dist(i, j) = dist(j, i) = 1.0 + static_cast<double>(rnd::uniform_index(gen, 3));
            }
        }
        const auto pairs = [&dist](const auto& A, const auto& B, double start, auto fold) {
            double d = start;
            for (const Eigen::Index i : A) { for (const Eigen::Index j : B) { d = fold(d, dist(i, j)); } }
            return d;
        };
        const auto smallest = [&](const auto& A, const auto& B) {
            return pairs(A, B, 4.0, [](double d, double e) { return std::min(d, e); });
        };
        const auto largest = [&](const auto& A, const auto& B) {
            return pairs(A, B, 0.0, [](double d, double e) { return std::max(d, e); });
        };
        const auto mean = [&](const auto& A, const auto& B) {
            const double sum = pairs(A, B, 0.0, [](double d, double e) { return d + e; });
            return sum / static_cast<double>(A.size() * B.size());
        };
        const auto itself = [](double d) { return d; };
        const std::string where = "trial " + std::to_string(trial);
        for (const double tol : {0.0, 1e-6}) {
            expect_same(by_members(hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE, tol), p),
                        merges_by_definition(p, tol, smallest, itself), where + ", single");
            expect_same(by_members(hac::agglomerative_cluster(dist, hac::LinkageMethod::COMPLETE, tol), p),
                        merges_by_definition(p, tol, largest, itself), where + ", complete");
        }
        // d_ij = g_i + g_j with g falling in steps: the last object is the nearest of every other one
        ct::MatrixXd hub = ct::MatrixXd::Zero(p, p);
        for (Eigen::Index i = 0; i < p; ++i) {
            for (Eigen::Index j = i + 1; j < p; ++j) {
                hub(i, j) = hub(j, i) = static_cast<double>((2 * p - i - j) / 2 + rnd::uniform_index(gen, 2));
            }
        }
        const auto hub_pairs = [&hub](const auto& A, const auto& B, bool take_max) {
            double d = take_max ? 0.0 : 1e9;
            for (const Eigen::Index i : A) {
                for (const Eigen::Index j : B) { d = take_max ? std::max(d, hub(i, j)) : std::min(d, hub(i, j)); }
            }
            return d;
        };
        const auto hub_smallest = [&](const auto& A, const auto& B) { return hub_pairs(A, B, false); };
        const auto hub_largest = [&](const auto& A, const auto& B) { return hub_pairs(A, B, true); };
        for (const double tol : {0.0, 1e-6}) {
            expect_same(by_members(hac::agglomerative_cluster(hub, hac::LinkageMethod::SINGLE, tol), p),
                        merges_by_definition(p, tol, hub_smallest, itself), where + ", hub, single");
            expect_same(by_members(hac::agglomerative_cluster(hub, hac::LinkageMethod::COMPLETE, tol), p),
                        merges_by_definition(p, tol, hub_largest, itself), where + ", hub, complete");
        }
        // a mean of integers is exact in one order of the sum and rounded in another, so it needs the tolerance
        expect_same(by_members(hac::agglomerative_cluster(dist, hac::LinkageMethod::AVERAGE, 1e-6), p),
                    merges_by_definition(p, 1e-6, mean, itself), where + ", average");

        // Ward on Euclidean distances: 2 |A| |B| / (|A| + |B|) times the squared distance of the two centers
        ct::MatrixXd points(p, 2);
        for (Eigen::Index k = 0; k < points.size(); ++k) {
            points(k) = static_cast<double>(rnd::uniform_index(gen, 4));
        }
        ct::MatrixXd euclidean(p, p);
        for (Eigen::Index i = 0; i < p; ++i) {
            for (Eigen::Index j = 0; j < p; ++j) { euclidean(i, j) = (points.row(i) - points.row(j)).norm(); }
        }
        const auto ward = [&points](const auto& A, const auto& B) {
            Eigen::RowVector2d a = Eigen::RowVector2d::Zero(), b = Eigen::RowVector2d::Zero();
            for (const Eigen::Index i : A) { a += points.row(i); }
            for (const Eigen::Index j : B) { b += points.row(j); }
            const double size_a = static_cast<double>(A.size()), size_b = static_cast<double>(B.size());
            return 2.0 * size_a * size_b / (size_a + size_b) * (a / size_a - b / size_b).squaredNorm();
        };
        expect_same(by_members(hac::agglomerative_cluster(euclidean, hac::LinkageMethod::WARD, 1e-6), p),
                    merges_by_definition(p, 1e-6, ward, [](double d) { return std::sqrt(d); }), where + ", ward");
    }
}

/** @brief The list of row minima gives the merges of a scan over all pairs, bit for bit: ids, heights and sizes. The
 *  distances are sevenths with ties, some of them moved by a part of the tolerance, and distances to one object that
 *  is the nearest of all others, where a row waits with its scan. A second family holds the rounding of an average. */
TEST(AgglomerativeClusterTies, TheRowMinimaGiveTheMergesOfAScanOverAllPairs) {
    std::mt19937 gen(21);
    for (int trial = 0; trial < 300; ++trial) {
        const Eigen::Index p = 6 + static_cast<Eigen::Index>(rnd::uniform_index(gen, 20));
        const bool hub = trial % 3 == 2;
        ct::MatrixXd dist = ct::MatrixXd::Zero(p, p);
        for (Eigen::Index i = 0; i < p; ++i) {
            for (Eigen::Index j = i + 1; j < p; ++j) {
                double d = static_cast<double>(1 + rnd::uniform_index(gen, 5)) / 7.0;
                if (hub) {
                    const auto step = static_cast<Eigen::Index>(rnd::uniform_index(gen, 2));
                    d = static_cast<double>(2 * p - i - j + step) / 7.0;
                }
                if (trial % 2 == 1) { d += (static_cast<double>(rnd::uniform_index(gen, 5)) - 2.0) * 0.6 * tolerance; }
                dist(i, j) = dist(j, i) = d;
            }
        }
        for (const hac::LinkageMethod method : all_linkages) {
            for (const double tol : {0.0, tolerance}) {
                ASSERT_NO_FATAL_FAILURE(
                    expect_the_merges_of_a_scan(dist, method, tol, "trial " + std::to_string(trial)));
            }
        }
    }

    // Twenty objects at one, two and three thirteenths under average linkage: now and then an average of equal
    // distances rounds below them, and a row before the merged cluster has to take the smaller distance
    for (unsigned seed = 0; seed < 2000; ++seed) {
        std::mt19937 engine(seed);
        ct::MatrixXd dist = ct::MatrixXd::Zero(20, 20);
        for (Eigen::Index i = 0; i < 20; ++i) {
            for (Eigen::Index j = i + 1; j < 20; ++j) {
                dist(i, j) = dist(j, i) = static_cast<double>(1 + rnd::uniform_index(engine, 3)) / 13.0;
            }
        }
        for (const double tol : {0.0, tolerance}) {
            ASSERT_NO_FATAL_FAILURE(expect_the_merges_of_a_scan(dist, hac::LinkageMethod::AVERAGE, tol,
                                                                "seed " + std::to_string(seed)));
        }
    }
}

/** @brief A tolerance that is negative or not finite is refused by the clustering and by the cut. */
TEST(AgglomerativeClusterTies, TheToleranceIsChecked) {
    namespace fpc = ctrex::utils::fp_classify;
    const ct::MatrixXd dist = four_in_a_row(0.25, 0.5, 0.75);
    const auto merges = hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE);
    for (const double bad : {-1e-12, fpc::quiet_nan(), std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE, bad), std::invalid_argument);
        EXPECT_THROW(hac::cut_tree_by_height(merges, 4, 0.5, bad), std::invalid_argument);
    }
    EXPECT_NO_THROW(hac::agglomerative_cluster(dist, hac::LinkageMethod::SINGLE, 0.0));
    EXPECT_NO_THROW(hac::cut_tree_by_height(merges, 4, 0.5, 0.0));
}

} /* End of namespace ctrex::test::ml_methods */
