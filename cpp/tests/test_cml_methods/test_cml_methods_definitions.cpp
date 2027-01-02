// The column scaler and the hierarchical clustering against a second computation from their definitions. Every property
// is measured on more rows than columns and on more columns than rows.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/complex_draws.hpp"

namespace ctrex::test::ml_methods {

namespace {

namespace ct = ctrex::utils::types;
namespace fx = ctrex::test::support;
namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace rnd = ctrex::utils::random;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace stats = ctrex::ml_methods::stats;

/** @brief Fifteen complex Gaussian columns, each with a deviation and a mean of its own. */
ct::MatrixXcd drawn_columns(Eigen::Index rows, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    rnd::Normal normal;
    ct::MatrixXcd X(rows, 15);
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        const double deviation = 0.5 + static_cast<double>(j % 6);
        const ct::Scalar mean(1.0, -0.5 * static_cast<double>(j % 4));
        for (Eigen::Index i = 0; i < rows; ++i) { X(i, j) = mean + fx::draw_complex(normal, gen, deviation); }
    }
    return X;
}

/** @brief The errors of the scaler, summed over all columns, so that a NaN of the library stays visible. */
struct ScalerErrors {
    double entries = 0.0;     ///< the entries of the scaled matrix
    double deviations = 0.0;  ///< the scales of the fit, relative to the true deviations
};

/** @brief Measures ZScoreScaler against (x - mean) / sqrt(sum |x - mean|^2 / (n - 1)), summed by loops. */
ScalerErrors errors_of_the_scaler(const ct::MatrixXcd& X) {
    ct::MatrixXcd scaled = X;
    scaler::ZScoreScaler z_score;
    z_score.fit_transform_inplace(scaled);
    const ct::VectorXd& deviations = z_score.get_scales();
    ScalerErrors errors;
    const auto n = static_cast<double>(X.rows());
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        ct::Scalar sum = 0.0;
        for (Eigen::Index i = 0; i < X.rows(); ++i) { sum += X(i, j); }
        const ct::Scalar mean = sum / n;
        double squares = 0.0;
        for (Eigen::Index i = 0; i < X.rows(); ++i) { squares += std::norm(X(i, j) - mean); }
        const double deviation = std::sqrt(squares / (n - 1.0));
        errors.deviations += std::abs(deviations(j) - deviation) / deviation;
        for (Eigen::Index i = 0; i < X.rows(); ++i) {
            errors.entries += std::abs(scaled(i, j) - (X(i, j) - mean) / deviation);
        }
    }
    return errors;
}

using Members = std::vector<Eigen::Index>;

/** @brief The height at which two clusters merge, from the distances of their members. Ward takes the squared
 *  distance of the two centers, written with the mean squared distances between and within the clusters. */
double height_from_the_members(const ct::MatrixXd& dist, hac::LinkageMethod method, const Members& A,
                               const Members& B) {
    double smallest = std::numeric_limits<double>::max(), largest = 0.0, sum = 0.0;
    for (const Eigen::Index i : A) {
        for (const Eigen::Index j : B) {
            smallest = std::min(smallest, dist(i, j));
            largest = std::max(largest, dist(i, j));
            sum += dist(i, j);
        }
    }
    const auto size_a = static_cast<double>(A.size()), size_b = static_cast<double>(B.size());
    const auto mean_square = [&dist](const Members& P, const Members& Q) {
        double squares = 0.0;
        for (const Eigen::Index i : P) {
            for (const Eigen::Index j : Q) { squares += dist(i, j) * dist(i, j); }
        }
        return squares / static_cast<double>(P.size() * Q.size());
    };
    switch (method) {
        case hac::LinkageMethod::SINGLE:   return smallest;
        case hac::LinkageMethod::COMPLETE: return largest;
        case hac::LinkageMethod::AVERAGE:  return sum / (size_a * size_b);
        case hac::LinkageMethod::WARD: {
            const double centers = mean_square(A, B) - 0.5 * mean_square(A, A) - 0.5 * mean_square(B, B);
            return std::sqrt(2.0 * size_a * size_b / (size_a + size_b) * centers);
        }
        case hac::LinkageMethod::WPGMA:    break;  // its height follows the order of the merges, not the members alone
    }
    ADD_FAILURE() << "height_from_the_members() has no rule for this linkage";
    return 0.0;
}

/** @brief The labels of a partition, numbered 1, 2, ... by the first object of each cluster. */
std::vector<int> labels_of(std::vector<Members> clusters, Eigen::Index p) {
    std::sort(clusters.begin(), clusters.end());  // every list of members is ascending
    std::vector<int> labels(static_cast<std::size_t>(p), 0);
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        for (const Eigen::Index i : clusters[c]) { labels[static_cast<std::size_t>(i)] = static_cast<int>(c) + 1; }
    }
    return labels;
}

/** @brief The errors of a clustering, summed over all merges, so that a NaN of the library stays visible. */
struct ClusteringErrors {
    double heights = 0.0;  ///< the heights off those of the two clusters that merge
    double closest = 0.0;  ///< the heights of the merged pairs above those of the closest pairs
    int cuts = 0;          ///< cuts between two merges whose labels are not those of the clusters there
};

/** @brief Follows the merges of agglomerative_cluster() with the members of every cluster and cuts the tree after
 *  each of them. */
ClusteringErrors errors_of_the_clustering(const ct::MatrixXd& dist, hac::LinkageMethod method) {
    const Eigen::Index p = dist.rows();
    const auto merges = hac::agglomerative_cluster(dist, method);
    std::vector<Members> by_id;          // the members of every cluster id
    std::vector<std::size_t> remaining;  // the ids that no merge has consumed
    for (Eigen::Index i = 0; i < p; ++i) {
        by_id.push_back({i});
        remaining.push_back(static_cast<std::size_t>(i));
    }

    ClusteringErrors errors;
    const auto check_a_cut = [&](double height) {
        std::vector<Members> clusters;
        for (const std::size_t id : remaining) { clusters.push_back(by_id[id]); }
        errors.cuts += hac::cut_tree_by_height(merges, p, height) != labels_of(clusters, p) ? 1 : 0;
    };
    check_a_cut(0.5 * merges.front().distance);
    for (std::size_t t = 0; t < merges.size(); ++t) {
        const auto first = static_cast<std::size_t>(merges[t].cluster1);
        const auto second = static_cast<std::size_t>(merges[t].cluster2);
        double closest = std::numeric_limits<double>::max();
        for (const std::size_t a : remaining) {
            for (const std::size_t b : remaining) {
                if (a < b) { closest = std::min(closest, height_from_the_members(dist, method, by_id[a], by_id[b])); }
            }
        }
        const double height = height_from_the_members(dist, method, by_id[first], by_id[second]);
        errors.heights += std::abs(merges[t].distance - height);
        errors.closest += height - closest;

        Members joined = by_id[first];
        joined.insert(joined.end(), by_id[second].begin(), by_id[second].end());
        std::sort(joined.begin(), joined.end());
        by_id.push_back(joined);
        std::erase(remaining, first);
        std::erase(remaining, second);
        remaining.push_back(by_id.size() - 1);
        const bool last = t + 1 == merges.size();
        check_a_cut(last ? merges[t].distance : 0.5 * (merges[t].distance + merges[t + 1].distance));
    }
    return errors;
}

}  // namespace

/** @brief The scaler subtracts the complex mean of a column and divides by its deviation, which it returns. */
TEST(MlMethodsByDefinition, TheScalerCentersAndDividesByTheDeviation) {
    for (const Eigen::Index rows : {50, 12}) {
        for (std::uint64_t seed = 1; seed <= 5; ++seed) {
            const ScalerErrors errors = errors_of_the_scaler(drawn_columns(rows, seed));
            EXPECT_LT(errors.entries, 1e-10) << rows << " rows, seed " << seed;
            EXPECT_LT(errors.deviations, 1e-10) << rows << " rows, seed " << seed;
        }
    }
}

/** @brief On coherence distances every merge joins the closest pair of clusters, at the height that the linkage defines
 *  by the members, and a cut between two merges gives the clusters that are there. */
TEST(MlMethodsByDefinition, EveryMergeJoinsTheClosestPairAtTheHeightOfItsLinkage) {
    for (const Eigen::Index rows : {50, 12}) {
        for (std::uint64_t seed = 1; seed <= 5; ++seed) {
            const ct::MatrixXd dist = stats::corr_distance_matrix(drawn_columns(rows, seed));
            for (const hac::LinkageMethod method : {hac::LinkageMethod::SINGLE, hac::LinkageMethod::COMPLETE,
                                                   hac::LinkageMethod::AVERAGE, hac::LinkageMethod::WARD}) {
                SCOPED_TRACE(std::to_string(rows) + " rows, seed " + std::to_string(seed) + ", linkage " +
                             std::to_string(static_cast<int>(method)));
                const ClusteringErrors errors = errors_of_the_clustering(dist, method);
                EXPECT_LT(errors.heights, 1e-10);
                EXPECT_LT(errors.closest, 1e-10);
                EXPECT_EQ(errors.cuts, 0);
            }
        }
    }
}

}  // namespace ctrex::test::ml_methods
