// ===================================================================================
// agglomerative_cluster.hpp
// ===================================================================================
#ifndef CML_METHODS_CLUSTERING_HIERARCHICAL_AGGLOMERATIVE_AGGLOMERATIVE_CLUSTER_HPP
#define CML_METHODS_CLUSTERING_HIERARCHICAL_AGGLOMERATIVE_AGGLOMERATIVE_CLUSTER_HPP
// ===================================================================================
/** @file agglomerative_cluster.hpp
 *  @brief Agglomerative hierarchical clustering on a precomputed distance matrix of the objects, compatible with R's
 *  stats::hclust / stats::cutree. The function of the same name in the real-valued TRexSelector reference takes the
 *  raw data, computes the distances via policies and couples Ward to squared-Euclidean metrics. T-Rex+GVS and
 *  T-Rex+DA cluster on the coherence distance 1 - |rho|, for which this compact engine is made. */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/number_text.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::clustering::hierarchical::agglomerative
namespace ctrex::ml_methods::clustering::hierarchical::agglomerative {

// ===================================================================================

/** @brief Available linkage methods (R hclust method names in parentheses), each with its update of the distance
 *  between the merged cluster ij and a cluster k. All are reducible, so the merge heights do not decrease. */
enum class LinkageMethod {
    /** @brief Smallest distance between two clusters ("single"): d(ij, k) = min(d_ik, d_jk). */
    SINGLE,

    /** @brief Largest distance between two clusters ("complete"): d(ij, k) = max(d_ik, d_jk). */
    COMPLETE,

    /** @brief Mean distance between two clusters, UPGMA ("average"):
     *  d(ij, k) = (s_i d_ik + s_j d_jk) / (s_i + s_j). */
    AVERAGE,

    /** @brief Mean of the distances of the two merged clusters, which count the same, whatever their sizes
     *  ("mcquitty"): d(ij, k) = (d_ik + d_jk) / 2. */
    WPGMA,

    /** @brief Growth of the squared deviations in a cluster ("ward.D2"). No selector takes it. The input is a plain
     *  distance: the distances are squared inside, and the heights come back unsquared, as R's "ward.D2".
     *  d(ij, k)^2 = ((s_i + s_k) d_ik^2 + (s_j + s_k) d_jk^2 - s_k d_ij^2) / (s_i + s_j + s_k). */
    WARD
};


/**
 * @brief One merge step of the dendrogram (chronologically sorted output).
 *
 * @details Cluster ids follow the SciPy/fastcluster convention: original
 * observations are 0..p-1; the cluster created by the t-th sorted merge has
 * id p + t.
 */
struct MergeStep {
    /** @brief First merged cluster id: the cluster whose smallest object has the smaller index. */
    Eigen::Index cluster1;

    /** @brief Second merged cluster id. */
    Eigen::Index cluster2;

    /** @brief Linkage distance (dendrogram height) of the merge. */
    double distance;

    /** @brief Size of the newly formed cluster. */
    Eigen::Index new_cluster_size;
};


namespace detail {

/** @brief Lance-Williams update of d(new = i U j, k). Ward operates on squared distances. */
inline double lance_williams_update(
    LinkageMethod method,
    double d_ik, double d_jk, double d_ij,
    double s_i, double s_j, double s_k
) {
    switch (method) {
        case LinkageMethod::SINGLE:   return std::min(d_ik, d_jk);
        case LinkageMethod::COMPLETE: return std::max(d_ik, d_jk);
        case LinkageMethod::AVERAGE:  return (s_i * d_ik + s_j * d_jk) / (s_i + s_j);
        case LinkageMethod::WPGMA:    return 0.5 * d_ik + 0.5 * d_jk;
        case LinkageMethod::WARD:
            return ((s_i + s_k) * d_ik + (s_j + s_k) * d_jk - s_k * d_ij) /
                   (s_i + s_j + s_k);
    }
    throw std::invalid_argument("agglomerative_cluster: unknown linkage method.");
}

/** @brief Simple union-find with path compression (for canonical relabeling). */
class UnionFind {
public:
    explicit UnionFind(std::size_t n) : parent_(n) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }

    std::size_t find(std::size_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];
            x = parent_[x];
        }
        return x;
    }

    void unite(std::size_t a, std::size_t b) { parent_[find(a)] = find(b); }

private:
    std::vector<std::size_t> parent_;
};

/**
 * @brief Checks a merge list against n_objects objects before a cut indexes with it; throws
 * std::invalid_argument.
 *
 * @details Refused: n_objects < 1; a row count other than n_objects - 1; at merge t an id outside
 * [0, n_objects + t), a self-merge, an id consumed by an earlier merge, a recorded size other than the sum of
 * the two clusters (catches a wrong n_objects), a non-finite height or one below the previous merge. Ids and
 * merges count from 0.
 */
inline void validate_merges(const std::string& owner, const std::vector<MergeStep>& merges,
                            Eigen::Index n_objects) {
    namespace fpc = ctrex::utils::fp_classify;
    if (n_objects < 1) {
        throw std::invalid_argument(owner + ": n_objects must be >= 1. Got: " + std::to_string(n_objects));
    }
    if (static_cast<Eigen::Index>(merges.size()) != n_objects - 1) {
        throw std::invalid_argument(owner + ": the merge list must hold n_objects - 1 = " +
                                    std::to_string(n_objects - 1) + " merges for n_objects = " +
                                    std::to_string(n_objects) + ". Got: " + std::to_string(merges.size()));
    }
    const auto ids = static_cast<std::size_t>(2 * n_objects - 1);
    std::vector<char> consumed(ids, 0);
    std::vector<Eigen::Index> size(ids, 1);  // an object holds one, a merged cluster what its merge records
    for (std::size_t t = 0; t < merges.size(); ++t) {
        const MergeStep& m = merges[t];
        const auto step = [&owner, t] { return owner + ": merge " + std::to_string(t); };
        const Eigen::Index limit = n_objects + static_cast<Eigen::Index>(t);  // ids that exist before merge t
        for (const Eigen::Index c : {m.cluster1, m.cluster2}) {
            if (c < 0 || c >= limit) {
                throw std::invalid_argument(step() + " refers to cluster id " + std::to_string(c) +
                                            ", which does not exist at that step (valid: 0 .. " +
                                            std::to_string(limit - 1) + ").");
            }
        }
        if (m.cluster1 == m.cluster2) {
            throw std::invalid_argument(step() + " merges cluster " + std::to_string(m.cluster1) + " with itself.");
        }
        for (const Eigen::Index c : {m.cluster1, m.cluster2}) {
            if (consumed[static_cast<std::size_t>(c)] != 0) {
                throw std::invalid_argument(step() + " re-uses cluster id " + std::to_string(c) +
                                            ", which an earlier merge already consumed.");
            }
            consumed[static_cast<std::size_t>(c)] = 1;
        }
        const Eigen::Index held = size[static_cast<std::size_t>(m.cluster1)] +
                                  size[static_cast<std::size_t>(m.cluster2)];
        if (m.new_cluster_size != held) {
            throw std::invalid_argument(step() + " records " + std::to_string(m.new_cluster_size) +
                                        " objects, while its two clusters hold " + std::to_string(held) +
                                        ", so the merge list and n_objects = " + std::to_string(n_objects) +
                                        " do not fit together.");
        }
        size[static_cast<std::size_t>(limit)] = held;
        if (!fpc::isfinite(m.distance)) {
            throw std::invalid_argument(step() + " has a non-finite height.");
        }
        if (t > 0 && m.distance < merges[t - 1].distance) {
            throw std::invalid_argument(step() + " lies below merge " + std::to_string(t - 1) +
                                        "; heights must be non-decreasing.");
        }
    }
}

} // namespace detail


/**
 * @brief Hierarchical clustering of objects by the precomputed matrix of their distances, not by the data, which the
 * function of the same name in the reference takes. Each step merges the closest pair, and among tied pairs the one
 * with the smallest first index, then the smallest second index. The groups at every height are those of R's
 * stats::hclust. With single linkage the order of tied merges can differ from it.
 *
 * @param distances Symmetric (p x p) distance matrix of the objects with zero diagonal. The lower triangle is read,
 * as R's dist object holds it (copied as working memory).
 * @param method Linkage method.
 * @param tie_tolerance Two distances that differ by at most this value are tied (>= 0, default 0: exact comparison).
 * Computed distances that are equal in exact arithmetic differ in their last bits with the scaling, the order of a
 * sum and the BLAS, so without a tolerance the last bit picks the pair. All merges of a tied level get one height, the
 * smallest distance at its first merge, and a cut with the same tolerance takes them together or not at all. A level
 * ends one tolerance above that height, so a merge lies at most two tolerances above the height it gets. Under WARD
 * the tolerance acts on the squared distances, on which that linkage runs.
 *
 * @return p - 1 merges with non-decreasing heights and canonical cluster ids
 * (observations 0..p-1; merge t creates cluster p + t).
 *
 * @throws std::invalid_argument for non-square input, p < 2, a tie_tolerance
 * that is negative or not finite, non-finite distances, or (WARD) a
 * distance whose square overflows.
 * @throws std::runtime_error if no distance below DBL_MAX is left between
 * two clusters, as after an overflow of a linkage update.
 */
inline std::vector<MergeStep> agglomerative_cluster(
    const Eigen::Ref<const ctrex::utils::types::MatrixXd>& distances,
    LinkageMethod method,
    double tie_tolerance = 0.0
) {
    using ctrex::utils::types::MatrixXd;
    namespace fpc = ctrex::utils::fp_classify;

    const Eigen::Index p = distances.rows();
    if (distances.cols() != p) {
        throw std::invalid_argument("agglomerative_cluster: the distance matrix must be square. Got: " +
                                    std::to_string(distances.rows()) + " x " +
                                    std::to_string(distances.cols()) + ".");
    }
    if (p < 2) {
        throw std::invalid_argument("agglomerative_cluster: the number of objects must be >= 2. Got: " +
                                    std::to_string(p));
    }
    if (!fpc::isfinite(tie_tolerance) || tie_tolerance < 0.0) {
        throw std::invalid_argument("agglomerative_cluster: tie_tolerance must be >= 0 and finite. Got: " +
                                    ctrex::utils::text::number(tie_tolerance));
    }

    // A NaN distance compares false with everything, so no closest pair would
    // be found. Reject it at the entry. Bit-based check (fp_classify): this
    // header may be compiled by consumers under -ffast-math, where
    // std::isfinite constant-folds away.
    const bool squared = (method == LinkageMethod::WARD);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < p; ++i) {
            const double d = distances(i, j);
            if (!fpc::isfinite(d)) {
                throw std::invalid_argument(
                    "agglomerative_cluster: distance matrix contains non-finite entries "
                    "(first at row " + std::to_string(i) + ", column " +
                    std::to_string(j) + ").");
            }
            // WARD runs on squared distances: the square must be finite as well
            if (squared && !fpc::isfinite(d * d)) {
                throw std::invalid_argument(
                    "agglomerative_cluster: WARD squares the distances, and the square of the entry at row " +
                    std::to_string(i) + ", column " + std::to_string(j) +
                    " overflows; every |distance| must be <= sqrt(DBL_MAX), about 1.34e154.");
            }
        }
    }

    // A greedy merge loop with a list of row minima and Lance-Williams updates, on a stored distance matrix:
    // O(p^2) memory, about O(p^2) time and O(p^3) at worst.

    // Working distances from the lower triangle; Ward's recurrence runs on squared distances
    MatrixXd D = distances;
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = j + 1; i < p; ++i) { D(j, i) = D(i, j); }
    }
    if (method == LinkageMethod::WARD) {
        D = D.array().square().matrix();
    }

    // Row i holds its smallest distance to an active cluster j > i, and that j. A cluster keeps the index of
    // its smallest member. The sentinel is finite: under a consumer's fast-math a comparison with infinity
    // is not reliable.
    const double none = std::numeric_limits<double>::max();
    std::vector<double> sizes(static_cast<std::size_t>(p), 1.0);
    std::vector<Eigen::Index> active(static_cast<std::size_t>(p));
    std::iota(active.begin(), active.end(), Eigen::Index{0});
    std::vector<double> row_min(static_cast<std::size_t>(p), none);
    std::vector<Eigen::Index> row_nearest(static_cast<std::size_t>(p), -1);
    // A row that lost its nearest cluster keeps its old minimum as a lower bound, which a reducible linkage
    // does not fall below, and is scanned when it is asked for. Scanning at once costs cubic time when many
    // rows share their nearest cluster.
    std::vector<char> bound_only(static_cast<std::size_t>(p), 0);
    const auto scan = [&](Eigen::Index i) {
        double best = none;
        Eigen::Index nearest = -1;
        for (const Eigen::Index j : active) {
            if (j > i && D(j, i) < best) { best = D(j, i); nearest = j; }
        }
        row_min[static_cast<std::size_t>(i)] = best;
        row_nearest[static_cast<std::size_t>(i)] = nearest;
        bound_only[static_cast<std::size_t>(i)] = 0;
    };
    for (Eigen::Index i = 0; i < p; ++i) { scan(i); }

    // The members with the smallest index of both sides, and the height
    struct RawMerge { Eigen::Index rep1, rep2; double height; };
    std::vector<RawMerge> raw_merges;
    raw_merges.reserve(static_cast<std::size_t>(p - 1));

    bool level_open = false;
    double level = 0.0;
    while (active.size() > 1) {
        // The smallest distance: the row with the smallest entry is scanned while it holds a bound alone
        double smallest = none;
        while (true) {
            Eigen::Index row = -1;
            smallest = none;
            for (const Eigen::Index i : active) {
                if (row_min[static_cast<std::size_t>(i)] < smallest) {
                    smallest = row_min[static_cast<std::size_t>(i)];
                    row = i;
                }
            }
            if (row < 0 || bound_only[static_cast<std::size_t>(row)] == 0) { break; }
            scan(row);
        }

        // The first pair within the tolerance of it
        const double reach = smallest + tie_tolerance;
        Eigen::Index a = -1;
        Eigen::Index b = -1;
        for (const Eigen::Index i : active) {
            const bool asked_for = row_min[static_cast<std::size_t>(i)] <= reach;
            if (asked_for && bound_only[static_cast<std::size_t>(i)] != 0) { scan(i); }
            if (row_nearest[static_cast<std::size_t>(i)] >= 0 && row_min[static_cast<std::size_t>(i)] <= reach) {
                a = i;
                break;
            }
        }
        if (a >= 0) {
            for (const Eigen::Index j : active) {
                if (j > a && D(j, a) <= reach) { b = j; break; }
            }
        }
        // An overflowed linkage update leaves no distance below the sentinel
        if (a < 0 || b < 0 || !fpc::isfinite(smallest)) {
            throw std::runtime_error(
                "agglomerative_cluster: no distance below DBL_MAX is left between two clusters, as after an "
                "overflow of a linkage update. Scale the distances down.");
        }

        // One height per tied level: the smallest distance of its first merge
        if (!level_open || smallest > level + tie_tolerance) {
            level = smallest;
            level_open = true;
        }
        raw_merges.push_back({a, b, squared ? std::sqrt(level) : level});

        // Lance-Williams update into slot a with the smallest distance as that of the pair, which keeps
        // Ward's update non-negative. Slot b leaves.
        const double s_a = sizes[static_cast<std::size_t>(a)];
        const double s_b = sizes[static_cast<std::size_t>(b)];
        active.erase(std::lower_bound(active.begin(), active.end(), b));
        for (const Eigen::Index k : active) {
            if (k == a) { continue; }
            const double updated = detail::lance_williams_update(
                method, D(k, a), D(k, b), smallest, s_a, s_b, sizes[static_cast<std::size_t>(k)]);
            D(k, a) = updated;
            D(a, k) = updated;
        }
        sizes[static_cast<std::size_t>(a)] = s_a + s_b;

        // Row minima: row a anew. A row before a takes a smaller distance to a, which is then its minimum.
        // Another row before b that pointed at a or b keeps a bound. A row behind b holds neither of the two.
        for (const Eigen::Index k : active) {
            if (k >= b) { break; }
            const Eigen::Index nearest = row_nearest[static_cast<std::size_t>(k)];
            if (k == a) {
                scan(k);
            } else if (k < a && D(a, k) < row_min[static_cast<std::size_t>(k)]) {
                row_min[static_cast<std::size_t>(k)] = D(a, k);
                row_nearest[static_cast<std::size_t>(k)] = a;
                bound_only[static_cast<std::size_t>(k)] = 0;
            } else if (nearest == a || nearest == b) {
                bound_only[static_cast<std::size_t>(k)] = 1;
            }
        }
    }

    // Canonical ids by union-find. The heights do not decrease, so the merges are in their order.
    detail::UnionFind uf(static_cast<std::size_t>(p));
    std::vector<Eigen::Index> cluster_label(static_cast<std::size_t>(p));
    std::iota(cluster_label.begin(), cluster_label.end(), Eigen::Index{0});

    // Size per canonical id, counted from the two clusters each merge joins
    std::vector<Eigen::Index> cluster_size(static_cast<std::size_t>(2 * p - 1), 1);

    std::vector<MergeStep> merges;
    merges.reserve(raw_merges.size());
    for (std::size_t t = 0; t < raw_merges.size(); ++t) {
        const auto root1 = uf.find(static_cast<std::size_t>(raw_merges[t].rep1));
        const auto root2 = uf.find(static_cast<std::size_t>(raw_merges[t].rep2));
        const Eigen::Index id1 = cluster_label[root1];
        const Eigen::Index id2 = cluster_label[root2];
        const Eigen::Index merged_size =
            cluster_size[static_cast<std::size_t>(id1)] + cluster_size[static_cast<std::size_t>(id2)];
        merges.push_back({id1, id2, raw_merges[t].height, merged_size});
        cluster_size[static_cast<std::size_t>(p) + t] = merged_size;
        uf.unite(root1, root2);
        cluster_label[uf.find(root1)] =
            p + static_cast<Eigen::Index>(t);
    }
    return merges;
}


/**
 * @brief Cut the dendrogram at a height (R stats::cutree(h = ...) semantics).
 *
 * @details Applies all merges whose height is at most height + tie_tolerance; the
 * resulting connected groups are numbered 1, 2, ... by first appearance in
 * observation order (matching R's cutree labeling).
 *
 * @param merges Sorted merges from agglomerative_cluster().
 * @param n_objects Number of original observations.
 * @param height Cut height.
 * @param tie_tolerance The tolerance of the clustering (>= 0, default 0), so
 * that a cut at a height that a tied level meets takes the whole level.
 *
 * @return Vector of n_objects cluster labels in [1, num_clusters].
 *
 * @throws std::invalid_argument if n_objects < 1, the merges do not form a
 * sorted tree over n_objects objects (see detail::validate_merges), or
 * tie_tolerance is negative or not finite.
 */
inline std::vector<int> cut_tree_by_height(
    const std::vector<MergeStep>& merges,
    Eigen::Index n_objects,
    double height,
    double tie_tolerance = 0.0
) {
    detail::validate_merges("cut_tree_by_height", merges, n_objects);
    if (!ctrex::utils::fp_classify::isfinite(tie_tolerance) || tie_tolerance < 0.0) {
        throw std::invalid_argument("cut_tree_by_height: tie_tolerance must be >= 0 and finite. Got: " +
                                    ctrex::utils::text::number(tie_tolerance));
    }
    const double reach = height + tie_tolerance;
    detail::UnionFind uf(static_cast<std::size_t>(n_objects));

    // Track one member observation per cluster id (>= n_objects ids are merge results)
    std::vector<Eigen::Index> member(static_cast<std::size_t>(n_objects) + merges.size());
    std::iota(member.begin(), member.begin() + n_objects, Eigen::Index{0});

    for (std::size_t t = 0; t < merges.size(); ++t) {
        const auto& m = merges[t];
        const Eigen::Index obs1 = member[static_cast<std::size_t>(m.cluster1)];
        const Eigen::Index obs2 = member[static_cast<std::size_t>(m.cluster2)];
        if (m.distance <= reach) {
            uf.unite(static_cast<std::size_t>(obs1),
                     static_cast<std::size_t>(obs2));
        }
        member[static_cast<std::size_t>(n_objects) + t] = obs1;
    }

    // Number groups by first appearance in observation order (R convention)
    std::vector<int> labels(static_cast<std::size_t>(n_objects), 0);
    std::vector<int> root_label(static_cast<std::size_t>(n_objects), 0);
    int next_label = 0;
    for (Eigen::Index i = 0; i < n_objects; ++i) {
        const auto root = uf.find(static_cast<std::size_t>(i));
        if (root_label[root] == 0) {
            root_label[root] = ++next_label;
        }
        labels[static_cast<std::size_t>(i)] = root_label[root];
    }
    return labels;
}


/**
 * @brief Group observation indices by cluster label.
 *
 * @param labels Cluster labels in [1, num_clusters] (from cut_tree_by_height).
 *
 * @return Vector of clusters; cluster z holds the 0-based observation
 * indices with label z + 1.
 *
 * @throws std::invalid_argument if a label is below 1.
 */
inline std::vector<std::vector<Eigen::Index>> group_indices_by_label(
    const std::vector<int>& labels
) {
    int num_clusters = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] < 1) {
            throw std::invalid_argument("group_indices_by_label: every label must be >= 1. Got: " +
                                        std::to_string(labels[i]) + " at index " + std::to_string(i));
        }
        num_clusters = std::max(num_clusters, labels[i]);
    }

    std::vector<std::vector<Eigen::Index>> clusters(
        static_cast<std::size_t>(num_clusters));
    for (std::size_t i = 0; i < labels.size(); ++i) {
        clusters[static_cast<std::size_t>(labels[i] - 1)]
            .push_back(static_cast<Eigen::Index>(i));
    }
    return clusters;
}

// ===================================================================================

} /* End of namespace ctrex::ml_methods::clustering::hierarchical::agglomerative */

#endif /* CML_METHODS_CLUSTERING_HIERARCHICAL_AGGLOMERATIVE_AGGLOMERATIVE_CLUSTER_HPP */
