// ===================================================================================
// hclust.hpp
// ===================================================================================
#ifndef CML_METHODS_CLUSTERING_HIERARCHICAL_HCLUST_HPP
#define CML_METHODS_CLUSTERING_HIERARCHICAL_HCLUST_HPP
// ===================================================================================
/**
 * @file hclust.hpp
 *
 * @brief Agglomerative hierarchical clustering on a precomputed distance
 * matrix, compatible with R's stats::hclust / stats::cutree.
 *
 * @details Implements the nearest-neighbor-chain (NN-chain) algorithm with
 * Lance-Williams updates — O(p^2) time and memory on a stored distance
 * matrix. Supported linkages (all reducible, hence NN-chain-safe):
 *
 * - SINGLE:   d(ij, k) = min(d_ik, d_jk)
 * - COMPLETE: d(ij, k) = max(d_ik, d_jk)
 * - AVERAGE:  d(ij, k) = (s_i d_ik + s_j d_jk) / (s_i + s_j)   (UPGMA)
 * - WARD_D2:   Lance-Williams on SQUARED distances,
 *             d(ij, k)^2 = ((s_i+s_k) d_ik^2 + (s_j+s_k) d_jk^2
 *                           - s_k d_ij^2) / (s_i+s_j+s_k),
 *             merge heights reported unsquared — matching R's "ward.D2".
 *
 * The produced merges are sorted by height and relabeled canonically
 * (fastcluster/SciPy convention), so the dendrogram matches R's hclust
 * output up to tie ordering.
 *
 * @note DESIGN DEVIATION from the real-valued TRexSelector reference: its
 * agglomerative subsystem computes distances from raw data via policies and
 * couples Ward to squared-Euclidean metrics (plus optional memory-mapping,
 * which this project drops). The Complex T-Rex GVS instead clusters on the
 * precomputed coherence distance 1 - |rho| exactly like the R reference
 * (stats::hclust on complex_corr_dist), which this compact engine mirrors.
 */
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
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cml_methods::clustering::hierarchical
namespace ctrex::cml_methods::clustering::hierarchical {

// ===================================================================================

/**
 * @brief Available linkage methods (R hclust method names in parentheses).
 */
enum class LinkageMethod {
    SINGLE,    // "single"
    COMPLETE,  // "complete"
    AVERAGE,   // "average"
    WARD_D2     // "ward.D2"
};


/**
 * @brief One merge step of the dendrogram (chronologically sorted output).
 *
 * @details Cluster ids follow the SciPy/fastcluster convention: original
 * observations are 0..p-1; the cluster created by the t-th sorted merge has
 * id p + t.
 */
struct MergeStep {
    /** @brief First merged cluster id. */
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
        case LinkageMethod::WARD_D2:
            return ((s_i + s_k) * d_ik + (s_j + s_k) * d_jk - s_k * d_ij) /
                   (s_i + s_j + s_k);
    }
    throw std::invalid_argument("hclust: unknown linkage method.");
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
 * @brief Checks a merge list against p objects before a cut indexes with it; throws std::invalid_argument.
 *
 * @details Refused: p < 1; a row count other than p - 1; at merge t an id outside [0, p + t), a self-merge,
 * an id consumed by an earlier merge, a recorded size other than the sum of the two clusters (catches a
 * wrong p), a non-finite height or one below the previous merge. Ids and merges count from 0.
 */
inline void validate_merges(const std::string& owner, const std::vector<MergeStep>& merges, Eigen::Index p) {
    namespace fpc = ctrex::cutils::fp_classify;
    if (p < 1) {
        throw std::invalid_argument(owner + ": p, the number of objects, must be >= 1. Got: " + std::to_string(p));
    }
    if (static_cast<Eigen::Index>(merges.size()) != p - 1) {
        throw std::invalid_argument(owner + ": the merge list must hold p - 1 = " + std::to_string(p - 1) +
                                    " merges for p = " + std::to_string(p) + " objects. Got: " +
                                    std::to_string(merges.size()));
    }
    const auto ids = static_cast<std::size_t>(2 * p - 1);
    std::vector<char> consumed(ids, 0);
    std::vector<Eigen::Index> size(ids, 1);  // an object holds one, a merged cluster what its merge records
    for (std::size_t t = 0; t < merges.size(); ++t) {
        const MergeStep& m = merges[t];
        const auto step = [&owner, t] { return owner + ": merge " + std::to_string(t); };
        const Eigen::Index limit = p + static_cast<Eigen::Index>(t);  // ids that exist before merge t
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
                                        ", so the merge list and p = " + std::to_string(p) +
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
 * @brief Hierarchical clustering via NN-chain on a precomputed distance matrix.
 *
 * @param dist Symmetric (p x p) distance matrix with zero diagonal
 * (copied internally as working memory).
 * @param method Linkage method.
 *
 * @return p - 1 merges sorted by height with canonical cluster ids
 * (observations 0..p-1; sorted merge t creates cluster p + t).
 *
 * @throws std::invalid_argument for non-square input, p < 2, non-finite
 * distances, or (WARD_D2) a distance whose square overflows.
 * @throws std::runtime_error if a linkage update overflows (no nearest
 * neighbor below DBL_MAX, or a non-finite merge height) or the
 * nearest-neighbor chain cycles (an asymmetric matrix).
 */
inline std::vector<MergeStep> hclust(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXd>& dist,
    LinkageMethod method
) {
    using ctrex::cutils::types::MatrixXd;
    namespace fpc = ctrex::cutils::fp_classify;

    const Eigen::Index p = dist.rows();
    if (dist.cols() != p) {
        throw std::invalid_argument("hclust: the distance matrix must be square. Got: " + std::to_string(dist.rows()) +
                                    " x " + std::to_string(dist.cols()) + ".");
    }
    if (p < 2) {
        throw std::invalid_argument("hclust: the number of objects must be >= 2. Got: " + std::to_string(p));
    }

    // A NaN distance silently breaks the NN-chain invariant (every comparison
    // is false, so no nearest neighbor is ever found) and the merge-sorting
    // comparator; both degenerate into out-of-range indexing. Reject loudly
    // instead. Bit-based check (fp_classify): this header may be compiled by
    // consumers under -ffast-math, where std::isfinite constant-folds away.
    const bool squared = (method == LinkageMethod::WARD_D2);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < p; ++i) {
            const double d = dist(i, j);
            if (!fpc::isfinite(d)) {
                throw std::invalid_argument(
                    "hclust: distance matrix contains non-finite entries "
                    "(first at row " + std::to_string(i) + ", column " +
                    std::to_string(j) + ").");
            }
            // WARD_D2 runs on squared distances: the square must be finite as well
            if (squared && !fpc::isfinite(d * d)) {
                throw std::invalid_argument(
                    "hclust: WARD_D2 squares the distances, and the square of the entry at row " +
                    std::to_string(i) + ", column " + std::to_string(j) +
                    " overflows; every |distance| must be <= sqrt(DBL_MAX), about 1.34e154.");
            }
        }
    }

    // Working distances; Ward's recurrence runs on squared distances
    MatrixXd D = dist;
    if (method == LinkageMethod::WARD_D2) {
        D = D.array().square().matrix();
    }

    std::vector<double> sizes(static_cast<std::size_t>(p), 1.0);
    std::vector<bool> active(static_cast<std::size_t>(p), true);

    // Representative observation of each active slot (for relabeling later)
    std::vector<Eigen::Index> representative(static_cast<std::size_t>(p));
    std::iota(representative.begin(), representative.end(), Eigen::Index{0});

    // Chain-order merges: representative observations of both sides + height
    struct RawMerge { Eigen::Index rep1, rep2; double height; };
    std::vector<RawMerge> raw_merges;
    raw_merges.reserve(static_cast<std::size_t>(p - 1));

    std::vector<Eigen::Index> chain;
    chain.reserve(static_cast<std::size_t>(p));
    Eigen::Index next_start = 0;

    while (raw_merges.size() < static_cast<std::size_t>(p - 1)) {
        // (Re)start the chain from any active slot
        if (chain.empty()) {
            while (!active[static_cast<std::size_t>(next_start)]) { ++next_start; }
            chain.push_back(next_start);
        }

        // Grow the chain until the top two elements are reciprocal NNs
        while (true) {
            const Eigen::Index a = chain.back();
            const Eigen::Index prev =
                (chain.size() >= 2) ? chain[chain.size() - 2] : Eigen::Index{-1};

            // Nearest active neighbor of a, preferring the predecessor on ties.
            // Finite sentinel (not infinity): consumers may compile this header
            // under -ffast-math, where infinity comparisons are unreliable. The
            // sentinel stays only when no distance of a lies below DBL_MAX (an
            // overflowed linkage update); it must never reach the indexing below.
            Eigen::Index nn = -1;
            double best = std::numeric_limits<double>::max();
            if (prev >= 0) {
                best = D(a, prev);
                nn = prev;
            }
            for (Eigen::Index b = 0; b < p; ++b) {
                if (b == a || !active[static_cast<std::size_t>(b)]) { continue; }
                if (D(a, b) < best) {
                    best = D(a, b);
                    nn = b;
                }
            }
            if (nn < 0) {
                throw std::runtime_error(
                    "hclust: no active nearest neighbor for slot " + std::to_string(a) +
                    " (every distance at DBL_MAX or beyond). The distances are inconsistent, "
                    "possibly through an overflow of the linkage update.");
            }

            if (nn == prev && prev >= 0) {
                // Reciprocal nearest neighbors: merge a and prev
                chain.pop_back();
                chain.pop_back();

                const double d_ab = best;
                // An overflowed linkage update must not reach the height
                // sort, whose comparator a NaN would break.
                if (!fpc::isfinite(d_ab)) {
                    throw std::runtime_error(
                        "hclust: a merge height is not finite: the linkage update overflowed. "
                        "Scale the distances down.");
                }
                const double s_a = sizes[static_cast<std::size_t>(a)];
                const double s_b = sizes[static_cast<std::size_t>(prev)];

                const double height = (method == LinkageMethod::WARD_D2)
                    ? std::sqrt(d_ab) : d_ab;
                raw_merges.push_back({representative[static_cast<std::size_t>(a)],
                                      representative[static_cast<std::size_t>(prev)],
                                      height});

                // Lance-Williams update into slot a; deactivate slot prev
                for (Eigen::Index k = 0; k < p; ++k) {
                    if (k == a || k == prev ||
                        !active[static_cast<std::size_t>(k)]) { continue; }
                    const double updated = detail::lance_williams_update(
                        method, D(a, k), D(prev, k), d_ab,
                        s_a, s_b, sizes[static_cast<std::size_t>(k)]);
                    D(a, k) = updated;
                    D(k, a) = updated;
                }
                active[static_cast<std::size_t>(prev)] = false;
                sizes[static_cast<std::size_t>(a)] = s_a + s_b;
                break;
            }
            chain.push_back(nn);
            // A symmetric matrix ends a chain within p entries; a longer
            // chain is a cycle (an asymmetric matrix), which would grow forever.
            if (chain.size() > static_cast<std::size_t>(3 * p)) {
                throw std::runtime_error(
                    "hclust: the nearest-neighbor chain exceeded 3 * p = " + std::to_string(3 * p) +
                    " entries, so it holds a cycle. The distance matrix must be symmetric.");
            }
        }
    }

    // Sort by height (stable) and relabel canonically via union-find
    std::stable_sort(raw_merges.begin(), raw_merges.end(),
                     [](const RawMerge& lhs, const RawMerge& rhs) {
                         return lhs.height < rhs.height;
                     });

    detail::UnionFind uf(static_cast<std::size_t>(p));
    std::vector<Eigen::Index> cluster_label(static_cast<std::size_t>(p));
    std::iota(cluster_label.begin(), cluster_label.end(), Eigen::Index{0});

    // Size per canonical id, counted from the two clusters each sorted merge
    // joins: it fits the emitted tree also where a rounding inversion of tied
    // heights lets the sort reorder a merge before the merge it builds on.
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
 * @details Applies all merges with height <= h; the resulting connected
 * groups are numbered 1, 2, ... by first appearance in observation order
 * (matching R's cutree labeling).
 *
 * @param merges Sorted merges from hclust().
 * @param p Number of original observations.
 * @param h Cut height.
 *
 * @return Vector of p cluster labels in [1, num_clusters].
 *
 * @throws std::invalid_argument if p < 1 or the merges do not form a sorted
 * tree over p objects (see detail::validate_merges).
 */
inline std::vector<int> cut_tree_by_height(
    const std::vector<MergeStep>& merges,
    Eigen::Index p,
    double h
) {
    detail::validate_merges("cut_tree_by_height", merges, p);
    detail::UnionFind uf(static_cast<std::size_t>(p));

    // Track one member observation per cluster id (>= p ids are merge results)
    std::vector<Eigen::Index> member(static_cast<std::size_t>(p) + merges.size());
    std::iota(member.begin(), member.begin() + p, Eigen::Index{0});

    for (std::size_t t = 0; t < merges.size(); ++t) {
        const auto& m = merges[t];
        const Eigen::Index obs1 = member[static_cast<std::size_t>(m.cluster1)];
        const Eigen::Index obs2 = member[static_cast<std::size_t>(m.cluster2)];
        if (m.distance <= h) {
            uf.unite(static_cast<std::size_t>(obs1),
                     static_cast<std::size_t>(obs2));
        }
        member[static_cast<std::size_t>(p) + t] = obs1;
    }

    // Number groups by first appearance in observation order (R convention)
    std::vector<int> labels(static_cast<std::size_t>(p), 0);
    std::vector<int> root_label(static_cast<std::size_t>(p), 0);
    int next_label = 0;
    for (Eigen::Index i = 0; i < p; ++i) {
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
inline std::vector<std::vector<Eigen::Index>> clusters_from_labels(
    const std::vector<int>& labels
) {
    int num_clusters = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] < 1) {
            throw std::invalid_argument("clusters_from_labels: every label must be >= 1. Got: " +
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

} /* End of namespace ctrex::cml_methods::clustering::hierarchical */

#endif /* CML_METHODS_CLUSTERING_HIERARCHICAL_HCLUST_HPP */
