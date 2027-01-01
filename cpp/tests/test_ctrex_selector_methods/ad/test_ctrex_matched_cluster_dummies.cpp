// The matched cluster dummies of T-Rex+GVS. For the m members c of a cluster let U = [Re X_c, Im X_c]. The dummies of
// the cluster are [Re D_c, Im D_c] = G F with a real standard normal G of min(n, 2 m) columns and
// F^T F = U^T U / (n - 1), so in law they have both moment matrices of the cluster, X_c^H X_c and X_c^T X_c. F is
// U / sqrt(n - 1) for 2 m >= n, else the symmetric root for members of norm 1, times their norms. The expected blocks
// are recomputed here: the root by Jacobi rotations, G from the seed words of the block.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <cml_methods/svd/svd.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/eigen_threads.hpp"
#include "../../support/quiet_control.hpp"

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;
namespace disp = ctrex::ctrex_selector_methods::ad::utils::solver_dispatch;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace bufreg = ctrex::utils::buffer_registry;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fpc = ctrex::utils::fp_classify;
namespace lg = ctrex::utils::logging;
namespace rnd = ctrex::utils::random;
namespace svd = ctrex::ml_methods::svd;
namespace ct = ctrex::utils::types;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_matched_cluster_dummies {

namespace {

using DummyType = dummygen::DummyDistribution::Type;
using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;
using Clusters = std::vector<std::vector<Eigen::Index>>;

// ------------------------------------------------------------------------------------------------
// The expected blocks, recomputed
// ------------------------------------------------------------------------------------------------

/** @brief Returns the real matrix [Re A, Im A]. */
ct::MatrixXd stacked(const ct::MatrixXcd& A) {
    ct::MatrixXd U(A.rows(), 2 * A.cols());
    U << A.real(), A.imag();
    return U;
}

/** @brief Returns the complex matrix whose stacked parts are U. */
ct::MatrixXcd unstacked(const ct::MatrixXd& U) {
    const Eigen::Index m = U.cols() / 2;
    ct::MatrixXcd A(U.rows(), m);
    A.real() = U.leftCols(m);
    A.imag() = U.rightCols(m);
    return A;
}

/** @brief Returns the factor R of A = Q R with a positive diagonal, by Gram-Schmidt with a second pass. A must have
 *  independent columns: another A has no unique factor and is reported. */
ct::MatrixXcd triangular_factor(const ct::MatrixXcd& A) {
    ct::MatrixXcd Q(A.rows(), A.cols()), R = ct::MatrixXcd::Zero(A.cols(), A.cols());
    for (Eigen::Index c = 0; c < A.cols(); ++c) {
        ct::VectorXcd direction = A.col(c);
        const double length = direction.norm();
        for (int pass = 0; pass < 2; ++pass) {
            for (Eigen::Index k = 0; k < c; ++k) { direction -= Q.col(k) * Q.col(k).dot(direction); }
        }
        if (!(direction.norm() >= 1e-8 * length) || length == 0.0) {
            ADD_FAILURE() << "the factor is not unique at column " << c;
        }
        Q.col(c) = direction / direction.norm();
        for (Eigen::Index j = c; j < A.cols(); ++j) { R(c, j) = Q.col(c).dot(A.col(j)); }
    }
    return R;
}

/** @brief Returns the symmetric root H of A^T A: H is symmetric without a negative eigenvalue, and H H = A^T A. By
 *  Jacobi rotations of pairs of columns: A V ends with orthogonal columns of the lengths s, and H = V diag(s) V^T.
 *  No library decomposition is used. A column of zeros gives a row and a column of zeros. The sweeps end when every
 *  cosine between two columns is below 1e-14, which lies above the rounding of a product of 100 rows. */
ct::MatrixXd symmetric_root(ct::MatrixXd A) {
    const Eigen::Index columns = A.cols();
    ct::MatrixXd V = ct::MatrixXd::Identity(columns, columns);
    double largest_cosine = 1.0;
    for (int sweep = 0; sweep < 100 && largest_cosine > 1e-14; ++sweep) {
        largest_cosine = 0.0;
        for (Eigen::Index p = 0; p + 1 < columns; ++p) {
            for (Eigen::Index q = p + 1; q < columns; ++q) {
                const double pp = A.col(p).squaredNorm(), qq = A.col(q).squaredNorm(), pq = A.col(p).dot(A.col(q));
                if (pq == 0.0) { continue; }
                largest_cosine = std::max(largest_cosine, std::abs(pq) / std::sqrt(pp * qq));
                const double zeta = (qq - pp) / (2.0 * pq);
                const double tangent = (zeta < 0.0 ? -1.0 : 1.0) / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double cosine = 1.0 / std::sqrt(1.0 + tangent * tangent), sine = cosine * tangent;
                for (ct::MatrixXd* M : {&A, &V}) {
                    const ct::VectorXd first = M->col(p);
                    M->col(p) = cosine * first - sine * M->col(q);
                    M->col(q) = sine * first + cosine * M->col(q);
                }
            }
        }
    }
    EXPECT_LE(largest_cosine, 1e-14) << "the rotations have not come to an end";
    return V * A.colwise().norm().asDiagonal() * V.transpose();
}

/** @brief Returns the factor F of the cluster with the columns X_c, with min(n, 2 m) rows: U / sqrt(n - 1) for
 *  2 m >= n, where U = [Re X_c, Im X_c]. Else the symmetric root for members of norm 1, times their norms and over
 *  sqrt(n - 1): both parts of a member are divided by the norm of its column. */
ct::MatrixXd matched_factor(const ct::MatrixXcd& X_c) {
    const Eigen::Index n = X_c.rows(), m = X_c.cols();
    const ct::MatrixXd U = stacked(X_c);
    if (2 * m >= n) { return U / std::sqrt(static_cast<double>(n - 1)); }
    Eigen::RowVectorXd norms(2 * m);
    for (Eigen::Index c = 0; c < m; ++c) { norms(c) = norms(m + c) = X_c.col(c).norm(); }
    const ct::MatrixXd H = symmetric_root(U * norms.cwiseInverse().asDiagonal());
    return H * norms.asDiagonal() / std::sqrt(static_cast<double>(n - 1));
}

/** @brief Returns a real standard normal matrix, filled column by column: pair i of a column gives its rows 2 i and
 *  2 i + 1. For an odd n the second value of the last pair of a column is not used. */
ct::MatrixXd white_draw(Eigen::Index n, Eigen::Index columns, std::mt19937& stream) {
    ct::MatrixXd G(n, columns);
    for (Eigen::Index j = 0; j < columns; ++j) {
        for (Eigen::Index pair = 0; 2 * pair < n; ++pair) {
            const std::pair<double, double> values = rnd::normal_pair(stream);
            G(2 * pair, j) = values.first;
            if (2 * pair + 1 < n) { G(2 * pair + 1, j) = values.second; }
        }
    }
    return G;
}

/** @brief Returns the matched draw G F of the cluster with the columns X_c. Every row of F has its white column, a
 *  row of zeros as well. */
ct::MatrixXcd matched_draw(const ct::MatrixXcd& X_c, std::mt19937& stream) {
    const ct::MatrixXd F = matched_factor(X_c);
    return unstacked(white_draw(X_c.rows(), F.rows(), stream) * F);
}

/** @brief Returns the proper draw W R / sqrt(n - 1) with X_c = Q R: R^H R / (n - 1) is the Hermitian moment matrix
 *  of the cluster. One pair gives the two parts of an entry of W, whose variance is 1. */
ct::MatrixXcd proper_draw(const ct::MatrixXcd& X_c, std::mt19937& stream) {
    ct::MatrixXcd W(X_c.rows(), X_c.cols());
    for (Eigen::Index j = 0; j < W.cols(); ++j) {
        for (Eigen::Index i = 0; i < W.rows(); ++i) {
            const std::pair<double, double> values = rnd::normal_pair(stream);
            W(i, j) = ct::Scalar(values.first, values.second) / std::sqrt(2.0);
        }
    }
    return W * triangular_factor(X_c) / std::sqrt(static_cast<double>(X_c.rows() - 1));
}

/** @brief Returns the draw as the solvers see it: each column keeps the share s of its mean, and the factor
 *  sqrt((n - 1) / (n - 1 + s^2)) sets the expected norm back. */
template <class Matrix>
Matrix behind_the_draw(Matrix D, double share) {
    for (Eigen::Index j = 0; j < D.cols(); ++j) { D.col(j).array() -= (1.0 - share) * D.col(j).mean(); }
    const auto rows = static_cast<double>(D.rows());
    return D * std::sqrt((rows - 1.0) / (rows - 1.0 + share * share));
}

/** @brief Returns the share of its mean that a dummy keeps: min(1, largest relative column mean), 0 under center. */
double mean_share(const ct::MatrixXcd& X, bool center) {
    double share = 0.0;
    for (Eigen::Index j = 0; j < X.cols() && !center; ++j) {
        share = std::max(share, std::abs(X.col(j).sum()) / X.col(j).norm());
    }
    return std::min(1.0, share);
}

/** @brief Returns the members of each group in ascending order, by ascending group id. */
Clusters members_of(const std::vector<Eigen::Index>& groups) {
    Clusters clusters(static_cast<std::size_t>(*std::max_element(groups.begin(), groups.end()) + 1));
    for (std::size_t j = 0; j < groups.size(); ++j) {
        clusters[static_cast<std::size_t>(groups[j])].push_back(static_cast<Eigen::Index>(j));
    }
    return clusters;
}

/** @brief Returns the columns of A that belong to the members, moved by @p offset. */
ct::MatrixXcd columns_of(const ct::MatrixXcd& A, const std::vector<Eigen::Index>& members, Eigen::Index offset = 0) {
    ct::MatrixXcd part(A.rows(), static_cast<Eigen::Index>(members.size()));
    for (Eigen::Index c = 0; c < part.cols(); ++c) {
        part.col(c) = A.col(offset + members[static_cast<std::size_t>(c)]);
    }
    return part;
}

/** @brief Returns the engine of experiment k in an L iteration. Its seed words are the two halves of the user seed,
 *  k, the iteration and a constant, as in prepare_dummies_for_L_step() of T-Rex+GVS. */
std::mt19937 stream_of(std::int64_t seed, std::size_t k, std::size_t L_iter) {
    const auto base = static_cast<std::uint64_t>(seed);
    std::seed_seq words{static_cast<std::uint32_t>(base & 0xFFFFFFFFu), static_cast<std::uint32_t>(base >> 32),
                        static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(L_iter), 0x9E3779B9u};
    return std::mt19937(words);
}

/** @brief One call of prepare_dummies_for_L_step(): the number of layers, each with p dummies, and the L iteration. */
struct Iteration {
    Eigen::Index layers;
    std::size_t number;
};

/** @brief Returns the block of experiment k behind the L iterations: cluster by cluster in each layer, column c of a
 *  draw at the c-th member. HCONCAT appends layers, and the other strategies draw all of them anew. */
template <class DrawCluster>
ct::MatrixXcd expected_block(const ct::MatrixXcd& X, const Clusters& clusters, const tc::CTRexControl& control,
                             std::size_t k, const std::vector<Iteration>& iterations, DrawCluster&& draw_cluster) {
    const Eigen::Index p = X.cols();
    ct::MatrixXcd D(X.rows(), iterations.back().layers * p);
    Eigen::Index layer = 0;
    for (const Iteration& iteration : iterations) {
        if (control.lloop_strategy != tc::LLoopStrategy::HCONCAT) { layer = 0; }
        std::mt19937 stream = stream_of(control.seed, k, iteration.number);
        for (; layer < iteration.layers; ++layer) {
            for (const auto& members : clusters) {
                const ct::MatrixXcd drawn = draw_cluster(columns_of(X, members), stream);
                for (Eigen::Index c = 0; c < drawn.cols(); ++c) {
                    D.col(layer * p + members[static_cast<std::size_t>(c)]) = drawn.col(c);
                }
            }
        }
    }
    return behind_the_draw(D, mean_share(X, control.center));
}

// ------------------------------------------------------------------------------------------------
// Properties of a block
// ------------------------------------------------------------------------------------------------

/** @brief True when two matrices or vectors hold the same bits. */
template <class Derived>
bool same_bits(const Eigen::PlainObjectBase<Derived>& A, const Eigen::PlainObjectBase<Derived>& B) {
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(typename Derived::Scalar)) == 0;
}

/** @brief True when two lists of blocks hold the same bits. */
bool same_bits(const std::vector<ct::MatrixXcd>& A, const std::vector<ct::MatrixXcd>& B) {
    return std::equal(A.begin(), A.end(), B.begin(), B.end(),
                      [](const ct::MatrixXcd& a, const ct::MatrixXcd& b) { return same_bits(a, b); });
}

/** @brief True when every entry is finite, in both parts. */
bool all_finite(const ct::MatrixXcd& A) {
    for (Eigen::Index j = 0; j < A.cols(); ++j) {
        for (Eigen::Index i = 0; i < A.rows(); ++i) {
            if (!fpc::isfinite(A(i, j))) { return false; }
        }
    }
    return true;
}

/** @brief True when every imaginary part is zero and no real part is. */
bool exactly_real(const ct::MatrixXcd& A) {
    return (A.imag().array() == 0.0).all() && (A.real().array() != 0.0).all();
}

/** @brief True when every real part is zero and no imaginary part is. */
bool exactly_imaginary(const ct::MatrixXcd& A) {
    return (A.real().array() == 0.0).all() && (A.imag().array() != 0.0).all();
}

/** @brief True when no real and no imaginary part is zero. */
bool with_both_parts(const ct::MatrixXcd& A) {
    return (A.real().array() != 0.0).all() && (A.imag().array() != 0.0).all();
}

/** @brief Returns whether there is a block and every block satisfies the property. */
bool holds_for_all(const std::vector<ct::MatrixXcd>& blocks, bool (*property)(const ct::MatrixXcd&)) {
    return !blocks.empty() && std::all_of(blocks.begin(), blocks.end(), property);
}

/** @brief Returns the largest modulus of a difference, relative to the largest modulus of @p expected. */
double relative_difference(const ct::MatrixXcd& actual, const ct::MatrixXcd& expected) {
    return (actual - expected).cwiseAbs().maxCoeff() / expected.cwiseAbs().maxCoeff();
}

// ------------------------------------------------------------------------------------------------
// Designs with clusters of known kinds
// ------------------------------------------------------------------------------------------------

/** @brief The kind of a cluster: real, imaginary, proper with a phase per column, between real and proper with a phase
 *  per column, real columns with a phase each, and real and proper columns in turn. */
enum class Kind { REAL, IMAGINARY, PROPER, BETWEEN, TURNED, MIXED };

/** @brief A design, a complex response of noise and the group id of each column. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    std::vector<Eigen::Index> groups;
};

/** @brief Returns a design whose columns j share the signal of group groups[j] and have the kind of the group. The
 *  coherence inside a group is about 0.8. */
Data grouped_data(Eigen::Index n, const std::vector<Kind>& kinds, const std::vector<Eigen::Index>& groups,
                  std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    rnd::Normal normal;
    const auto noise = [&](Eigen::Index columns) {
        ct::MatrixXcd A(n, columns);
        for (Eigen::Index j = 0; j < columns; ++j) {
            for (Eigen::Index i = 0; i < n; ++i) { A(i, j) = fx::draw_complex(normal, gen); }
        }
        return A;
    };
    const ct::MatrixXcd signals = noise(static_cast<Eigen::Index>(kinds.size()));
    Data d{noise(static_cast<Eigen::Index>(groups.size())), noise(1), groups};
    std::vector<int> members(kinds.size(), 0);
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        const auto g = static_cast<std::size_t>(groups[static_cast<std::size_t>(j)]);
        const int member = members[g]++;
        const ct::Scalar phase = std::polar(1.0, rnd::uniform_real(gen, 0.0, 6.0));
        for (Eigen::Index i = 0; i < n; ++i) {
            const ct::Scalar x = 0.9 * signals(i, static_cast<Eigen::Index>(g)) + 0.45 * d.X(i, j);
            switch (kinds[g]) {
                case Kind::REAL: d.X(i, j) = x.real(); break;
                case Kind::IMAGINARY: d.X(i, j) = ct::Scalar(0.0, x.imag()); break;
                case Kind::PROPER: d.X(i, j) = phase * x; break;
                case Kind::BETWEEN: d.X(i, j) = phase * ct::Scalar(x.real(), 0.4 * x.imag()); break;
                case Kind::TURNED: d.X(i, j) = phase * x.real(); break;
                case Kind::MIXED: d.X(i, j) = member % 2 == 0 ? ct::Scalar(x.real()) : phase * x; break;
            }
        }
    }
    return d;
}

/** @brief Six groups of one to four columns, interleaved. The ids do not follow the first appearance of a group. The
 *  first group in the order of the draws is real, so the right half of its factor is zero. The group of three real
 *  columns with a phase each is singular, and the last group is one imaginary column. */
const std::vector<Eigen::Index> interleaved_groups = {3, 1, 0, 1, 4, 2, 0, 3, 1, 2, 4, 1, 3, 5};
const std::vector<Kind> kinds_of_the_six_groups = {Kind::REAL, Kind::PROPER, Kind::BETWEEN,
                                                   Kind::TURNED, Kind::PROPER, Kind::IMAGINARY};

/** @brief Returns the data with the given share of each column mean of X. */
Data with_share_of_the_means(Data d, double share) {
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) { d.X.col(j).array() -= (1.0 - share) * d.X.col(j).mean(); }
    return d;
}

// ------------------------------------------------------------------------------------------------
// The selector
// ------------------------------------------------------------------------------------------------

/** @brief T-Rex+GVS with its setup, its dummy blocks and its Cholesky factors in reach. */
class ClusterProbe : public tg::CTRexGVSSelector {
public:
    using tg::CTRexGVSSelector::CTRexGVSSelector;
    using tg::CTRexGVSSelector::prepare_dummies_for_L_step;
    using tg::CTRexGVSSelector::matched_cluster_factors_;
    using tg::CTRexGVSSelector::cholesky_lower_list_;
    using tg::CTRexGVSSelector::on_select_begin;

    const std::vector<ct::MatrixXcd>& dummy_blocks() const { return experiment_runner_->get_dummy_blocks(); }
};

/** @brief What a selector holds after some L iterations. */
struct BuiltBlocks {
    ct::MatrixXcd X;                    // the working design, which the selector and its solvers see
    std::vector<ct::MatrixXcd> blocks;  // one block of dummies per experiment
    Clusters clusters;                  // the members of the groups that the selector uses
    std::size_t cholesky_factors;
};

/** @brief The L iterations of most tests: one layer, then three. */
const std::vector<Iteration> two_iterations = {{1, 1}, {3, 2}};

/** @brief Builds a selector on a copy of the data and returns its blocks after the L iterations. */
BuiltBlocks built_blocks(Data d, const tg::CTRexGVSControl& control,
                         const std::vector<Iteration>& iterations = two_iterations) {
    const lg::ScopedWarningsOff quiet(true);
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    ClusterProbe probe(X_map, y_map, 0.2, control);
    const ct::MatrixXcd X = d.X;
    probe.on_select_begin();
    for (const Iteration& iteration : iterations) {
        probe.prepare_dummies_for_L_step(iteration.layers * X.cols(), iteration.number);
    }
    EXPECT_TRUE(same_bits(d.X, X)) << "the setup and the draws read the working design and do not write it";
    const Eigen::VectorXi& assigned = probe.get_assigned_groups();
    return {X, probe.dummy_blocks(), members_of({assigned.begin(), assigned.end()}), probe.cholesky_lower_list_.size()};
}

/** @brief Returns a default control for two experiments with a fixed lambda2. It does not name the kind of the dummies.
 *  The seed fills both of its halves. */
tg::CTRexGVSControl small_control(bool center) {
    auto control = fx::quiet_control<tg::CTRexGVSControl>((std::int64_t{5} << 32) + 11);
    control.K = 2;
    control.lambda2 = 0.1;
    control.center = center;
    return control;
}

/** @brief Expects the default dummies to be matched, for a property that proper dummies have as well. */
void assert_matched_by_default() {
    ASSERT_EQ(small_control(false).dummy_distribution.get_type(), DummyType::MATCHED);
}

/** @brief Calls @p test with the control in the three scaling modes and the three L-loop strategies. */
template <class Test>
void for_every_setting(tg::CTRexGVSControl control, Test&& test) {
    for (const auto& [mode, mode_name] : {std::pair{dn::ScalingMode::L2, "L2"},
                                          std::pair{dn::ScalingMode::ZSCORE, "ZSCORE"},
                                          std::pair{dn::ScalingMode::NONE, "NONE"}}) {
        for (const auto& [strategy, strategy_name] : {std::pair{tc::LLoopStrategy::STANDARD, "STANDARD"},
                                                      std::pair{tc::LLoopStrategy::SKIPL, "SKIPL"},
                                                      std::pair{tc::LLoopStrategy::HCONCAT, "HCONCAT"}}) {
            SCOPED_TRACE(std::string(mode_name) + ", " + strategy_name + (control.center ? ", center" : ", no center"));
            control.scaling_mode = mode;
            control.lloop_strategy = strategy;
            test(control);
        }
    }
}

/** @brief Expects the blocks to be the draws of their streams for the clusters, to 1e-10 of the largest entry. */
template <class DrawCluster>
void expect_the_draws(const BuiltBlocks& built, const tc::CTRexControl& control, const Clusters& clusters,
                      DrawCluster&& draw_cluster, const std::vector<Iteration>& iterations = two_iterations) {
    ASSERT_EQ(built.blocks.size(), control.K);
    for (std::size_t k = 0; k < control.K; ++k) {
        const ct::MatrixXcd expected = expected_block(built.X, clusters, control, k, iterations, draw_cluster);
        ASSERT_EQ(built.blocks[k].rows(), expected.rows());
        ASSERT_EQ(built.blocks[k].cols(), expected.cols());
        EXPECT_LT(relative_difference(built.blocks[k], expected), 1e-10) << "block " << k;
    }
}

/** @brief The two tracks, and the solvers of a track. The default solver comes first. */
const std::vector<tg::GVSType> both_tracks = {tg::GVSType::EN, tg::GVSType::IEN};
std::vector<disp::CTSolverType> solvers_of(tg::GVSType track) {
    if (track == tg::GVSType::EN) { return {disp::CTSolverType::CTENET, disp::CTSolverType::CTENET_AUG}; }
    return {disp::CTSolverType::CTIENET, disp::CTSolverType::CTIENET_AUG};
}

/** @brief Returns the control with proper complex Gaussian dummies. */
tg::CTRexGVSControl with_gaussian_dummies(tg::CTRexGVSControl control) {
    control.dummy_distribution = dummygen::DummyDistribution::complex_gaussian();
    return control;
}

/** @brief What a selector returns and the dummy blocks that its run ends with. */
struct FinishedRun {
    tc::CTRexResult result;
    std::vector<ct::MatrixXcd> blocks;
};

/** @brief Runs a selector on a copy of the data. */
FinishedRun finished_run(Data d, const tg::CTRexGVSControl& control, double tFDR = 0.2) {
    const lg::ScopedWarningsOff quiet(true);
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    ClusterProbe probe(X_map, y_map, tFDR, control);
    const tc::CTRexResult result = probe.select();
    return {result, probe.dummy_blocks()};
}

/** @brief Returns the data with a response that follows the first column of X. */
Data with_an_active_variable(Data d) {
    d.y += 3.0 * d.X.col(0);
    return d;
}

/** @brief Expects two runs to hold the same bits in the matrices of the result and in the dummy blocks. */
void expect_the_same_run(const FinishedRun& a, const FinishedRun& b) {
    EXPECT_TRUE(same_bits(a.result.selected_var, b.result.selected_var)) << "selected_var";
    EXPECT_TRUE(same_bits(a.result.Phi_mat, b.result.Phi_mat)) << "Phi_mat";
    EXPECT_TRUE(same_bits(a.result.FDP_hat_mat, b.result.FDP_hat_mat)) << "FDP_hat_mat";
    EXPECT_TRUE(same_bits(a.result.Phi_prime, b.result.Phi_prime)) << "Phi_prime";
    EXPECT_EQ(a.result.T_stop, b.result.T_stop);
    EXPECT_EQ(a.result.num_dummies, b.result.num_dummies);
    EXPECT_TRUE(same_bits(a.blocks, b.blocks)) << "the dummy blocks";
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// The two types
// ------------------------------------------------------------------------------------------------

/** @brief A fresh control of T-Rex+GVS holds MATCHED, as the base control does, and still the solver CTENET. */
TEST(MatchedClusterTypes, MatchedIsTheDefaultOfTRexGVS) {
    EXPECT_EQ(tg::CTRexGVSControl{}.dummy_distribution.get_type(), DummyType::MATCHED);
    EXPECT_EQ(tc::CTRexControl{}.dummy_distribution.get_type(), DummyType::MATCHED);
    EXPECT_EQ(tg::CTRexGVSControl{}.solver_type, disp::CTSolverType::CTENET);
}

/** @brief Both types run with the four solvers, with and without center. On a real X the default run and the one that
 *  names MATCHED are the same and end with real dummies, and COMPLEX_GAUSSIAN ends with proper ones. */
TEST(MatchedClusterTypes, BothTypesRunOnBothTracks) {
    const Data d = with_an_active_variable(
        grouped_data(40, std::vector<Kind>(6, Kind::REAL), interleaved_groups, 111));
    for (const tg::GVSType track : both_tracks) {
        for (const disp::CTSolverType solver : solvers_of(track)) {
            for (const bool center : {true, false}) {
                SCOPED_TRACE(std::string(disp::solver_type_name(solver)) + (center ? ", center" : ", no center"));
                tg::CTRexGVSControl control = small_control(center);
                control.K = 10;
                control.gvs_type = track;
                control.solver_type = solver;
                control.max_dummy_multiplier = 2;
                const FinishedRun by_default = finished_run(d, control);
                control.dummy_distribution = dummygen::DummyDistribution::matched();
                const FinishedRun matched = finished_run(d, control);
                const FinishedRun gaussian = finished_run(d, with_gaussian_dummies(control));
                expect_the_same_run(by_default, matched);
                EXPECT_TRUE(holds_for_all(matched.blocks, exactly_real));
                EXPECT_TRUE(holds_for_all(gaussian.blocks, with_both_parts));
                for (const FinishedRun* run : {&matched, &gaussian}) {
                    EXPECT_EQ(run->result.selected_var.size(), d.X.cols());
                    EXPECT_GT(run->result.Phi_mat(0, 0), 0.5) << "the active variable enters before the first dummy";
                }
            }
        }
    }
}

/** @brief Neither type is refused. The refusals of the fields that T-Rex+GVS does not read are those of the solver,
 *  of lambda2 and of the tie band, in this order and with either type. */
TEST(MatchedClusterTypes, BothTypesAreAcceptedAndTheOtherRefusalsKeepTheirOrder) {
    constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
    const Data original = grouped_data(40, kinds_of_the_six_groups, interleaved_groups, 112);
    Data d = original;
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    for (const tg::GVSType track : both_tracks) {
        for (const DummyType type : {DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN}) {
            SCOPED_TRACE("track " + std::to_string(static_cast<int>(track)) + ", type " +
                         std::to_string(static_cast<int>(type)));
            tg::CTRexGVSControl control = small_control(/*center=*/true);
            control.gvs_type = track;
            control.solver_type = disp::CTSolverType::CTOMP;
            control.dummy_distribution = dummygen::DummyDistribution(type);
            control.solver_params.lambda2 = nan_value;
            control.solver_params.exch_tie_alpha = nan_value;
            const auto expect_refusal_of = [&](const std::string& field) {
                try {
                    const tg::CTRexGVSSelector selector(X_map, y_map, 0.2, control);
                    ADD_FAILURE() << "accepted, where " << field << " is wrong";
                } catch (const std::invalid_argument& e) {
                    const std::string text = e.what();
                    EXPECT_EQ(text.rfind("CTRexGVSSelector: " + field + " ", 0), 0u) << text;
                    EXPECT_EQ(text.find("dummy_distribution"), std::string::npos) << text;
                }
                EXPECT_TRUE(same_bits(d.X, original.X));
            };
            expect_refusal_of("solver_type");
            control.solver_type = solvers_of(track).back();
            expect_refusal_of("solver_params.lambda2");
            control.solver_params.lambda2 = disp::CTSolverParams{}.lambda2;
            expect_refusal_of("solver_params.exch_tie_alpha");
            control.solver_params.exch_tie_alpha = disp::CTSolverParams{}.exch_tie_alpha;
            EXPECT_NO_THROW(tg::CTRexGVSSelector(X_map, y_map, 0.2, control));
            d.X = original.X;  // the scaling of a selector and back moves last bits
        }
    }
}

/** @brief A type outside the enumeration is refused at construction, behind the solver and before lambda2. X and y
 *  keep their bits, and nobody holds X. */
TEST(MatchedClusterTypes, ATypeOutsideTheEnumerationIsRefused) {
    const Data original = grouped_data(40, kinds_of_the_six_groups, interleaved_groups, 119);
    Data d = original;
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    for (const tg::GVSType track : both_tracks) {
        for (const int type : {99, -1}) {
            SCOPED_TRACE("track " + std::to_string(static_cast<int>(track)) + ", type " + std::to_string(type));
            tg::CTRexGVSControl control = small_control(/*center=*/true);
            control.gvs_type = track;
            control.dummy_distribution = dummygen::DummyDistribution(static_cast<DummyType>(type));
            const auto text_of_the_refusal = [&] {
                std::string text = "accepted";
                try {
                    const tg::CTRexGVSSelector selector(X_map, y_map, 0.2, control);
                } catch (const std::exception& e) {
                    text = e.what();
                    EXPECT_EQ(typeid(e), typeid(std::invalid_argument)) << text;
                }
                EXPECT_TRUE(same_bits(d.X, original.X) && same_bits(d.y, original.y));
                EXPECT_FALSE(bufreg::is_claimed(d.X.data()));
                return text;
            };
            const std::string expected =
                "CTRexGVSSelector: dummy_distribution must be MATCHED (the default) or COMPLEX_GAUSSIAN.";
            EXPECT_EQ(text_of_the_refusal(), expected);
            control.solver_params.lambda2 = 50.0;
            EXPECT_EQ(text_of_the_refusal(), expected);
            control.solver_type = disp::CTSolverType::CTOMP;
            EXPECT_EQ(text_of_the_refusal().rfind("CTRexGVSSelector: solver_type ", 0), 0u);
        }
    }
}

/** @brief With one row there is no moment matrix. The constructor refuses it ahead of every field that T-Rex+GVS checks
 *  itself, with either type, on both tracks, for given and for found groups. X keeps its bits, and nobody holds it. */
TEST(MatchedClusterTypes, ASingleRowIsRefusedAtConstruction) {
    const Data d = grouped_data(1, {Kind::PROPER}, {0, 0, 0}, 120);
    for (const tg::GVSType track : both_tracks) {
        for (const DummyType type : {DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN}) {
            for (const bool given : {true, false}) {
                SCOPED_TRACE("track " + std::to_string(static_cast<int>(track)) + ", type " +
                             std::to_string(static_cast<int>(type)) + (given ? ", given groups" : ", found groups"));
                Data copy = d;
                MatMap X_map(copy.X.data(), 1, 3);
                const VecMap y_map(copy.y.data(), 1);
                tg::CTRexGVSControl control = small_control(/*center=*/false);
                control.gvs_type = track;
                control.dummy_distribution = dummygen::DummyDistribution(type);
                if (given) { control.prior_groups = d.groups; }
                for (const disp::CTSolverType solver : {solvers_of(track).front(), disp::CTSolverType::CTOMP}) {
                    control.solver_type = solver;
                    try {
                        const tg::CTRexGVSSelector selector(X_map, y_map, 0.2, control);
                        ADD_FAILURE() << "accepted";
                    } catch (const std::exception& e) {
                        EXPECT_EQ(std::string(e.what()), "CTRexGVSSelector: X must have at least 2 rows. Got: n = 1.");
                        EXPECT_EQ(typeid(e), typeid(std::invalid_argument)) << e.what();
                    }
                    EXPECT_TRUE(same_bits(copy.X, d.X));
                    EXPECT_FALSE(bufreg::is_claimed(copy.X.data()));
                }
            }
        }
    }
}

/** @brief The setup forms no Cholesky factor for matched dummies and one per cluster for Gaussian ones. A singular
 *  cluster in large units has no Cholesky factor and stops a run with Gaussian dummies, while the matched ones do
 *  not need it. */
TEST(MatchedClusterTypes, TheCholeskyFactorsAreFormedForTheGaussianDummiesAlone) {
    const Data d = grouped_data(40, kinds_of_the_six_groups, interleaved_groups, 113);
    for (const tg::GVSType track : both_tracks) {
        tg::CTRexGVSControl control = small_control(/*center=*/true);
        control.gvs_type = track;
        control.prior_groups = d.groups;
        EXPECT_EQ(built_blocks(d, control).cholesky_factors, 0u);
        EXPECT_EQ(built_blocks(d, with_gaussian_dummies(control)).cholesky_factors, 6u);
    }

    Data large = grouped_data(12, {Kind::PROPER}, std::vector<Eigen::Index>(40, 0), 114);
    large.X *= 1e8;
    tg::CTRexGVSControl control = small_control(/*center=*/false);
    control.prior_groups = large.groups;
    control.scaling_mode = dn::ScalingMode::NONE;
    EXPECT_THROW((void)built_blocks(large, with_gaussian_dummies(control)), std::runtime_error);
    expect_the_draws(built_blocks(large, control), control, members_of(large.groups), matched_draw);
}

/** @brief The setup forms one factor per cluster for the type in use and none for the other type, on both tracks. */
TEST(MatchedClusterTypes, OnlyTheFactorsOfTheTypeInUseAreFormed) {
    const Data original = grouped_data(40, kinds_of_the_six_groups, interleaved_groups, 113);
    for (const tg::GVSType track : both_tracks) {
        for (const DummyType type : {DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN}) {
            SCOPED_TRACE("track " + std::to_string(static_cast<int>(track)) + ", type " +
                         std::to_string(static_cast<int>(type)));
            Data d = original;
            MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
            const VecMap y_map(d.y.data(), d.y.size());
            tg::CTRexGVSControl control = small_control(/*center=*/true);
            control.gvs_type = track;
            control.prior_groups = d.groups;
            control.dummy_distribution = dummygen::DummyDistribution(type);
            ClusterProbe probe(X_map, y_map, 0.2, control);
            probe.on_select_begin();
            const bool matched = type == DummyType::MATCHED;
            EXPECT_EQ(probe.matched_cluster_factors_.size(), matched ? 6u : 0u);
            EXPECT_EQ(probe.cholesky_lower_list_.size(), matched ? 0u : 6u);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The blocks are the draws of their streams
// ------------------------------------------------------------------------------------------------

/** @brief Every block is the recomputed one: for groups that are given and that the selector finds, for even and odd n,
 *  over three layers in two L iterations. The columns are centered by the selector or keep all or a tenth of their
 *  means, which decides the share of the mean that a dummy keeps. */
TEST(MatchedClusterBlocks, TheyAreTheDrawsOfTheirStreamsTimesTheFactorsOfTheClusters) {
    for (const Eigen::Index n : {40, 41}) {
        const Data drawn = grouped_data(n, kinds_of_the_six_groups, interleaved_groups, 101);
        for (const auto& [center, share_of_the_means] : {std::pair{true, 1.0}, std::pair{false, 1.0},
                                                         std::pair{false, 0.1}}) {
            const Data d = with_share_of_the_means(drawn, share_of_the_means);
            if (share_of_the_means < 1.0) {
                const double kept = mean_share(d.X, center);
                ASSERT_TRUE(kept > 0.1 && kept < 0.9) << "a dummy keeps a part of its mean: " << kept;
            }
            for (const bool given : {true, false}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", " + std::to_string(share_of_the_means) +
                             " of the means, " + (given ? "given groups" : "found groups"));
                tg::CTRexGVSControl base = small_control(center);
                if (given) { base.prior_groups = d.groups; }
                for_every_setting(base, [&](const tg::CTRexGVSControl& control) {
                    const BuiltBlocks built = built_blocks(d, control);
                    Clusters clusters = members_of(d.groups);
                    if (!given) {
                        // The clustering numbers the same groups by their first column
                        std::sort(clusters.begin(), clusters.end());
                    }
                    ASSERT_EQ(built.clusters, clusters);
                    expect_the_draws(built, control, clusters, matched_draw);
                });
            }
        }
    }
}

/** @brief A whole run ends with the blocks of its L iterations: iteration l has l layers and the seeds of l, SKIPL
 *  starts at the last one, and HCONCAT draws layer l in iteration l. */
TEST(MatchedClusterBlocks, ARunEndsWithTheBlocksOfItsLIterations) {
    const Data d = with_an_active_variable(grouped_data(41, kinds_of_the_six_groups, interleaved_groups, 102));
    for (const tg::GVSType track : both_tracks) {
        for (const bool center : {true, false}) {
            for (const auto strategy : {tc::LLoopStrategy::STANDARD, tc::LLoopStrategy::SKIPL,
                                        tc::LLoopStrategy::HCONCAT}) {
                SCOPED_TRACE("track " + std::to_string(static_cast<int>(track)) + ", strategy " +
                             std::to_string(static_cast<int>(strategy)) + (center ? ", center" : ", no center"));
                tg::CTRexGVSControl control = small_control(center);
                control.gvs_type = track;
                control.prior_groups = d.groups;
                control.lloop_strategy = strategy;
                control.max_dummy_multiplier = 3;
                // No estimate is as low as the target 0, so the L-loop goes to its last iteration
                const FinishedRun run = finished_run(d, control, /*tFDR=*/0.0);
                ASSERT_EQ(run.result.dummy_multiplier_L, 3u);
                std::vector<Iteration> iterations = {{1, 1}, {2, 2}, {3, 3}};
                if (strategy == tc::LLoopStrategy::SKIPL) { iterations = {{3, 3}}; }
                BuiltBlocks built = built_blocks(d, control, {{1, 1}});  // for the working design of the run
                built.blocks = run.blocks;
                expect_the_draws(built, control, members_of(d.groups), matched_draw, iterations);
            }
        }
    }
}

/** @brief The rule by hand for one real column x: with a mean share of 1 and |x| = 1 a dummy is g / sqrt(n), where g is
 *  the first of the two white columns of a layer. The second is drawn and meets a row of zeros. Row i takes a value of
 *  pair i / 2. For n = 5 the last row is drawn, and the next column starts with a new pair. The sign of x does not
 *  count: the factor is the root of the moments of x. */
TEST(MatchedClusterBlocks, ARealColumnAloneGetsTheNormalDrawsThemselves) {
    const std::vector<std::vector<double>> columns = {
        {3.0, 1.0, 2.0, 4.0}, {-3.0, -1.0, -2.0, -4.0}, {3.0, 1.0, 2.0, 4.0, 2.0}, {-3.0, -1.0, -2.0, -4.0, -2.0}};
    for (const std::vector<double>& column : columns) {
        const auto n = static_cast<Eigen::Index>(column.size());
        const Eigen::Index pairs = n == 4 ? 2 : 3;
        SCOPED_TRACE("n = " + std::to_string(n) + ", x starts with " + std::to_string(column.front()));
        Data d{ct::MatrixXcd(n, 1), ct::VectorXcd(n), {0}};
        for (Eigen::Index i = 0; i < n; ++i) {
            d.X(i, 0) = column[static_cast<std::size_t>(i)];
            d.y(i) = ct::Scalar(static_cast<double>(i * i), 1.0 - static_cast<double>(i));
        }
        tg::CTRexGVSControl control = small_control(/*center=*/false);
        control.prior_groups = d.groups;
        const BuiltBlocks built = built_blocks(d, control, {{4, 1}});
        for (std::size_t k = 0; k < control.K; ++k) {
            std::mt19937 stream = stream_of(control.seed, k, 1);
            std::vector<std::pair<double, double>> values;
            for (Eigen::Index pair = 0; pair < 8 * pairs; ++pair) { values.push_back(rnd::normal_pair(stream)); }
            for (Eigen::Index layer = 0; layer < 4; ++layer) {
                for (Eigen::Index i = 0; i < n; ++i) {
                    const auto& [first, second] = values[static_cast<std::size_t>(2 * layer * pairs + i / 2)];
                    const double g = i % 2 == 0 ? first : second;
                    const ct::Scalar dummy = built.blocks[k](i, layer);
                    EXPECT_NEAR(dummy.real(), g / std::sqrt(static_cast<double>(n)), 1e-14)
                        << "row " << i << ", layer " << layer << ", block " << k;
                    EXPECT_EQ(dummy.imag(), 0.0);
                }
            }
        }
    }
}

/** @brief A cluster takes min(n, 2 m) white columns of the stream, whatever its columns are: the proper cluster behind
 *  it has the draws that follow them, in every layer. The columns ahead are real, imaginary, equal, or proper, and
 *  x (1 + i) with a real x, a singular cluster of one column, in 40 designs of 5 rows. */
TEST(MatchedClusterBlocks, TheDrawsBehindAClusterDoNotDependOnItsColumns) {
    struct Ahead {
        std::string name;
        ct::MatrixXcd columns;
    };
    std::vector<Ahead> designs;
    for (const Eigen::Index n : {20, 21}) {
        for (const Eigen::Index m : {1, 3, 13, 25}) {
            const std::vector<Eigen::Index> one_group(static_cast<std::size_t>(m), 0);
            for (const Kind kind : {Kind::REAL, Kind::IMAGINARY, Kind::TURNED, Kind::PROPER}) {
                designs.push_back({"kind " + std::to_string(static_cast<int>(kind)),
                                   grouped_data(n, {kind}, one_group, 153).X});
            }
            designs.push_back({"equal columns", designs.back().columns.col(0).replicate(1, m)});
        }
    }
    for (std::uint64_t seed = 200; seed < 240; ++seed) {
        const ct::MatrixXcd x = grouped_data(5, {Kind::REAL}, {0}, seed).X;
        designs.push_back({"x (1 + i), seed " + std::to_string(seed), ct::Scalar(1.0, 1.0) * x});
    }
    for (const Ahead& ahead : designs) {
        const Eigen::Index n = ahead.columns.rows(), m = ahead.columns.cols();
        const Data behind = grouped_data(n, {Kind::PROPER}, {0, 0}, 154);
        Data d{ct::MatrixXcd(n, m + 2), behind.y, std::vector<Eigen::Index>(static_cast<std::size_t>(m + 2), 0)};
        d.X << behind.X.col(0), ahead.columns, behind.X.col(1);
        d.groups.front() = d.groups.back() = 1;
        for (const bool center : {true, false}) {
            SCOPED_TRACE(ahead.name + ", n = " + std::to_string(n) + ", m = " + std::to_string(m) +
                         (center ? ", center" : ", no center"));
            tg::CTRexGVSControl control = small_control(center);
            control.prior_groups = d.groups;
            const BuiltBlocks built = built_blocks(d, control, {{3, 1}});
            const ct::MatrixXcd X_behind = columns_of(built.X, {0, m + 1});
            for (std::size_t k = 0; k < control.K; ++k) {
                std::mt19937 stream = stream_of(control.seed, k, 1);
                for (Eigen::Index layer = 0; layer < 3; ++layer) {
                    (void)white_draw(n, std::min(n, 2 * m), stream);
                    const ct::MatrixXcd expected =
                        behind_the_draw(matched_draw(X_behind, stream), mean_share(built.X, center));
                    const ct::MatrixXcd drawn = columns_of(built.blocks[k], {0, m + 1}, layer * (m + 2));
                    EXPECT_LT(relative_difference(drawn, expected), 1e-10) << "layer " << layer << ", block " << k;
                }
            }
        }
    }
}

/** @brief The factor of a cluster with 2 m < n is the root of its moments and depends on them alone, also where the
 *  cluster is singular. The rows of X in another order and X times -1 leave the moments, and so the blocks. */
TEST(MatchedClusterBlocks, RowsInAnotherOrderAndTheOppositeSignGiveTheSameBlocks) {
    ASSERT_NO_FATAL_FAILURE(assert_matched_by_default());
    const Data d = grouped_data(41, kinds_of_the_six_groups, interleaved_groups, 103);
    Data reversed = d, opposite = d, shifted = d;
    reversed.X = d.X.colwise().reverse().eval();
    opposite.X = -d.X;
    shifted.X << d.X.bottomRows(12), d.X.topRows(29);
    for (const bool center : {true, false}) {
        SCOPED_TRACE(center ? "center" : "no center");
        tg::CTRexGVSControl control = small_control(center);
        control.prior_groups = d.groups;
        const std::vector<ct::MatrixXcd> blocks = built_blocks(d, control).blocks;
        for (const Data* other : {&reversed, &opposite, &shifted}) {
            const std::vector<ct::MatrixXcd> of_the_other = built_blocks(*other, control).blocks;
            for (std::size_t k = 0; k < blocks.size(); ++k) {
                EXPECT_LT(relative_difference(of_the_other[k], blocks[k]), 1e-10) << "block " << k;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The moments of the blocks
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief The largest distances of the averages over many blocks from the moment matrices of the clusters, relative
 *  to the norm of X_c^H X_c. */
struct MomentDistances {
    double hermitian = 0.0;  // of D_c^H D_c from X_c^H X_c
    double pseudo = 0.0;     // of D_c^T D_c from X_c^T X_c
};

/** @brief Eight clusters of one to four columns with every kind. */
Data data_for_the_moments(std::uint64_t seed) {
    const std::vector<Kind> kinds = {Kind::PROPER, Kind::REAL,      Kind::BETWEEN, Kind::TURNED,
                                     Kind::MIXED,  Kind::IMAGINARY, Kind::PROPER,  Kind::PROPER};
    const std::vector<Eigen::Index> groups = {0, 1, 2, 3, 4, 5, 6, 7, 5, 4, 3, 2, 1, 0, 0, 7, 2, 3, 4, 7, 4};
    return grouped_data(30, kinds, groups, seed);
}

/** @brief Returns the distances over 4 blocks of 200 layers each. */
MomentDistances distances_from_the_moments(const Data& d, const tg::CTRexGVSControl& control) {
    const BuiltBlocks built = built_blocks(d, control, {{200, 1}});
    MomentDistances largest;
    for (const auto& members : built.clusters) {
        const ct::MatrixXcd X_c = columns_of(built.X, members);
        const ct::MatrixXcd hermitian = X_c.adjoint() * X_c, pseudo = X_c.transpose() * X_c;
        ct::MatrixXcd mean_hermitian = ct::MatrixXcd::Zero(X_c.cols(), X_c.cols()), mean_pseudo = mean_hermitian;
        double layers = 0.0;
        for (const ct::MatrixXcd& block : built.blocks) {
            for (Eigen::Index offset = 0; offset < block.cols(); offset += built.X.cols()) {
                const ct::MatrixXcd D_c = columns_of(block, members, offset);
                mean_hermitian += D_c.adjoint() * D_c;
                mean_pseudo += D_c.transpose() * D_c;
                layers += 1.0;
            }
        }
        const double size = hermitian.norm();
        largest.hermitian = std::max(largest.hermitian, (mean_hermitian / layers - hermitian).norm() / size);
        largest.pseudo = std::max(largest.pseudo, (mean_pseudo / layers - pseudo).norm() / size);
    }
    return largest;
}

/** @brief Returns the control for the moments: 4 experiments and the groups of the data. */
tg::CTRexGVSControl control_for_the_moments(const Data& d, bool center) {
    tg::CTRexGVSControl control = small_control(center);
    control.K = 4;
    control.prior_groups = d.groups;
    return control;
}

}  // namespace

/** @brief Over 800 layers the averages of D_c^H D_c and of D_c^T D_c are the two matrices of the cluster. The
 *  conjugate of the first and a second matrix of zeros are more than 0.5 away. Over 20 designs the largest distance
 *  is 0.028, and proper dummies are 1.0 away from the second matrix. */
TEST(MatchedClusterMoments, BothMomentMatricesOfAClusterAreThoseOfItsDummiesOnAverage) {
    const Data d = data_for_the_moments(104);
    for (const std::size_t turned : {0, 2, 3}) {  // the clusters whose columns have phases
        const ct::MatrixXcd X_c = columns_of(d.X, members_of(d.groups)[turned]);
        const ct::MatrixXcd hermitian = X_c.adjoint() * X_c;
        EXPECT_GT((hermitian - hermitian.conjugate()).norm(), 0.5 * hermitian.norm()) << "cluster " << turned;
    }
    for (const std::size_t not_proper : {1, 2, 3, 4, 5}) {
        const ct::MatrixXcd X_c = columns_of(d.X, members_of(d.groups)[not_proper]);
        EXPECT_GT((X_c.transpose() * X_c).norm(), 0.5 * (X_c.adjoint() * X_c).norm()) << "cluster " << not_proper;
    }
    for (const bool center : {true, false}) {
        SCOPED_TRACE(center ? "center" : "no center");
        const MomentDistances largest = distances_from_the_moments(d, control_for_the_moments(d, center));
        EXPECT_LT(largest.hermitian, 0.05);
        EXPECT_LT(largest.pseudo, 0.05);
    }
}

// ------------------------------------------------------------------------------------------------
// The ends: real and imaginary clusters
// ------------------------------------------------------------------------------------------------

/** @brief A real X gives exactly real dummies and an imaginary X exactly imaginary ones, for given and for found
 *  groups. The response is complex and decides nothing. */
TEST(MatchedClusterBlocks, ARealXGivesRealDummiesAndAnImaginaryXImaginaryOnes) {
    const Data real = grouped_data(41, std::vector<Kind>(6, Kind::REAL), interleaved_groups, 105);
    const Data imaginary = grouped_data(41, std::vector<Kind>(6, Kind::IMAGINARY), interleaved_groups, 106);
    ASSERT_TRUE(exactly_real(real.X) && exactly_imaginary(imaginary.X) && with_both_parts(real.y));
    for (const bool center : {true, false}) {
        for (const bool given : {true, false}) {
            SCOPED_TRACE(given ? "given groups" : "found groups");
            tg::CTRexGVSControl base = small_control(center);
            if (given) { base.prior_groups = real.groups; }
            for_every_setting(base, [&](const tg::CTRexGVSControl& control) {
                EXPECT_TRUE(holds_for_all(built_blocks(real, control).blocks, exactly_real));
                EXPECT_TRUE(holds_for_all(built_blocks(imaginary, control).blocks, exactly_imaginary));
            });
        }
    }
}

/** @brief Beside each other, a real column has real dummies, an imaginary one imaginary dummies and a proper one
 *  dummies with both parts, also where real and proper columns share a cluster. */
TEST(MatchedClusterBlocks, TheDummiesOfAColumnAreOfItsKind) {
    const std::vector<Kind> kinds = {Kind::REAL, Kind::PROPER, Kind::IMAGINARY, Kind::MIXED, Kind::PROPER, Kind::REAL};
    const Data d = grouped_data(40, kinds, interleaved_groups, 107);
    for (const bool center : {true, false}) {
        tg::CTRexGVSControl base = small_control(center);
        base.prior_groups = d.groups;
        for_every_setting(base, [&](const tg::CTRexGVSControl& control) {
            const BuiltBlocks built = built_blocks(d, control);
            int real = 0, imaginary = 0, proper = 0;
            for (const ct::MatrixXcd& block : built.blocks) {
                for (Eigen::Index l = 0; l < block.cols(); ++l) {
                    const ct::VectorXcd x = built.X.col(l % built.X.cols()), dummy = block.col(l);
                    real += exactly_real(x) ? 1 : 0;
                    imaginary += exactly_imaginary(x) ? 1 : 0;
                    proper += with_both_parts(x) ? 1 : 0;
                    EXPECT_EQ(exactly_real(dummy), exactly_real(x)) << "dummy " << l;
                    EXPECT_EQ(exactly_imaginary(dummy), exactly_imaginary(x)) << "dummy " << l;
                    EXPECT_EQ(with_both_parts(dummy), with_both_parts(x)) << "dummy " << l;
                }
            }
            EXPECT_TRUE(real > 0 && imaginary > 0 && proper > 0) << real << ", " << imaginary << ", " << proper;
        });
    }
}

/** @brief Imaginary parts of any size count: no tolerance sets a column of the factor to zero. Both parts of a dummy
 *  are right to the rounding of its member. Imaginary parts of 1e-3 and 1e-9 of the real ones so keep ten and four
 *  digits of their own. Parts of 1e-20 lie below that rounding, and they are not zero either. */
TEST(MatchedClusterBlocks, ANearlyRealClusterIsNotARealOne) {
    const std::vector<Eigen::Index> groups = {0, 1, 0, 1, 1, 0, 0};
    const Data real = grouped_data(40, {Kind::REAL, Kind::REAL}, groups, 108);
    const Data other = grouped_data(40, {Kind::REAL, Kind::REAL}, groups, 109);
    for (const double size : {1e-3, 1e-9, 1e-20}) {
        Data d = real;
        d.X.imag() = size * other.X.real();
        for (const bool center : {true, false}) {
            SCOPED_TRACE("imaginary parts of " + std::to_string(std::log10(size)) + " decades" +
                         (center ? ", center" : ", no center"));
            tg::CTRexGVSControl control = small_control(center);
            control.prior_groups = groups;
            const BuiltBlocks built = built_blocks(d, control);
            for (std::size_t k = 0; k < control.K; ++k) {
                const ct::MatrixXcd expected =
                    expected_block(built.X, members_of(groups), control, k, two_iterations, matched_draw);
                const ct::MatrixXcd difference = built.blocks[k] - expected;
                const double of_the_member = expected.real().cwiseAbs().maxCoeff();
                EXPECT_LT(difference.real().cwiseAbs().maxCoeff(), 1e-10 * of_the_member);
                EXPECT_LT(difference.imag().cwiseAbs().maxCoeff(), 1e-13 * of_the_member);
                EXPECT_GT(built.blocks[k].imag().cwiseAbs().maxCoeff(), 0.0);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Singular, wide and small clusters
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief Returns whether two layers of a cluster are G F behind the draw, where each layer takes the next min(n, 2 m)
 *  white columns of the stream as G and F^T F is the real moment matrix of the cluster, to 1e-9. F is solved for, so
 *  it need not be unique, but G must have full column rank: 2 m < n, or a share of the means above 0. */
bool have_a_factor_of_the_moments(const ct::MatrixXcd& X_c, const ct::MatrixXcd& two_layers, double share,
                                  std::mt19937 stream) {
    const Eigen::Index n = X_c.rows(), m = X_c.cols();
    const ct::MatrixXd U = stacked(X_c), moments = U.transpose() * U / static_cast<double>(n - 1);
    bool fits = true;
    for (Eigen::Index layer = 0; layer < 2; ++layer) {
        const ct::MatrixXd G = behind_the_draw(white_draw(n, std::min(n, 2 * m), stream), share);
        const ct::MatrixXd parts = stacked(two_layers.middleCols(layer * m, m));
        const ct::MatrixXd F = G.colPivHouseholderQr().solve(parts);
        fits = fits && (G * F - parts).norm() < 1e-9 * parts.norm() &&
               (F.transpose() * F - moments).norm() < 1e-9 * moments.norm();
    }
    return fits;
}

/** @brief Returns one cluster of m columns. */
Data one_cluster(Kind kind, Eigen::Index n, Eigen::Index m, std::uint64_t seed) {
    return grouped_data(n, {kind}, std::vector<Eigen::Index>(static_cast<std::size_t>(m), 0), seed);
}

/** @brief Returns the data with column @p to replaced by @p factor times column @p from. */
Data with_a_copy(Data d, Eigen::Index from, Eigen::Index to, const ct::Scalar& factor = 1.0) {
    d.X.col(to) = factor * d.X.col(from);
    return d;
}

/** @brief Returns one cluster of 20 neighbouring steering vectors in 41 rows, which depend on each other to
 *  rounding. */
Data steering_cluster() {
    Data d = one_cluster(Kind::PROPER, 41, 20, 162);
    for (Eigen::Index j = 0; j < 20; ++j) {
        for (Eigen::Index i = 0; i < 41; ++i) {
            d.X(i, j) = std::polar(1.0, (0.003 + 0.02 * static_cast<double>(j)) * static_cast<double>(i));
        }
    }
    return d;
}

/** @brief A cluster that is singular, wide or small, with its name. */
struct NamedCluster {
    std::string name;
    Data data;
};

/** @brief Returns the singular clusters, the wide ones and those of one column. */
std::vector<NamedCluster> singular_wide_and_small_clusters() {
    Data nearly_twice = one_cluster(Kind::PROPER, 20, 3, 121);
    nearly_twice.X.col(2) = nearly_twice.X.col(0) + 1e-9 * nearly_twice.y;
    Data one_column_only = one_cluster(Kind::PROPER, 12, 40, 122);
    for (Eigen::Index j = 1; j < 40; ++j) { one_column_only.X.col(j) = one_column_only.X.col(0); }
    return {{"a proper column twice", with_a_copy(one_cluster(Kind::PROPER, 20, 3, 123), 0, 2)},
            {"a real column twice", with_a_copy(one_cluster(Kind::REAL, 21, 3, 124), 0, 1)},
            {"a column and i times it", with_a_copy(one_cluster(Kind::PROPER, 20, 3, 125), 1, 2, {0.0, 1.0})},
            {"a column and -2 times it", with_a_copy(one_cluster(Kind::BETWEEN, 21, 2, 126), 0, 1, -2.0)},
            {"nearly a column twice", nearly_twice},
            {"real columns with a phase each", one_cluster(Kind::TURNED, 21, 4, 127)},
            {"real beside proper columns", one_cluster(Kind::MIXED, 20, 5, 128)},
            {"imaginary columns", one_cluster(Kind::IMAGINARY, 20, 3, 129)},
            {"wide, m > n / 2", one_cluster(Kind::PROPER, 20, 14, 130)},
            {"wide, m > n", one_cluster(Kind::BETWEEN, 11, 14, 131)},
            {"wide, m > n, real", one_cluster(Kind::REAL, 12, 15, 132)},
            {"wide, m > n, imaginary", one_cluster(Kind::IMAGINARY, 11, 15, 133)},
            {"wide, m > n / 2, a column twice", with_a_copy(one_cluster(Kind::PROPER, 20, 14, 134), 3, 9)},
            {"wide, m > n, a column twice", with_a_copy(one_cluster(Kind::PROPER, 11, 14, 135), 0, 1)},
            {"one column 40 times", one_column_only},
            {"one real column", one_cluster(Kind::REAL, 20, 1, 136)},
            {"one imaginary column", one_cluster(Kind::IMAGINARY, 21, 1, 137)},
            {"one real column with a phase", one_cluster(Kind::TURNED, 20, 1, 138)},
            {"one proper column", one_cluster(Kind::PROPER, 21, 1, 139)},
            {"two rows", one_cluster(Kind::PROPER, 2, 1, 144)},
            {"three rows, m > n / 2", one_cluster(Kind::PROPER, 3, 2, 144)}};
}

}  // namespace

/** @brief The dummies of a cluster are finite and are min(n, 2 m) white columns of their stream times a factor F, where
 *  F^T F is the real moment matrix of the cluster to 1e-9. This holds without a ridge and without a tolerance where
 *  the moment matrix is singular: for dependent columns, for more columns than rows and for one column. */
TEST(SingularClusters, TheirDummiesHaveAFactorOfTheirMoments) {
    for (const NamedCluster& cluster : singular_wide_and_small_clusters()) {
        const Data& d = cluster.data;
        for (const bool center : {true, false}) {
            SCOPED_TRACE(cluster.name + (center ? ", center" : ", no center"));
            tg::CTRexGVSControl control = small_control(center);
            control.prior_groups = d.groups;
            const BuiltBlocks built = built_blocks(d, control, {{2, 1}});
            const double share = mean_share(built.X, center);
            ASSERT_TRUE(center || share > 0.05) << share;
            for (std::size_t k = 0; k < control.K; ++k) {
                ASSERT_TRUE(all_finite(built.blocks[k]));
                // The centered white columns of a wide cluster are dependent: the next test takes their averages
                if (center && 2 * d.X.cols() >= d.X.rows()) { continue; }
                EXPECT_TRUE(have_a_factor_of_the_moments(built.X, built.blocks[k], share,
                                                         stream_of(control.seed, k, 1))) << "block " << k;
            }
        }
    }
}

/** @brief Under center the stacked parts of a cluster with 2 m >= n have the rank n - 1 at most. The averages over 800
 *  layers are the two moment matrices of the cluster. Over 20 designs of each kind the largest distance is 0.056. */
TEST(SingularClusters, AWideCenteredClusterHasItsMomentsOnAverage) {
    for (const Data& d : {one_cluster(Kind::PROPER, 20, 14, 148), one_cluster(Kind::BETWEEN, 11, 14, 149),
                          one_cluster(Kind::REAL, 12, 15, 150), one_cluster(Kind::IMAGINARY, 11, 15, 151),
                          with_a_copy(one_cluster(Kind::PROPER, 11, 14, 152), 0, 1)}) {
        const MomentDistances largest = distances_from_the_moments(d, control_for_the_moments(d, /*center=*/true));
        EXPECT_LT(largest.hermitian, 0.1) << d.X.rows() << " rows, " << d.X.cols() << " columns";
        EXPECT_LT(largest.pseudo, 0.1) << d.X.rows() << " rows, " << d.X.cols() << " columns";
    }
}

/** @brief Equal columns of a cluster have equal dummies, and the column -2 x has the dummy -d of x at the same norm. */
TEST(SingularClusters, DependentColumnsHaveDependentDummies) {
    const Data twice = with_a_copy(one_cluster(Kind::PROPER, 20, 4, 141), 0, 3);
    const Data opposite = with_a_copy(one_cluster(Kind::BETWEEN, 21, 4, 142), 1, 2, -2.0);
    const Data turned = with_a_copy(one_cluster(Kind::PROPER, 21, 4, 143), 2, 0, {0.0, 1.0});
    for (const bool center : {true, false}) {
        tg::CTRexGVSControl control = small_control(center);
        control.prior_groups = twice.groups;
        const ct::MatrixXcd of_twice = built_blocks(twice, control).blocks.front();
        const ct::MatrixXcd of_opposite = built_blocks(opposite, control).blocks.front();
        const ct::MatrixXcd of_turned = built_blocks(turned, control).blocks.front();
        for (Eigen::Index offset = 0; offset < of_twice.cols(); offset += 4) {
            EXPECT_LT(relative_difference(of_twice.col(offset + 3), of_twice.col(offset)), 1e-12);
            EXPECT_LT(relative_difference(of_opposite.col(offset + 2), -of_opposite.col(offset + 1)), 1e-12);
            EXPECT_LT(relative_difference(of_turned.col(offset), ct::Scalar(0.0, 1.0) * of_turned.col(offset + 2)),
                      1e-12);
        }
    }
}

/** @brief A cluster with more columns than n / 2 or than n has the recomputed blocks as well, and the cluster behind it
 *  in the stream too. Without center, where the stacked parts have full row rank. The largest cluster has 5, 6 or 12
 *  columns, so 6 columns stand at the border: in 12 rows the factor is the stacked parts, in 13 rows their root. */
TEST(SingularClusters, AWideClusterHasTheRecomputedBlocks) {
    for (const Eigen::Index n : {12, 13}) {
        for (const Eigen::Index m : {9, 10, 16}) {
            std::vector<Eigen::Index> groups(static_cast<std::size_t>(m), 0);
            for (const std::size_t j : {1, 5, 6}) { groups[j] = 1; }
            groups[3] = 2;
            for (const Kind kind : {Kind::PROPER, Kind::BETWEEN, Kind::REAL}) {
                SCOPED_TRACE("n = " + std::to_string(n) + ", " + std::to_string(m - 4) + " columns, kind " +
                             std::to_string(static_cast<int>(kind)));
                const Data d = grouped_data(n, {kind, Kind::REAL, Kind::PROPER}, groups, 145);
                tg::CTRexGVSControl base = small_control(/*center=*/false);
                base.prior_groups = groups;
                for_every_setting(base, [&](const tg::CTRexGVSControl& control) {
                    expect_the_draws(built_blocks(d, control), control, members_of(groups), matched_draw);
                });
            }
        }
    }
}

/** @brief Next to a singular cluster the factor keeps its digits. The columns x and x + 1e-8 z are close, and a root
 *  that is taken from the moment matrix in place of the columns would keep half of them. */
TEST(SingularClusters, ANearlySingularClusterKeepsItsDigits) {
    Data d = grouped_data(40, {Kind::PROPER, Kind::REAL}, {0, 0, 1, 0, 1, 1}, 146);
    d.X.col(3) = d.X.col(0) + 1e-8 * d.y;
    d.X.col(4) = d.X.col(2) + 1e-8 * d.y.real();
    for (const bool center : {true, false}) {
        SCOPED_TRACE(center ? "center" : "no center");
        tg::CTRexGVSControl control = small_control(center);
        control.prior_groups = d.groups;
        expect_the_draws(built_blocks(d, control), control, members_of(d.groups), matched_draw);
    }
}

/** @brief Returns the data with every part of X that is not zero moved to a neighbouring number, up where the row
 *  plus the column is even and down elsewhere. */
Data moved_by_one_bit(Data d) {
    const double top = std::numeric_limits<double>::max();
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
            const double to = (i + j) % 2 == 0 ? top : -top;
            const double re = d.X(i, j).real(), im = d.X(i, j).imag();
            d.X(i, j) = ct::Scalar(re == 0.0 ? re : std::nextafter(re, to), im == 0.0 ? im : std::nextafter(im, to));
        }
    }
    return d;
}

/** @brief One last bit of X moves the dummies of a singular cluster by rounding only, so a seeded run is the same on
 *  every build up to rounding. The clusters: a column twice, a real member with imaginary parts of rounding size, 20
 *  neighbouring steering vectors, and a wide cluster with a column twice. A triangular factor moves by 0.1 and more. */
TEST(SingularClusters, OneLastBitOfXMovesTheirDummiesByRoundingOnly) {
    ASSERT_NO_FATAL_FAILURE(assert_matched_by_default());
    Data nearly_real = one_cluster(Kind::REAL, 41, 5, 161);
    const ct::Scalar phase = std::polar(1.0, 0.7);
    nearly_real.X.col(1) = ((nearly_real.X.col(1) * phase).eval() * std::conj(phase)).eval();
    const double rounding = nearly_real.X.col(1).imag().cwiseAbs().maxCoeff();
    ASSERT_TRUE(rounding > 0.0 && rounding < 1e-15 * nearly_real.X.col(1).real().cwiseAbs().maxCoeff()) << rounding;
    const std::vector<NamedCluster> clusters = {
        {"a proper column twice", with_a_copy(one_cluster(Kind::PROPER, 41, 5, 163), 0, 1)},
        {"a real member with rounding in its imaginary part", nearly_real},
        {"20 neighbouring steering vectors", steering_cluster()},
        {"wide, a column twice", with_a_copy(one_cluster(Kind::PROPER, 20, 14, 164), 3, 9)}};
    for (const NamedCluster& cluster : clusters) {
        for (const bool center : {true, false}) {
            SCOPED_TRACE(cluster.name + (center ? ", center" : ", no center"));
            tg::CTRexGVSControl control = small_control(center);
            control.prior_groups = cluster.data.groups;
            const std::vector<ct::MatrixXcd> blocks = built_blocks(cluster.data, control).blocks;
            const Data moved = moved_by_one_bit(cluster.data);
            const std::vector<ct::MatrixXcd> of_the_moved = built_blocks(moved, control).blocks;
            ASSERT_EQ(blocks.size(), of_the_moved.size());
            for (std::size_t k = 0; k < blocks.size(); ++k) {
                EXPECT_LT(relative_difference(of_the_moved[k], blocks[k]), 1e-10) << "block " << k;
            }
        }
    }
}

/** @brief The dummies have the units of X, however large or small they are: X times 2^100 and 2^-100 gives the blocks
 *  times this factor, and so do 2^500 and 2^-530 at the two ends of what the constructor takes, where the squares of
 *  the entries lose their digits. A ridge, a floor, an absolute bound or a norm from the squares in the factor would
 *  show. The relative column means of X take their norm from the squares, so this X has a largest one above 1, which
 *  gives a dummy the whole of its mean at every unit. */
TEST(SingularClusters, TheDummiesHaveTheUnitsOfX) {
    ASSERT_NO_FATAL_FAILURE(assert_matched_by_default());
    const Data d = grouped_data(30, {Kind::PROPER, Kind::REAL, Kind::TURNED}, {0, 1, 2, 0, 1, 2, 0, 1, 2, 2}, 147);
    ASSERT_GT(dn::relative_column_means(d.X, 1).cwiseAbs().maxCoeff(), 1.1);
    for (const bool center : {true, false}) {
        tg::CTRexGVSControl control = small_control(center);
        control.prior_groups = d.groups;
        control.scaling_mode = dn::ScalingMode::NONE;
        const std::vector<ct::MatrixXcd> blocks = built_blocks(d, control).blocks;
        for (const int exponent : {100, -100, 500, -530}) {
            Data scaled = d;
            scaled.X *= std::ldexp(1.0, exponent);
            const std::vector<ct::MatrixXcd> of_the_scaled = built_blocks(scaled, control).blocks;
            for (std::size_t k = 0; k < blocks.size(); ++k) {
                EXPECT_LT(relative_difference(of_the_scaled[k] * std::ldexp(1.0, -exponent), blocks[k]), 1e-12)
                    << "2^" << exponent << ", block " << k;
            }
        }
    }
}

/** @brief Under COMPLEX_GAUSSIAN a cluster of 40 columns in 12 rows has no Cholesky factor of its own. A small ridge
 *  gives it one, whose L L^H is the Hermitian moment matrix to 1e-9, and the dummies are finite. */
TEST(SingularClusters, ASingularClusterTakesASmallRidgeUnderTheGaussianDummies) {
    for (const bool center : {true, false}) {
        SCOPED_TRACE(center ? "center" : "no center");
        Data d = one_cluster(Kind::PROPER, 12, 40, 114);
        MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
        const VecMap y_map(d.y.data(), d.y.size());
        tg::CTRexGVSControl control = with_gaussian_dummies(small_control(center));
        control.prior_groups = d.groups;
        ClusterProbe probe(X_map, y_map, 0.2, control);
        ASSERT_NO_THROW(probe.on_select_begin());
        ASSERT_EQ(probe.cholesky_lower_list_.size(), 1u);
        const ct::MatrixXcd sigma = d.X.adjoint() * d.X / 11.0;  // of the working design
        const ct::MatrixXcd& L = probe.cholesky_lower_list_.front();
        EXPECT_LT((L * L.adjoint() - sigma).norm(), 1e-9 * sigma.norm());
        probe.prepare_dummies_for_L_step(d.X.cols(), /*L_iter=*/1);
        EXPECT_TRUE(holds_for_all(probe.dummy_blocks(), all_finite));
    }
}

// ------------------------------------------------------------------------------------------------
// The SVD behind the symmetric root
// ------------------------------------------------------------------------------------------------

namespace {

const std::vector<svd::SVDMethod> both_svd_methods = {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER};

}  // namespace

/** @brief A fresh control names the Jacobi SVD, the default of the SVD class. */
TEST(MatchedClusterSVD, JacobiIsTheDefault) {
    EXPECT_EQ(tg::CTRexGVSControl{}.svd_method, svd::SVDMethod::JACOBI);
    EXPECT_EQ(small_control(false).svd_method, svd::SVDMethod::JACOBI);
}

/** @brief With either algorithm the blocks are the recomputed ones, whose root comes from neither. The clusters have 12
 *  and 20 members, more than the size below which a divide-and-conquer SVD takes the Jacobi SVD itself, and three of
 *  the four are singular. */
TEST(MatchedClusterSVD, BothAlgorithmsGiveTheRecomputedBlocks) {
    const std::vector<NamedCluster> clusters = {
        {"12 proper columns", one_cluster(Kind::PROPER, 61, 12, 165)},
        {"12 proper columns, one twice", with_a_copy(one_cluster(Kind::PROPER, 61, 12, 166), 2, 7)},
        {"12 real columns with a phase each", one_cluster(Kind::TURNED, 61, 12, 167)},
        {"20 neighbouring steering vectors", steering_cluster()}};
    for (const NamedCluster& cluster : clusters) {
        for (const svd::SVDMethod method : both_svd_methods) {
            for (const bool center : {true, false}) {
                SCOPED_TRACE(cluster.name + ", method " + std::to_string(static_cast<int>(method)) +
                             (center ? ", center" : ", no center"));
                tg::CTRexGVSControl control = small_control(center);
                control.prior_groups = cluster.data.groups;
                control.svd_method = method;
                expect_the_draws(built_blocks(cluster.data, control), control, members_of(cluster.data.groups),
                                 matched_draw);
            }
        }
    }
}

/** @brief With either algorithm a real cluster of 12 columns has exactly real dummies and an imaginary one exactly
 *  imaginary ones. A divide-and-conquer SVD of such a cluster leaves rounding where the other part is zero. */
TEST(MatchedClusterSVD, BothAlgorithmsKeepTheZerosOfRealAndImaginaryClusters) {
    const Data real = one_cluster(Kind::REAL, 61, 12, 173);
    const Data imaginary = one_cluster(Kind::IMAGINARY, 61, 12, 174);
    ASSERT_TRUE(exactly_real(real.X) && exactly_imaginary(imaginary.X));
    for (const svd::SVDMethod method : both_svd_methods) {
        for (const bool center : {true, false}) {
            SCOPED_TRACE("method " + std::to_string(static_cast<int>(method)) + (center ? ", center" : ", no center"));
            tg::CTRexGVSControl control = small_control(center);
            control.prior_groups = real.groups;
            control.svd_method = method;
            EXPECT_TRUE(holds_for_all(built_blocks(real, control).blocks, exactly_real));
            EXPECT_TRUE(holds_for_all(built_blocks(imaginary, control).blocks, exactly_imaginary));
        }
    }
}

/** @brief The field chooses the algorithm. The two are different computations, so the blocks of a cluster of 60 members
 *  in 150 rows agree to rounding and not in every bit. */
TEST(MatchedClusterSVD, TheFieldChoosesTheAlgorithm) {
    const Data d = one_cluster(Kind::PROPER, 150, 60, 168);
    tg::CTRexGVSControl control = small_control(/*center=*/true);
    control.prior_groups = d.groups;
    const std::vector<ct::MatrixXcd> of_jacobi = built_blocks(d, control, {{1, 1}}).blocks;
    control.svd_method = svd::SVDMethod::DIVIDE_AND_CONQUER;
    const std::vector<ct::MatrixXcd> of_the_other = built_blocks(d, control, {{1, 1}}).blocks;
    ASSERT_EQ(of_jacobi.size(), of_the_other.size());
    EXPECT_FALSE(same_bits(of_jacobi, of_the_other));
    for (std::size_t k = 0; k < of_jacobi.size(); ++k) {
        EXPECT_LT(relative_difference(of_the_other[k], of_jacobi[k]), 1e-10) << "block " << k;
    }
}

/** @brief Where no SVD is taken the field changes no bit: under COMPLEX_GAUSSIAN, and for a matched cluster with n / 2
 *  members and more. */
TEST(MatchedClusterSVD, WithoutAnSVDTheFieldChangesNoBit) {
    const Data narrow = one_cluster(Kind::PROPER, 61, 12, 169), wide = one_cluster(Kind::PROPER, 20, 14, 170);
    for (const auto& [d, gaussian] : {std::pair{&narrow, true}, std::pair{&wide, false}}) {
        SCOPED_TRACE(gaussian ? "COMPLEX_GAUSSIAN" : "a wide matched cluster");
        tg::CTRexGVSControl control = small_control(/*center=*/true);
        if (gaussian) { control = with_gaussian_dummies(control); }
        control.prior_groups = d->groups;
        const std::vector<ct::MatrixXcd> of_jacobi = built_blocks(*d, control).blocks;
        control.svd_method = svd::SVDMethod::DIVIDE_AND_CONQUER;
        EXPECT_TRUE(same_bits(built_blocks(*d, control).blocks, of_jacobi));
    }
}

/** @brief A value outside the enumeration is refused at construction with either type of the dummies, behind the fields
 *  of the base control and before those of the grouping. X and y keep their bits, and nobody holds X. */
TEST(MatchedClusterSVD, AMethodOutsideTheEnumerationIsRefused) {
    const Data original = grouped_data(40, kinds_of_the_six_groups, interleaved_groups, 171);
    Data d = original;
    MatMap X_map(d.X.data(), d.X.rows(), d.X.cols());
    const VecMap y_map(d.y.data(), d.y.size());
    for (const DummyType type : {DummyType::MATCHED, DummyType::COMPLEX_GAUSSIAN}) {
        for (const int method : {2, -1}) {
            SCOPED_TRACE("type " + std::to_string(static_cast<int>(type)) + ", method " + std::to_string(method));
            tg::CTRexGVSControl control = small_control(/*center=*/true);
            control.dummy_distribution = dummygen::DummyDistribution(type);
            control.svd_method = static_cast<svd::SVDMethod>(method);
            const auto text_of_the_refusal = [&] {
                std::string text = "accepted";
                try {
                    const tg::CTRexGVSSelector selector(X_map, y_map, 0.2, control);
                } catch (const std::exception& e) {
                    text = e.what();
                    EXPECT_EQ(typeid(e), typeid(std::invalid_argument)) << text;
                }
                EXPECT_TRUE(same_bits(d.X, original.X) && same_bits(d.y, original.y));
                EXPECT_FALSE(bufreg::is_claimed(d.X.data()));
                return text;
            };
            const std::string expected =
                "CTRexGVSSelector: svd_method must be JACOBI (the default) or DIVIDE_AND_CONQUER.";
            EXPECT_EQ(text_of_the_refusal(), expected);
            control.corr_max = 2.0;
            EXPECT_EQ(text_of_the_refusal(), expected);
            control.solver_params.lambda2 = 50.0;
            EXPECT_EQ(text_of_the_refusal().rfind("CTRexGVSSelector: solver_params.lambda2 ", 0), 0u);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Equal terms
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief Mean numbers of null columns, and of groups with such a column, that enter before the first dummy. */
struct NullsBeforeTheFirstDummy {
    double columns = 0.0;
    double groups = 0.0;
};

/** @brief Returns the data set of a number: 20 real groups of 2 columns, 80 rows, and a response of real noise. */
Data null_data(std::uint64_t number) {
    std::vector<Eigen::Index> groups;
    for (Eigen::Index j = 0; j < 40; ++j) { groups.push_back(j % 20); }
    Data d = grouped_data(80, std::vector<Kind>(20, Kind::REAL), groups, number);
    d.y.imag().setZero();
    return d;
}

/** @brief Counts the null columns that enter CT-ENET with lambda2 = 0.1 before the first dummy of D. */
NullsBeforeTheFirstDummy nulls_before_the_first_dummy(const Data& d, ct::MatrixXcd X, ct::MatrixXcd D) {
    ct::VectorXcd y = d.y.array() - d.y.mean();
    MatMap X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols());
    VecMap y_map(y.data(), y.size());
    lars::CTSolverENET solver(X_map, D_map, y_map,
                              {.normalize = false, .intercept = false, .precentered = true, .lambda2 = 0.1});
    solver.execute_step(/*T_stop=*/1, /*early_stop=*/true);
    NullsBeforeTheFirstDummy nulls;
    std::vector<bool> seen(20, false);
    for (const std::size_t j : solver.get_actives()) {
        if (j >= d.groups.size()) { continue; }
        nulls.columns += 1.0;
        const auto group = static_cast<std::size_t>(d.groups[j]);
        if (!seen[group]) { nulls.groups += 1.0; }
        seen[group] = true;
    }
    return nulls;
}

/** @brief Returns the means over data sets, with two dummy blocks of T-Rex+GVS for each of them. */
NullsBeforeTheFirstDummy mean_nulls_before_the_first_dummy(std::uint64_t first, int data_sets, DummyType type) {
    NullsBeforeTheFirstDummy mean;
    for (int number = 0; number < data_sets; ++number) {
        const Data d = null_data(first + static_cast<std::uint64_t>(number));
        tg::CTRexGVSControl control = small_control(/*center=*/true);
        control.seed = static_cast<std::int64_t>(first) + number;
        control.prior_groups = d.groups;
        control.dummy_distribution = dummygen::DummyDistribution(type);
        const BuiltBlocks built = built_blocks(d, control, {{1, 1}});
        for (const ct::MatrixXcd& block : built.blocks) {
            const NullsBeforeTheFirstDummy nulls = nulls_before_the_first_dummy(d, built.X, block);
            mean.columns += nulls.columns / (2.0 * data_sets);
            mean.groups += nulls.groups / (2.0 * data_sets);
        }
    }
    return mean;
}

}  // namespace

/** @brief On a real X with real noise null groups and matched dummy groups enter on equal terms: 20 / 21 of 20 null
 *  groups on average before the first dummy, with 1.03 columns, the number for dummies from a second null data set.
 *  Before a proper dummy 1.70 groups with 1.83 columns enter. Over 250 groups of 150 data sets the matched means lie
 *  in 0.71 to 1.23 and 0.75 to 1.30 (bounds 0.65 to 1.25 and 0.73 to 1.33), and those of the proper dummies above
 *  1.44 and 1.50 (bounds 1.3 and 1.4). */
TEST(MatchedClustersOnEqualTerms, AsManyNullColumnsAsExpectedEnterBeforeTheFirstDummy) {
    constexpr int data_sets = 150;
    const auto matched = mean_nulls_before_the_first_dummy(5000, data_sets, DummyType::MATCHED);
    EXPECT_NEAR(matched.groups, 20.0 / 21.0, 0.3);
    EXPECT_NEAR(matched.columns, 1.03, 0.3);
    const auto gaussian = mean_nulls_before_the_first_dummy(5000, data_sets, DummyType::COMPLEX_GAUSSIAN);
    EXPECT_GT(gaussian.groups, 1.3);
    EXPECT_GT(gaussian.columns, 1.4);
}

// ------------------------------------------------------------------------------------------------
// COMPLEX_GAUSSIAN
// ------------------------------------------------------------------------------------------------

/** @brief A control that names COMPLEX_GAUSSIAN gives the proper draws of the published selector: complex white draws
 *  times the Hermitian factor of the cluster. On a real X no imaginary part is zero. */
TEST(ComplexGaussianClusterBlocks, TheyAreTheProperDrawsOfTheirStreams) {
    const Data real = grouped_data(41, std::vector<Kind>(6, Kind::REAL), interleaved_groups, 115);
    const Data complex = with_share_of_the_means(
        grouped_data(40, kinds_of_the_six_groups, interleaved_groups, 116), 0.1);
    for (const Data* d : {&real, &complex}) {
        for (const bool center : {true, false}) {
            tg::CTRexGVSControl base = with_gaussian_dummies(small_control(center));
            base.prior_groups = d->groups;
            for_every_setting(base, [&](const tg::CTRexGVSControl& control) {
                const BuiltBlocks built = built_blocks(*d, control);
                expect_the_draws(built, control, members_of(d->groups), proper_draw);
                EXPECT_TRUE(holds_for_all(built.blocks, with_both_parts));
            });
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Threads
// ------------------------------------------------------------------------------------------------

/** @brief A run with matched dummies holds the same bits, its blocks included, for every thread budget of the
 *  experiments and of the solvers, on both tracks. */
TEST(MatchedClusterThreads, TheThreadBudgetDoesNotChangeABit) {
    ASSERT_NO_FATAL_FAILURE(assert_matched_by_default());
    const Data d = with_an_active_variable(grouped_data(61, kinds_of_the_six_groups, interleaved_groups, 117));
    struct Budget {
        bool parallel;
        int outer, inner;
    };
    for (const tg::GVSType track : both_tracks) {
        for (const auto strategy : {tc::LLoopStrategy::STANDARD, tc::LLoopStrategy::HCONCAT}) {
            tg::CTRexGVSControl control = small_control(/*center=*/true);
            control.K = 4;
            control.gvs_type = track;
            control.lloop_strategy = strategy;
            control.max_dummy_multiplier = 3;
            const FinishedRun in_sequence = finished_run(d, control);
            EXPECT_GT(in_sequence.result.Phi_mat.maxCoeff(), 0.0) << "a run without votes compares nothing";
            for (const auto& [parallel, outer, inner] : {Budget{false, 1, 2}, Budget{false, 1, 4}, Budget{true, 2, 1},
                                                         Budget{true, 4, 1}, Budget{true, 4, 4}}) {
                SCOPED_TRACE("track " + std::to_string(static_cast<int>(track)) + ", outer budget " +
                             std::to_string(outer) + ", inner budget " + std::to_string(inner));
                control.parallel_rnd_experiments = parallel;
                control.max_outer_threads = outer;
                control.max_inner_threads = inner;
                expect_the_same_run(finished_run(d, control), in_sequence);
            }
        }
    }
}

/** @brief The factor of a cluster and the products with it are the same bits under one and under two Eigen threads, and
 *  the thread count of the caller stays: for 200 columns in 200 rows, where the factor needs no SVD, and for 100
 *  columns in 500 rows with either SVD. Live in a build without BLAS. */
TEST(MatchedClusterThreads, TheEigenThreadsDoNotChangeABit) {
    ASSERT_NO_FATAL_FAILURE(assert_matched_by_default());
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const Data wide = one_cluster(Kind::PROPER, 200, 200, 118), narrow = one_cluster(Kind::PROPER, 500, 100, 172);
    for (const Data* d : {&wide, &narrow}) {
        for (const svd::SVDMethod method : both_svd_methods) {
            SCOPED_TRACE(std::to_string(d->X.cols()) + " columns, method " +
                         std::to_string(static_cast<int>(method)));
            tg::CTRexGVSControl control = small_control(/*center=*/true);
            control.prior_groups = d->groups;
            control.svd_method = method;
            std::vector<std::vector<ct::MatrixXcd>> blocks;
            for (const int threads : {1, 2}) {
                const fx::EigenThreadsScope scope(threads);
                blocks.push_back(built_blocks(*d, control, {{1, 1}}).blocks);
                EXPECT_EQ(Eigen::nbThreads(), threads);
            }
            EXPECT_TRUE(same_bits(blocks[0], blocks[1]));
        }
    }
}

} /* End of namespace ctrex::test::ctrex_selector_methods::ad::ctrex_matched_cluster_dummies */
