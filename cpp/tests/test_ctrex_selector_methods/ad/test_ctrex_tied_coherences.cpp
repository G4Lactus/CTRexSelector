// Tied coherences in the grouped selectors. On a uniform steering grid the coherence of two columns depends on their
// distance in the grid alone, so the coherence distances tie. Computed, they differ in their last bits with the
// scaling mode and the BLAS. T-Rex+GVS and T-Rex+DA take two distances within 2^-32 as tied, in the clustering, in
// the cuts and at the thresholds of the nearest neighbors, so their groups do not follow the last bit.
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/clustering/hierarchical/hclust.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>

#include "../../support/quiet_control.hpp"

namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
namespace dn = ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer;
namespace hc = ctrex::cml_methods::clustering::hierarchical;
namespace ct = ctrex::cutils::types;
namespace lg = ctrex::cutils::logging;
namespace rnd = ctrex::cutils::random;
namespace fx = ctrex::test::support;

namespace ctrex::test::ctrex_selector_methods {

namespace {

using Groups = std::vector<std::vector<Eigen::Index>>;
using Neighborhoods = std::vector<std::vector<std::vector<Eigen::Index>>>;

const std::vector<hc::LinkageMethod> all_linkages = {hc::LinkageMethod::SINGLE, hc::LinkageMethod::COMPLETE,
                                                     hc::LinkageMethod::AVERAGE, hc::LinkageMethod::WARD_D2};
const std::vector<hc::LinkageMethod> linkages_of_da = {hc::LinkageMethod::SINGLE, hc::LinkageMethod::COMPLETE,
                                                       hc::LinkageMethod::AVERAGE};
const std::vector<dn::ScalingMode> all_scalings = {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE,
                                                   dn::ScalingMode::NONE};

/** @brief Returns p neighboring steering vectors of n sensors: entry (m, j) is
 *  exp(2 pi i (first + j) m / (fine n)), so fine = 1 is the orthogonal grid and a larger value a finer one. With
 *  first = 1 no column is constant. */
ct::MatrixXcd steering_grid(Eigen::Index n, Eigen::Index p, int fine, Eigen::Index first = 1) {
    ct::MatrixXcd X(n, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index m = 0; m < n; ++m) {
            const double angle = 2.0 * std::numbers::pi * static_cast<double>((first + j) * m) /
                                 static_cast<double>(fine * n);
            X(m, j) = std::polar(1.0, angle);
        }
    }
    return X;
}

/** @brief Returns a response on two columns of X with seeded proper noise. */
ct::VectorXcd response(const ct::MatrixXcd& X, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    rnd::Normal normal;
    ct::VectorXcd y = X.col(0) + X.col(X.cols() - 1);
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        const double re = normal(gen);
        y(i) += 0.5 * ct::Scalar(re, normal(gen));
    }
    return y;
}

/** @brief Returns four columns in six rows: columns 0 and 1 have the coherence 0.5 - 1e-12, which lies within the
 *  tolerance of 0.5, columns 2 and 3 have 0.5 - 1e-9, which does not, and every other pair is orthogonal. */
ct::MatrixXcd pairs_next_to_one_half() {
    ct::MatrixXcd X = ct::MatrixXcd::Zero(6, 4);
    const double inside = 0.5 - 1e-12, outside = 0.5 - 1e-9;
    X(0, 0) = 1.0;
    X(0, 1) = inside;
    X(1, 1) = std::sqrt(1.0 - inside * inside);
    X(2, 2) = 1.0;
    X(2, 3) = outside;
    X(3, 3) = std::sqrt(1.0 - outside * outside);
    return X;
}

class GroupsProbe : public tg::CTRexGVSSelector {
public:
    using tg::CTRexGVSSelector::CTRexGVSSelector;
    using tg::CTRexGVSSelector::on_select_begin;
    using tg::CTRexGVSSelector::clusters_;
};

class NeighborsProbe : public da::CTRexDASelector {
public:
    using da::CTRexDASelector::CTRexDASelector;
    using da::CTRexDASelector::setup_da;
    using da::CTRexDASelector::gr_j_list_;
    using da::CTRexDASelector::rho_grid_;
};

/** @brief Returns the groups that T-Rex+GVS finds on a copy of X, with a fixed lambda2. */
Groups found_groups(ct::MatrixXcd X, tg::CTRexGVSControl control) {
    ct::VectorXcd y = response(X, 5);
    Eigen::Map<Eigen::MatrixXcd> X_map(X.data(), X.rows(), X.cols());
    const Eigen::Map<Eigen::VectorXcd> y_map(y.data(), y.size());
    control.lambda2 = 0.1;
    const lg::ScopedWarningsOff quiet(true);  // of a design that the caller scales
    GroupsProbe probe(X_map, y_map, control);
    probe.on_select_begin();
    return probe.clusters_;
}

/** @brief The dependency structure of T-Rex+DA on a copy of X, and the warnings of its setup that name da_method. */
struct Structure {
    Neighborhoods neighbors;
    std::vector<double> rho_grid;
    std::vector<std::string> warnings;
};

Structure dependency_structure(ct::MatrixXcd X, const da::CTRexDAControl& control) {
    ct::VectorXcd y = response(X, 5);
    Eigen::Map<Eigen::MatrixXcd> X_map(X.data(), X.rows(), X.cols());
    const Eigen::Map<Eigen::VectorXcd> y_map(y.data(), y.size());
    Structure out;
    lg::ScopedWarningCollector collector;
    NeighborsProbe probe(X_map, y_map, control);
    probe.setup_da();
    for (const std::string& warning : collector.take()) {
        if (warning.rfind("CTRexDASelector: da_method = ", 0) == 0) { out.warnings.push_back(warning); }
    }
    out.neighbors = probe.gr_j_list_;
    out.rho_grid = probe.rho_grid_;
    return out;
}

/** @brief Returns one level of prior groups that halves the columns. */
std::vector<std::vector<Eigen::Index>> two_halves(Eigen::Index p) {
    std::vector<Eigen::Index> level(static_cast<std::size_t>(p));
    for (Eigen::Index j = 0; j < p; ++j) { level[static_cast<std::size_t>(j)] = (2 * j) / p; }
    return {level};
}

std::string name_of(hc::LinkageMethod linkage, dn::ScalingMode scaling, bool center) {
    return "linkage " + std::to_string(static_cast<int>(linkage)) + ", scaling " +
           std::to_string(static_cast<int>(scaling)) + (center ? ", center" : ", no center");
}

}  // namespace

/** @brief The first four columns of a grid with half the orthogonal spacing in 8 rows, exp(2 pi i j m / 16): the
 *  three pairs of neighbors tie at the coherence 0.6407, and complete linkage with a cut at 0.5 gives the two pairs
 *  with the smaller indices under every scaling mode. Without the tolerance the last bit of a distance picks the
 *  pair that merges first. */
TEST(TiedCoherences, FourNeighborsOfAGridFormTheSameTwoPairsUnderEveryScaling) {
    const ct::MatrixXcd X = steering_grid(8, 4, 2, /*first=*/0);
    for (const dn::ScalingMode scaling : all_scalings) {
        auto control = fx::quiet_control<tg::CTRexGVSControl>(0.2, 11);
        control.hc_linkage = hc::LinkageMethod::COMPLETE;
        control.scaling_mode = scaling;
        EXPECT_EQ(found_groups(X, control), (Groups{{0, 1}, {2, 3}})) << "scaling " << static_cast<int>(scaling);
    }
}

/** @brief On steering grids T-Rex+GVS finds the same groups under every scaling mode, with every linkage, with and
 *  without centering. */
TEST(TiedCoherences, TheGroupsOfASteeringGridDoNotDependOnTheScaling) {
    for (const int fine : {1, 2, 4}) {
        const ct::MatrixXcd X = steering_grid(30, 24, fine);
        for (const hc::LinkageMethod linkage : all_linkages) {
            for (const bool center : {false, true}) {
                auto control = fx::quiet_control<tg::CTRexGVSControl>(0.2, 11);
                control.hc_linkage = linkage;
                control.center = center;
                control.scaling_mode = dn::ScalingMode::L2;
                const Groups of_l2 = found_groups(X, control);
                for (const dn::ScalingMode scaling : {dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
                    control.scaling_mode = scaling;
                    EXPECT_EQ(found_groups(X, control), of_l2)
                        << "grid " << fine << ", " << name_of(linkage, scaling, center);
                }
            }
        }
    }
}

/** @brief On steering grids BT, PRIOR_GROUPS and NN have the same neighborhoods under L2 and ZSCORE, with the three
 *  linkages of T-Rex+DA, with and without centering, and their grids agree to 1e-9. */
TEST(TiedCoherences, TheNeighborhoodsOfASteeringGridDoNotDependOnTheScaling) {
    for (const int fine : {1, 2, 4}) {
        const ct::MatrixXcd X = steering_grid(30, 24, fine);
        for (const hc::LinkageMethod linkage : linkages_of_da) {
            for (const bool center : {false, true}) {
                for (const int kind : {0, 1, 2}) {  // BT, PRIOR_GROUPS, NN
                    if (kind == 2 && linkage != hc::LinkageMethod::SINGLE) { continue; }  // NN reads no linkage
                    auto control = fx::quiet_control<da::CTRexDAControl>(0.2, 11);
                    control.da_method = kind == 2 ? da::DAMethod::NN : da::DAMethod::BT;
                    if (kind == 1) { control.prior_groups = two_halves(X.cols()); }
                    control.hc_linkage = linkage;
                    control.center = center;
                    control.scaling_mode = dn::ScalingMode::L2;
                    const Structure of_l2 = dependency_structure(X, control);
                    control.scaling_mode = dn::ScalingMode::ZSCORE;
                    const Structure of_zscore = dependency_structure(X, control);
                    const std::string where = "grid " + std::to_string(fine) + ", kind " + std::to_string(kind) +
                                              ", " + name_of(linkage, dn::ScalingMode::ZSCORE, center);
                    EXPECT_EQ(of_zscore.neighbors, of_l2.neighbors) << where;
                    ASSERT_EQ(of_zscore.rho_grid.size(), of_l2.rho_grid.size()) << where;
                    for (std::size_t r = 0; r < of_l2.rho_grid.size(); ++r) {
                        EXPECT_NEAR(of_zscore.rho_grid[r], of_l2.rho_grid[r], 1e-9) << where << ", point " << r;
                    }
                }
            }
        }
    }
}

/** @brief A cut at 1 - corr_max takes a pair whose coherence lies within the tolerance below corr_max, and not a
 *  pair that lies 1e-9 below it. */
TEST(TiedCoherences, ACoherenceWithinTheToleranceOfCorrMaxIsGrouped) {
    const ct::MatrixXcd X = pairs_next_to_one_half();
    for (const hc::LinkageMethod linkage : all_linkages) {
        for (const dn::ScalingMode scaling : all_scalings) {
            auto control = fx::quiet_control<tg::CTRexGVSControl>(0.2, 11);
            control.hc_linkage = linkage;
            control.scaling_mode = scaling;
            control.corr_max = 0.5;
            EXPECT_EQ(found_groups(X, control), (Groups{{0, 1}, {2}, {3}})) << name_of(linkage, scaling, false);
        }
    }
}

/** @brief NN takes a column as a neighbor at a threshold when its coherence lies within the tolerance below the
 *  threshold, and not when it lies 1e-9 below it. The grid of three points is 0, 0.5 and 1. */
TEST(TiedCoherences, ANeighborWithinTheToleranceOfAThresholdCounts) {
    const ct::MatrixXcd X = pairs_next_to_one_half();
    for (const dn::ScalingMode scaling : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
        auto control = fx::quiet_control<da::CTRexDAControl>(0.2, 11);
        control.da_method = da::DAMethod::NN;
        control.hc_grid_length = 3;
        control.scaling_mode = scaling;
        const Structure s = dependency_structure(X, control);
        ASSERT_EQ(s.rho_grid, (std::vector<double>{0.0, 0.5, 1.0}));
        using List = std::vector<Eigen::Index>;
        EXPECT_EQ(s.neighbors[0][1], (List{1}));
        EXPECT_EQ(s.neighbors[1][1], (List{0}));
        EXPECT_EQ(s.neighbors[2][1], List{});
        EXPECT_EQ(s.neighbors[3][1], List{});
        for (std::size_t j = 0; j < 4; ++j) {
            EXPECT_EQ(s.neighbors[j][0].size(), 3u) << "column " << j;
            EXPECT_TRUE(s.neighbors[j][2].empty()) << "column " << j;
        }
    }
}

/** @brief At its last grid point, rho = 1, BT cuts at the height 0 with the tolerance: two columns with the
 *  coherence 1 - 1e-12 stay one group there, as two proportional columns do, and the others stand alone. */
TEST(TiedCoherences, TheLastPointOfBTKeepsColumnsWithinTheToleranceTogether) {
    ct::MatrixXcd X = ct::MatrixXcd::Zero(6, 4);
    const double c = 1.0 - 1e-12;
    X(0, 0) = 1.0;
    X(0, 1) = c;
    X(1, 1) = std::sqrt((1.0 - c) * (1.0 + c));
    X(2, 2) = 1.0;
    X(3, 3) = 1.0;
    for (const dn::ScalingMode scaling : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
        auto control = fx::quiet_control<da::CTRexDAControl>(0.2, 11);
        control.scaling_mode = scaling;
        const Structure s = dependency_structure(X, control);
        ASSERT_EQ(s.rho_grid.back(), 1.0);
        using List = std::vector<Eigen::Index>;
        EXPECT_EQ(s.neighbors[0].back(), (List{1}));
        EXPECT_EQ(s.neighbors[1].back(), (List{0}));
        EXPECT_TRUE(s.neighbors[2].back().empty());
        EXPECT_TRUE(s.neighbors[3].back().empty());
    }
}

/** @brief BT and PRIOR_GROUPS warn when all merges of the clustering have one height, as single linkage has on a
 *  uniform grid. They do not warn with complete linkage, on columns without ties or for a single merge. */
TEST(TiedCoherences, OneMergeHeightIsNamedInAWarning) {
    const ct::MatrixXcd grid = steering_grid(30, 12, 2);
    const std::string tail_bt = "), as on a uniform grid whose neighbors are equally coherent or with proportional "
                                "columns. Below rho = 1 all columns form one group, and the selection can be empty.";
    const std::string tail_prior = "), as on a uniform grid whose neighbors are equally coherent or with "
                                   "proportional columns. Below rho = 1 every prior group stays whole, and the "
                                   "selection can be empty.";
    const auto ends_with = [](const std::string& text, const std::string& end) {
        return text.size() >= end.size() && text.compare(text.size() - end.size(), end.size(), end) == 0;
    };
    for (const dn::ScalingMode scaling : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
        auto control = fx::quiet_control<da::CTRexDAControl>(0.2, 11);
        control.scaling_mode = scaling;
        control.hc_linkage = hc::LinkageMethod::SINGLE;
        const Structure bt = dependency_structure(grid, control);
        ASSERT_EQ(bt.warnings.size(), 1u);
        const std::string start_bt = "CTRexDASelector: da_method = BT: all 11 merges of the column clustering have "
                                     "one height (0.";
        EXPECT_EQ(bt.warnings[0].rfind(start_bt, 0), 0u) << bt.warnings[0];
        EXPECT_TRUE(ends_with(bt.warnings[0], tail_bt)) << bt.warnings[0];
        // every grid point below the last has all columns in one group
        for (std::size_t r = 0; r + 1 < bt.rho_grid.size(); ++r) { EXPECT_EQ(bt.neighbors[0][r].size(), 11u); }
        EXPECT_TRUE(bt.neighbors[0].back().empty());

        control.prior_groups = two_halves(grid.cols());
        const Structure prior = dependency_structure(grid, control);
        ASSERT_EQ(prior.warnings.size(), 1u);
        const std::string start_prior = "CTRexDASelector: da_method = PRIOR_GROUPS: all 10 merges of the column "
                                        "clustering have one height (0.";
        EXPECT_EQ(prior.warnings[0].rfind(start_prior, 0), 0u) << prior.warnings[0];
        EXPECT_TRUE(ends_with(prior.warnings[0], tail_prior)) << prior.warnings[0];
        control.prior_groups.clear();

        control.hc_linkage = hc::LinkageMethod::COMPLETE;
        EXPECT_TRUE(dependency_structure(grid, control).warnings.empty());
        control.hc_linkage = hc::LinkageMethod::SINGLE;
        EXPECT_TRUE(dependency_structure(grid.leftCols(2), control).warnings.empty());

        ct::MatrixXcd random(30, 12);
        std::mt19937_64 gen(3);
        rnd::Normal normal;
        for (Eigen::Index k = 0; k < random.size(); ++k) {
            const double re = normal(gen);
            random(k) = ct::Scalar(re, normal(gen));
        }
        EXPECT_TRUE(dependency_structure(random, control).warnings.empty());
    }
}

}  // namespace ctrex::test::ctrex_selector_methods
