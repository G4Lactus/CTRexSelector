// The options of T-Rex+GVS against a second computation: the groups of corr_max and of hc_linkage from the coherences
// of the columns, and the picks of the rules for lambda2 from a cross-validation in the loops of this file, for two
// values of cv_n_folds, cv_seed, prior_groups and center. Every property is measured on more rows than columns and on
// more columns than rows, for real and for complex data.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_gvs_options {

namespace {

namespace ct = ctrex::utils::types;
namespace fx = ctrex::test::support;
namespace lg = ctrex::utils::logging;
namespace ms = ctrex::ml_methods::model_selection;
namespace rnd = ctrex::utils::random;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
using Linkage = ctrex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod;
using Method = tg::GVSLambda2Method;
using Groups = std::vector<Eigen::Index>;
using Rows = std::vector<Eigen::Index>;

// ------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------

/** @brief The size, the kind and the seed of a data set. */
struct DataSet {
    const char* name;
    Eigen::Index n, p;
    bool real;
    std::uint64_t seed;
};

/** @brief A design and a response. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
};

/** @brief Draws of variance 1, real or complex. */
class Draws {
public:
    explicit Draws(const DataSet& set) : gen_(set.seed), real_(set.real) {}
    ct::Scalar operator()() {
        return real_ ? ct::Scalar(normal_(gen_), 0.0) : fx::draw_complex(normal_, gen_, std::sqrt(0.5));
    }

private:
    std::mt19937_64 gen_;
    rnd::Normal normal_;
    bool real_;
};

/** @brief Each column is the one before it times 0.8 and a phase, plus noise: the coherence falls along the chain. */
Data chain_of_columns(const DataSet& set) {
    Draws draw(set);
    const ct::Scalar turn = set.real ? ct::Scalar(-0.8, 0.0) : ct::Scalar(0.48, 0.64);
    Data d{ct::MatrixXcd(set.n, set.p), ct::VectorXcd(set.n)};
    for (Eigen::Index i = 0; i < set.n; ++i) {
        for (Eigen::Index j = 0; j < set.p; ++j) {
            d.X(i, j) = j == 0 ? draw() : turn * d.X(i, j - 1) + 0.6 * draw();
        }
        d.y(i) = d.X(i, 0) + 0.5 * draw();
    }
    return d;
}

constexpr Eigen::Index group_size = 3;

/** @brief Groups of three correlated columns. Two of them hold a pair of active columns with opposite coefficients, and
 *  a third one holds a single active column. The columns have a mean of size 1 and the response one of size 2. */
Data grouped_columns(const DataSet& set) {
    Draws draw(set);
    const ct::Scalar turn = set.real ? ct::Scalar(-1.0, 0.0) : ct::Scalar(0.6, 0.8);
    Data d{ct::MatrixXcd(set.n, set.p), ct::VectorXcd(set.n)};
    for (Eigen::Index i = 0; i < set.n; ++i) {
        ct::Scalar shared = 0.0;
        d.y(i) = 2.0 * turn + draw();
        for (Eigen::Index j = 0; j < set.p; ++j) {
            if (j % group_size == 0) { shared = draw(); }
            const ct::Scalar entry = shared + 0.6 * draw();
            if (j % group_size == 0 && j <= 2 * group_size) { d.y(i) += entry; }
            if (j % group_size == 1 && j < 2 * group_size) { d.y(i) -= entry; }
            d.X(i, j) = entry + turn;
        }
    }
    return d;
}

// ------------------------------------------------------------------------------------------------
// Groups by the definition
// ------------------------------------------------------------------------------------------------

/** @brief The moduli of the coherences x_i^H x_j / (|x_i| |x_j|). */
ct::MatrixXd abs_corrs_of(const ct::MatrixXcd& X) {
    ct::MatrixXd moduli(X.cols(), X.cols());
    for (Eigen::Index i = 0; i < X.cols(); ++i) {
        for (Eigen::Index j = 0; j < X.cols(); ++j) {
            moduli(i, j) = std::abs(X.col(i).dot(X.col(j))) / (X.col(i).norm() * X.col(j).norm());
        }
    }
    return moduli;
}

/** @brief The ids 0, 1, ... of the columns, numbered by the first column of a group, from any marks of the groups. */
Groups numbered(const Groups& marks) {
    Groups seen, ids;
    for (const Eigen::Index mark : marks) {
        auto place = std::find(seen.begin(), seen.end(), mark);
        if (place == seen.end()) { place = seen.insert(seen.end(), mark); }
        ids.push_back(place - seen.begin());
    }
    return ids;
}

/** @brief The columns that a chain of coherences of at least @p corr_max connects: the groups of single linkage. */
Groups connected_columns(const ct::MatrixXd& abs_corrs, double corr_max) {
    Groups marks(static_cast<std::size_t>(abs_corrs.cols()));
    std::iota(marks.begin(), marks.end(), Eigen::Index{0});
    for (std::size_t pass = 0; pass < marks.size(); ++pass) {
        for (std::size_t i = 0; i < marks.size(); ++i) {
            for (std::size_t j = 0; j < marks.size(); ++j) {
                const double abs_corr = abs_corrs(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                if (abs_corr >= corr_max) { marks[i] = std::min(marks[i], marks[j]); }
            }
        }
    }
    return numbered(marks);
}

/** @brief The groups of a linkage: the two closest clusters merge as long as their distance 1 - coherence is at most
 *  1 - corr_max. The distance of two clusters is the smallest, the largest or the mean one of their columns, or under
 *  WPGMA the mean of the distances of the two clusters that merged last, whatever their sizes. */
Groups merged_columns(const ct::MatrixXd& abs_corrs, Linkage linkage, double corr_max) {
    ct::MatrixXd apart = 1.0 - abs_corrs.array();
    std::vector<Groups> clusters;
    for (Eigen::Index j = 0; j < apart.cols(); ++j) { clusters.push_back({j}); }
    const auto last = static_cast<Eigen::Index>(clusters.size());
    for (;;) {
        Eigen::Index a = -1, b = -1;
        for (Eigen::Index i = 0; i < last; ++i) {
            for (Eigen::Index j = i + 1; j < last; ++j) {
                if (clusters[static_cast<std::size_t>(i)].empty() || clusters[static_cast<std::size_t>(j)].empty()) {
                    continue;
                }
                if (a < 0 || apart(i, j) < apart(a, b)) { a = i; b = j; }
            }
        }
        if (a < 0 || apart(a, b) > 1.0 - corr_max) { break; }
        Groups& first = clusters[static_cast<std::size_t>(a)];
        Groups& second = clusters[static_cast<std::size_t>(b)];
        const auto size_a = static_cast<double>(first.size()), size_b = static_cast<double>(second.size());
        for (Eigen::Index c = 0; c < last; ++c) {
            const double to_a = apart(a, c), to_b = apart(b, c);
            double merged = 0.5 * (to_a + to_b);
            if (linkage == Linkage::SINGLE) { merged = std::min(to_a, to_b); }
            if (linkage == Linkage::COMPLETE) { merged = std::max(to_a, to_b); }
            if (linkage == Linkage::AVERAGE) { merged = (size_a * to_a + size_b * to_b) / (size_a + size_b); }
            apart(a, c) = merged;
            apart(c, a) = merged;
        }
        first.insert(first.end(), second.begin(), second.end());
        second.clear();
    }
    Groups marks(static_cast<std::size_t>(last));
    for (const Groups& cluster : clusters) {
        for (const Eigen::Index j : cluster) { marks[static_cast<std::size_t>(j)] = cluster.front(); }
    }
    return numbered(marks);
}

// ------------------------------------------------------------------------------------------------
// The rules for lambda2 by their definition
// ------------------------------------------------------------------------------------------------

/** @brief The settings that a rule reads here, beside its method. */
struct RuleSettings {
    Groups groups;
    int n_folds = 5;
    unsigned seed = 5;
    bool center = true;
};

// The grids of the rules in this file
constexpr Eigen::Index ridge_values = 40;
constexpr double ridge_ratio = 1e-3;
constexpr Eigen::Index informed_values = 10;
constexpr Eigen::Index path_points = 7;

/** @brief @p size values from @p first to @p last, evenly in the logarithm. */
ct::VectorXd log_grid(double first, double last, Eigen::Index size) {
    ct::VectorXd grid(size);
    for (Eigen::Index k = 0; k < size; ++k) {
        grid(k) = first * std::pow(last / first, static_cast<double>(k) / static_cast<double>(size - 1));
    }
    return grid;
}

/** @brief The rows of @p d that @p rows names. */
Data rows_of(const Data& d, const Rows& rows) {
    Data part{ct::MatrixXcd(static_cast<Eigen::Index>(rows.size()), d.X.cols()),
              ct::VectorXcd(static_cast<Eigen::Index>(rows.size()))};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        part.X.row(static_cast<Eigen::Index>(i)) = d.X.row(rows[i]);
        part.y(static_cast<Eigen::Index>(i)) = d.y(rows[i]);
    }
    return part;
}

/** @brief The rows and their negatives. All means are 0, so a class that centers its data changes nothing and fits the
 *  rows without an intercept. */
Data with_the_negatives(const Data& d) {
    Data both{ct::MatrixXcd(2 * d.X.rows(), d.X.cols()), ct::VectorXcd(2 * d.y.size())};
    both.X << d.X, -d.X;
    both.y << d.y, -d.y;
    return both;
}

/** @brief A curve of held-out errors over lambda2, with the standard error of each of them. */
struct Curve {
    ct::VectorXd lambda2s, errors, bands;

    /** @brief The pick of @p method: the value of the smallest error, or the largest one whose error lies within one
     *  standard error of it. */
    [[nodiscard]] double pick(Method method) const {
        Eigen::Index best = 0;
        const double smallest = errors.minCoeff(&best);
        double largest = lambda2s(best);
        for (Eigen::Index k = 0; k < errors.size(); ++k) {
            if (errors(k) <= smallest + bands(best)) { largest = std::max(largest, lambda2s(k)); }
        }
        return method == Method::CV_MIN_IEN_CCD ? lambda2s(best) : largest;
    }
};

/** @brief The curve of @p method by its definition: folds of the rows in a seeded order, and the held-out error for
 *  every lambda2, under the informed rules with the best lambda_1. An intercept is fitted exactly under @p s.center. */
Curve curve_of(const Data& d, Method method, const RuleSettings& s) {
    const bool ridge = method == Method::CV_1SE_CCD;
    // The columns at norm 1 and the response, as the solver sees them. The ridge rule scales the response as well.
    Data working = d;
    if (s.center) {
        working.X.rowwise() -= d.X.colwise().mean();
        working.y.array() -= d.y.mean();
    }
    working.X.colwise().normalize();
    const double root = std::sqrt(static_cast<double>(d.X.rows()));
    if (ridge) { working.y *= root / working.y.norm(); }
    const double largest = (working.X.adjoint() * working.y).cwiseAbs().maxCoeff();
    const double ridge_top = 1e3 * largest / root;
    Curve curve;
    curve.lambda2s = ridge ? log_grid(ridge_top, ridge_ratio * ridge_top, ridge_values)
                           : log_grid(1e-4 * largest, largest, informed_values);
    curve.errors = ct::VectorXd::Zero(curve.lambda2s.size());
    curve.bands = curve.errors;
    const ct::VectorXd lambda1s = log_grid(largest, 1e-2 * largest, path_points);
    Eigen::VectorXi groups(d.X.cols());
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        groups(j) = static_cast<int>(s.groups[static_cast<std::size_t>(j)]);
    }

    // One column of coefficients for every lambda_1, and a single one for the ridge regression
    const auto coefficients_on = [&](const Data& rows, double lambda2) -> ct::MatrixXcd {
        const Data fitted = s.center ? rows : with_the_negatives(rows);
        if (ridge) {
            ms::ElasticNet fit;
            fit.fit(fitted.X, fitted.y, ct::VectorXd::Constant(1, lambda2), /*alpha=*/0.0);
            return fit.get_coef();
        }
        // A column of norm 1 and its negative have the norm sqrt(2), and lambda_1 counts in that unit
        ms::InformedElasticNet fit;
        fit.fit(fitted.X, fitted.y, lambda2, groups, (s.center ? 1.0 : std::sqrt(2.0)) * lambda1s);
        return fit.get_coef();
    };

    Rows order(static_cast<std::size_t>(d.X.rows()));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    std::mt19937 gen(s.seed);
    rnd::shuffle(order.begin(), order.end(), gen);

    const auto folds = static_cast<double>(s.n_folds);
    for (Eigen::Index k = 0; k < curve.lambda2s.size(); ++k) {
        ct::MatrixXd by_fold(s.n_folds, ridge ? 1 : path_points);
        for (int f = 0; f < s.n_folds; ++f) {
            Rows in, out;
            for (std::size_t i = 0; i < order.size(); ++i) {
                (static_cast<int>(i) % s.n_folds == f ? out : in).push_back(order[i]);
            }
            const Data train = rows_of(working, in), test = rows_of(working, out);
            const ct::MatrixXcd coefficients = coefficients_on(train, curve.lambda2s(k));
            for (Eigen::Index l = 0; l < coefficients.cols(); ++l) {
                const ct::Scalar constant =
                    s.center ? (train.y - train.X * coefficients.col(l)).mean() : ct::Scalar(0.0, 0.0);
                by_fold(f, l) = ((test.y - test.X * coefficients.col(l)).array() - constant).abs2().mean();
            }
        }
        Eigen::Index best = 0;
        curve.errors(k) = by_fold.colwise().mean().minCoeff(&best);
        curve.bands(k) =
            (by_fold.col(best).array() - curve.errors(k)).matrix().norm() / std::sqrt(folds * (folds - 1.0));
    }
    return curve;
}

// ------------------------------------------------------------------------------------------------
// Runs of the selector
// ------------------------------------------------------------------------------------------------

/** @brief The result of a short run on a copy of the data. */
tg::CTRexGVSResult result_of(const Data& d, tg::CTRexGVSControl control) {
    const lg::ScopedWarningsOff quiet(true);
    Data copy = d;
    Eigen::Map<Eigen::MatrixXcd> X(copy.X.data(), copy.X.rows(), copy.X.cols());
    const Eigen::Map<Eigen::VectorXcd> y(copy.y.data(), copy.y.size());
    control.K = 5;
    control.max_dummy_multiplier = 1;
    tg::CTRexGVSSelector selector(X, y, /*tFDR=*/0.2, control);
    selector.select();
    return selector.get_result();
}

/** @brief The groups that the selector forms from the columns. */
Groups groups_of(const Data& d, Linkage linkage, double corr_max) {
    auto control = fx::quiet_control<tg::CTRexGVSControl>(/*seed=*/11);
    control.hc_linkage = linkage;
    control.corr_max = corr_max;
    const tg::CTRexGVSResult result = result_of(d, control);
    const Groups ids(result.assigned_groups.begin(), result.assigned_groups.end());
    EXPECT_EQ(static_cast<Eigen::Index>(result.num_groups), *std::max_element(ids.begin(), ids.end()) + 1);
    return ids;
}

/** @brief The lambda2 that a rule of the selector picks. */
double lambda2_of(const Data& d, Method method, const RuleSettings& s) {
    auto control = fx::quiet_control<tg::CTRexGVSControl>(/*seed=*/11);
    control.gvs_type = method == Method::CV_1SE_CCD ? tg::GVSType::EN : tg::GVSType::IEN;
    control.lambda2_method = method;
    control.prior_groups = s.groups;
    control.center = s.center;
    control.cv_n_folds = s.n_folds;
    control.cv_seed = s.seed;
    control.cv_n_lambda = ridge_values;
    control.cv_lambda_min_ratio = ridge_ratio;
    control.cv_n_lambda2 = informed_values;
    control.cv_n_lambda1 = path_points;
    control.cv_dfmax_ratio = 0.0;  // no support cap
    return result_of(d, control).lambda2_used;
}

/** @brief The groups of three neighbors that the data has. */
Groups neighbors(Eigen::Index p) {
    Groups groups;
    for (Eigen::Index j = 0; j < p; ++j) { groups.push_back(j / group_size); }
    return groups;
}

/** @brief Groups of three columns that lie p / 3 apart, and that share nothing. */
Groups strangers(Eigen::Index p) {
    Groups groups;
    for (Eigen::Index j = 0; j < p; ++j) { groups.push_back(j % (p / group_size)); }
    return groups;
}

constexpr Method rules[] = {Method::CV_1SE_CCD, Method::CV_1SE_IEN_CCD, Method::CV_MIN_IEN_CCD};
constexpr const char* rule_names[] = {"CV_1SE_CCD", "CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD"};

/** @brief Four data sets of one test, one for each domain and kind. Their seeds are chosen: the second value of an
 *  option has to change every group or pick that is compared, and no coherence or error may lie close to a bound. */
std::vector<DataSet> data_sets(const std::vector<std::uint64_t>& seeds) {
    return {{"n >= p, complex", 40, 12, false, seeds[0]},
            {"n >= p, real", 40, 12, true, seeds[1]},
            {"p > n, complex", 20, 24, false, seeds[2]},
            {"p > n, real", 20, 24, true, seeds[3]}};
}

/** @brief The curves behind the three rules under one setting: the two informed rules share theirs. */
struct Curves {
    Curve ridge, informed;

    Curves(const Data& d, const RuleSettings& s)
        : ridge(curve_of(d, Method::CV_1SE_CCD, s)), informed(curve_of(d, Method::CV_1SE_IEN_CCD, s)) {}

    /** @brief The pick of the rule @p method. */
    [[nodiscard]] double pick(Method method) const {
        return (method == Method::CV_1SE_CCD ? ridge : informed).pick(method);
    }
};

/** @brief Expects that the selector picks the lambda2 of @p expected under @p s, for the rules from @p first_rule on,
 *  and that @p other, the curves for another value of the option, have other picks. */
void expect_the_picks(const Data& d, const RuleSettings& s, const Curves& expected, const Curves& other,
                      std::size_t first_rule = 0) {
    for (std::size_t rule = first_rule; rule < std::size(rules); ++rule) {
        SCOPED_TRACE(rule_names[rule]);
        const double pick = expected.pick(rules[rule]);
        EXPECT_GT(std::abs(pick / other.pick(rules[rule]) - 1.0), 0.01) << "the option has to matter on these data";
        EXPECT_NEAR(lambda2_of(d, rules[rule], s), pick, 1e-9 * pick);
    }
}

}  // namespace

/** @brief Single linkage joins the columns that a chain of coherences of at least corr_max connects. */
TEST(CTRexGVSOptions, CorrMaxIsTheCorrThatJoinsTwoColumns) {
    for (const DataSet& set : data_sets({780, 1102, 2700, 2302})) {
        SCOPED_TRACE(set.name);
        const Data d = chain_of_columns(set);
        const ct::MatrixXd abs_corrs = abs_corrs_of(d.X);
        const Groups wide = connected_columns(abs_corrs, 0.5), narrow = connected_columns(abs_corrs, 0.8);
        EXPECT_NE(wide, narrow) << "the option has to matter on these data";
        EXPECT_EQ(groups_of(d, Linkage::SINGLE, 0.5), wide);
        EXPECT_EQ(groups_of(d, Linkage::SINGLE, 0.8), narrow);
    }
}

/** @brief Every linkage forms the groups of its own definition, and on these data they are four different ones. */
TEST(CTRexGVSOptions, EveryLinkageFormsItsOwnGroups) {
    const Linkage linkages[] = {Linkage::SINGLE, Linkage::COMPLETE, Linkage::AVERAGE, Linkage::WPGMA};
    for (const DataSet& set : data_sets({780, 1102, 2700, 2302})) {
        const Data d = chain_of_columns(set);
        std::vector<Groups> seen;
        for (const Linkage linkage : linkages) {
            SCOPED_TRACE(::testing::Message() << set.name << ", linkage " << static_cast<int>(linkage));
            const Groups groups = merged_columns(abs_corrs_of(d.X), linkage, 0.5);
            EXPECT_EQ(std::count(seen.begin(), seen.end(), groups), 0) << "the option has to matter on these data";
            EXPECT_EQ(groups_of(d, linkage, 0.5), groups);
            seen.push_back(groups);
        }
    }
}

/** @brief Every rule cross-validates over cv_n_folds folds. */
TEST(CTRexGVSOptions, TheRulesReadTheNumberOfFolds) {
    for (const DataSet& set : data_sets({175, 474, 560, 208})) {
        SCOPED_TRACE(set.name);
        const RuleSettings five{.groups = neighbors(set.p), .n_folds = 5};
        const RuleSettings eight{.groups = neighbors(set.p), .n_folds = 8};
        const Data d = grouped_columns(set);
        const Curves of_five(d, five), of_eight(d, eight);
        expect_the_picks(d, five, of_five, of_eight);
        expect_the_picks(d, eight, of_eight, of_five);
    }
}

/** @brief cv_seed gives the order in which every rule deals the rows out to the folds. */
TEST(CTRexGVSOptions, TheRulesReadTheSeedOfTheFolds) {
    for (const DataSet& set : data_sets({969, 108, 922, 539})) {
        SCOPED_TRACE(set.name);
        const RuleSettings five{.groups = neighbors(set.p), .seed = 5}, six{.groups = neighbors(set.p), .seed = 6};
        const Data d = grouped_columns(set);
        const Curves of_five(d, five), of_six(d, six);
        expect_the_picks(d, five, of_five, of_six);
        expect_the_picks(d, six, of_six, of_five);
    }
}

/** @brief The informed rules penalize the groups of prior_groups, whether their columns are alike or not. */
TEST(CTRexGVSOptions, TheInformedRulesReadThePriorGroups) {
    for (const DataSet& set : data_sets({969, 155, 21, 451})) {
        SCOPED_TRACE(set.name);
        const RuleSettings alike{.groups = neighbors(set.p)}, apart{.groups = strangers(set.p)};
        const Data d = grouped_columns(set);
        const Curves of_alike(d, alike), of_apart(d, apart);
        expect_the_picks(d, alike, of_alike, of_apart, /*first_rule=*/1);
        expect_the_picks(d, apart, of_apart, of_alike, /*first_rule=*/1);
    }
}

/** @brief Under center = true every rule fits an intercept, on columns and a response that have a mean. */
TEST(CTRexGVSOptions, WithCenteringTheRulesFitAnIntercept) {
    for (const DataSet& set : data_sets({129, 153, 263, 401})) {
        SCOPED_TRACE(set.name);
        const RuleSettings with{.groups = neighbors(set.p), .center = true};
        const RuleSettings without{.groups = neighbors(set.p), .center = false};
        const Data d = grouped_columns(set);
        expect_the_picks(d, with, Curves(d, with), Curves(d, without));
    }
}

/** @brief Under center = false no rule fits an intercept: neither the columns nor the response are centered, not in the
 *  grids, not in the folds and not in the scale of the response that the ridge rule divides by. */
TEST(CTRexGVSOptions, WithoutCenteringTheRulesFitNoIntercept) {
    for (const DataSet& set : data_sets({129, 153, 263, 401})) {
        SCOPED_TRACE(set.name);
        const RuleSettings with{.groups = neighbors(set.p), .center = true};
        const RuleSettings without{.groups = neighbors(set.p), .center = false};
        const Data d = grouped_columns(set);
        expect_the_picks(d, without, Curves(d, without), Curves(d, with));
    }
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::ctrex_gvs_options
