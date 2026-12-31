// The two cross-validation classes against a second computation from their definition, in plain loops: the grids, the
// error of every fold, its mean and standard error, and the two picks. The single fits come from the classes ElasticNet
// and InformedElasticNet, whose stationarity conditions are checked apart. Every property is measured on more rows than
// columns and on more columns than rows, for real and for complex data.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/complex_draws.hpp"

namespace ctrex::test::ml_methods {

namespace {

namespace ct = ctrex::cutils::types;
namespace fx = ctrex::test::support;
namespace ms = ctrex::cml_methods::model_selection;
namespace rnd = ctrex::cutils::random;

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
constexpr DataSet data_sets[] = {{"n >= p, complex", 40, 12, false, 59},
                                 {"n >= p, real", 40, 12, true, 192},
                                 {"p > n, complex", 20, 24, false, 8},
                                 {"p > n, real", 20, 24, true, 18}};
constexpr Eigen::Index group_size = 3;

/** @brief A design, a response and the group of every column. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Eigen::VectorXi groups;
};

/** @brief Groups of three correlated columns, each with a scale and a mean of its own, and a response with a mean. All
 *  columns of the first group and one of the second and of the third are active, beside noise of the size @p noise. */
Data drawn_data(const DataSet& set, double noise = 1.0) {
    std::mt19937_64 gen(set.seed);
    rnd::Normal normal;
    const auto draw = [&] {
        return set.real ? ct::Scalar(normal(gen), 0.0) : fx::draw_complex(normal, gen, std::sqrt(0.5));
    };
    const ct::Scalar turn = set.real ? ct::Scalar(-1.0, 0.0) : ct::Scalar(0.6, 0.8);

    Data d{ct::MatrixXcd(set.n, set.p), ct::VectorXcd(set.n), Eigen::VectorXi(set.p)};
    for (Eigen::Index j = 0; j < set.p; ++j) { d.groups(j) = static_cast<int>(j / group_size); }
    for (Eigen::Index i = 0; i < set.n; ++i) {
        ct::Scalar shared = 0.0;
        d.y(i) = 2.0 * turn + noise * draw();
        for (Eigen::Index j = 0; j < set.p; ++j) {
            if (j % group_size == 0) { shared = draw(); }
            const ct::Scalar entry = shared + 0.6 * draw();
            if (j <= group_size || j == 2 * group_size) { d.y(i) += (j % 2 == 0 ? 1.0 : turn) * entry; }
            d.X(i, j) = static_cast<double>(1 + j % 3) * (entry + (1.0 + static_cast<double>(j % 4)) * turn);
        }
    }
    return d;
}

using Rows = std::vector<Eigen::Index>;

/** @brief The rows of @p d that @p rows names. */
Data rows_of(const Data& d, const Rows& rows) {
    const auto n = static_cast<Eigen::Index>(rows.size());
    Data part{ct::MatrixXcd(n, d.X.cols()), ct::VectorXcd(n), d.groups};
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Index row = rows[static_cast<std::size_t>(i)];
        part.y(i) = d.y(row);
        for (Eigen::Index j = 0; j < d.X.cols(); ++j) { part.X(i, j) = d.X(row, j); }
    }
    return part;
}

/** @brief The means over the rows, 0 without an intercept, and the root sums of squares around them. */
struct Moments {
    std::vector<ct::Scalar> means;
    std::vector<double> norms;
    ct::Scalar y_mean = 0.0;
    double y_norm = 0.0;
};

Moments moments_of(const Data& d, bool intercept) {
    const Eigen::Index n = d.X.rows();
    const auto moments = [n, intercept](const auto& entry) {
        ct::Scalar sum = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) { sum += entry(i); }
        const ct::Scalar mean = intercept ? sum / static_cast<double>(n) : ct::Scalar(0.0, 0.0);
        double squares = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) { squares += std::norm(entry(i) - mean); }
        return std::pair{mean, std::sqrt(squares)};
    };
    Moments all;
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        const auto [mean, norm] = moments([&d, j](Eigen::Index i) { return d.X(i, j); });
        all.means.push_back(mean);
        all.norms.push_back(norm);
    }
    std::tie(all.y_mean, all.y_norm) = moments([&d](Eigen::Index i) { return d.y(i); });
    return all;
}

/** @brief The largest modulus of x_j^H y over the columns, centered with an intercept and scaled to norm 1. */
double largest_correlation(const Data& d, bool intercept) {
    const Moments m = moments_of(d, intercept);
    double largest = 0.0;
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        const auto c = static_cast<std::size_t>(j);
        ct::Scalar sum = 0.0;
        for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
            sum += std::conj(d.X(i, j) - m.means[c]) * (d.y(i) - m.y_mean);
        }
        largest = std::max(largest, std::abs(sum) / m.norms[c]);
    }
    return largest;
}

// ------------------------------------------------------------------------------------------------
// The stationarity conditions of the single fits
// ------------------------------------------------------------------------------------------------

/** @brief The correlations x_j^H r of the columns of norm 1 with the residual of a fit, the coefficients in the same
 *  unit, and the sum of the residuals. */
struct Residuals {
    std::vector<ct::Scalar> correlations, coefficients;
    ct::Scalar sum = 0.0;
};

Residuals residuals_of(const Data& d, const Moments& m, const ct::VectorXcd& coef, ct::Scalar constant) {
    Residuals r;
    std::vector<ct::Scalar> rest;
    for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
        ct::Scalar fitted = constant;
        for (Eigen::Index j = 0; j < d.X.cols(); ++j) { fitted += d.X(i, j) * coef(j); }
        rest.push_back(d.y(i) - fitted);
        r.sum += rest.back();
    }
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        const auto c = static_cast<std::size_t>(j);
        ct::Scalar sum = 0.0;
        for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
            sum += std::conj(d.X(i, j) - m.means[c]) * rest[static_cast<std::size_t>(i)];
        }
        r.correlations.push_back(sum / m.norms[c]);
        r.coefficients.push_back(coef(j) * m.norms[c]);
    }
    return r;
}

/** @brief How far a coordinate is from its condition: a gradient of lambda_1 along the phase of a coefficient, and one
 *  of at most lambda_1 where the coefficient is zero. */
double violation(ct::Scalar gradient, ct::Scalar coefficient, double lambda1) {
    const double size = std::abs(coefficient);
    if (size > 0.0) { return std::abs(gradient - lambda1 * coefficient / size); }
    return std::max(0.0, std::abs(gradient) - lambda1);
}

/** @brief The violations of a path of the elastic net, summed over all coordinates and values of lambda, so that a NaN
 *  stays visible, over the norm of the response. The criterion is 1/2 |y - X b|^2 + n lambda alpha |s b|_1 + n lambda
 *  (1 - alpha) / (2 sd(y)) |s b|^2 with the deviations s of the columns, or s = 1 where they are not standardized. */
double violations_of(const Data& d, double alpha, bool standardize, bool intercept) {
    const Moments m = moments_of(d, intercept);
    const auto n = static_cast<double>(d.X.rows());
    const double largest = largest_correlation(d, intercept) / std::sqrt(n);
    ct::VectorXd grid(3);
    grid << 0.7 * largest, 0.3 * largest, 0.05 * largest;
    ms::ElasticNet fit;
    fit.fit(d.X, d.y, grid, alpha, standardize, intercept, /*max_iter=*/1000000, /*tol=*/1e-12);
    EXPECT_TRUE(fit.get_converged());

    double total = 0.0;
    for (Eigen::Index l = 0; l < grid.size(); ++l) {
        const Residuals r = residuals_of(d, m, fit.get_coef().col(l), fit.get_intercepts()(l));
        total += intercept ? std::abs(r.sum) : std::abs(fit.get_intercepts()(l));
        const double ridge = grid(l) * (1.0 - alpha) / (m.y_norm / std::sqrt(n));
        for (std::size_t j = 0; j < r.correlations.size(); ++j) {
            // In units of the penalized coefficient s b, and s is the norm over sqrt(n)
            const double s = standardize ? 1.0 : m.norms[j] / std::sqrt(n);
            const ct::Scalar gradient = s * r.correlations[j] / std::sqrt(n);
            const ct::Scalar coefficient = r.coefficients[j] / std::sqrt(n) / s;
            total += std::sqrt(n) * violation(gradient - ridge * coefficient, coefficient, alpha * grid(l));
        }
    }
    return total / m.y_norm;
}

/** @brief The violations of a path of the informed elastic net, as above. The criterion on centered columns of norm 1
 *  is 1/2 |y - X b|^2 + lambda_1 |b|_1 + lambda_2 / 2 times the sum over the groups of |sum of b|^2 over their size. */
double violations_of(const Data& d, double lambda2) {
    const Moments m = moments_of(d, true);
    const double largest = largest_correlation(d, true);
    ct::VectorXd grid(3);
    grid << 0.7 * largest, 0.3 * largest, 0.05 * largest;
    ms::InformedElasticNet fit;
    fit.fit(d.X, d.y, lambda2, d.groups, grid, /*max_iter=*/1000000, /*tol=*/1e-12);
    EXPECT_TRUE(fit.get_converged());

    double total = 0.0;
    for (Eigen::Index l = 0; l < grid.size(); ++l) {
        const Residuals r = residuals_of(d, m, fit.get_coef().col(l), fit.get_intercepts()(l));
        total += std::abs(r.sum);
        for (std::size_t j = 0; j < r.correlations.size(); ++j) {
            ct::Scalar sum = 0.0;
            double size = 0.0;
            for (std::size_t k = 0; k < r.coefficients.size(); ++k) {
                if (d.groups(static_cast<Eigen::Index>(k)) != d.groups(static_cast<Eigen::Index>(j))) { continue; }
                sum += r.coefficients[k];
                size += 1.0;
            }
            total += violation(r.correlations[j] - lambda2 * sum / size, r.coefficients[j], grid(l));
        }
    }
    return total / m.y_norm;
}

// ------------------------------------------------------------------------------------------------
// The cross-validation by its definition
// ------------------------------------------------------------------------------------------------

/** @brief The mean squared modulus of the residual on @p test for the coefficients @p coef. The intercept is the one
 *  that belongs to them on @p train, or 0. */
double error_on(const Data& test, const Data& train, const ct::VectorXcd& coef, bool intercept) {
    const Moments m = moments_of(train, intercept);
    double squares = 0.0;
    for (Eigen::Index i = 0; i < test.X.rows(); ++i) {
        ct::Scalar rest = test.y(i) - m.y_mean;
        for (Eigen::Index j = 0; j < test.X.cols(); ++j) {
            rest -= (test.X(i, j) - m.means[static_cast<std::size_t>(j)]) * coef(j);
        }
        squares += std::norm(rest);
    }
    return squares / static_cast<double>(test.X.rows());
}

/** @brief The number of points of a path. It ends at a point with more than @p cap nonzero coefficients (a negative
 *  cap is none), and from the second point on also where the explained share of the variation exceeds 0.999 or grows
 *  by less than 1e-5 of itself. */
Eigen::Index points_until_the_end(const Data& d, const ct::MatrixXcd& path, Eigen::Index cap, bool intercept) {
    const double nothing_fitted = error_on(d, d, ct::VectorXcd::Zero(path.rows()), intercept);
    double before = 0.0;
    for (Eigen::Index l = 0; l < path.cols(); ++l) {
        const double share = 1.0 - error_on(d, d, path.col(l), intercept) / nothing_fitted;
        Eigen::Index nonzero = 0;
        for (Eigen::Index j = 0; j < path.rows(); ++j) { nonzero += std::abs(path(j, l)) > 0.0 ? 1 : 0; }
        const bool saturated = l > 0 && (share > 0.999 || share - before < 1e-5 * share);
        if (saturated || (cap >= 0 && nonzero > cap)) { return l + 1; }
        before = share;
    }
    return path.cols();
}

/** @brief The training and the test rows of every fold: the rows in a seeded order, dealt out in turn. */
struct Fold {
    Data train, test;
};

std::vector<Fold> folds_of(const Data& d, int n_folds, unsigned seed) {
    Rows order(static_cast<std::size_t>(d.X.rows()));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    std::mt19937 gen(seed);
    rnd::shuffle(order.begin(), order.end(), gen);
    std::vector<Fold> folds;
    for (int f = 0; f < n_folds; ++f) {
        Rows train, test;
        for (std::size_t i = 0; i < order.size(); ++i) {
            (static_cast<int>(i) % n_folds == f ? test : train).push_back(order[i]);
        }
        folds.push_back({rows_of(d, train), rows_of(d, test)});
    }
    return folds;
}

/** @brief An error averaged over the folds, and the standard error of that mean. */
struct FoldMean {
    double mean = 0.0, error = 0.0;
};

FoldMean mean_over(const std::vector<double>& folds) {
    const auto count = static_cast<double>(folds.size());
    FoldMean of;
    for (const double value : folds) { of.mean += value / count; }
    double squares = 0.0;
    for (const double value : folds) { squares += (value - of.mean) * (value - of.mean); }
    of.error = std::sqrt(squares / (count - 1.0) / count);
    return of;
}

/** @brief A curve over a grid of lambda and its two picks: the value of the smallest error, and the largest value whose
 *  error is at most one standard error above it. */
struct Curve {
    ct::VectorXd grid;
    std::vector<FoldMean> errors;
    Eigen::Index min = 0, one_se = 0;

    /** @brief The error at @p k. */
    [[nodiscard]] double at(Eigen::Index k) const { return errors[static_cast<std::size_t>(k)].mean; }

    /** @brief The largest error that counts as one standard error away. */
    [[nodiscard]] double band() const { return at(min) + errors[static_cast<std::size_t>(min)].error; }

    void pick() {
        for (Eigen::Index k = 0; k < grid.size(); ++k) { min = at(k) < at(min) ? k : min; }
        one_se = min;
        for (Eigen::Index k = 0; k < grid.size(); ++k) {
            if (at(k) <= band() && grid(k) > grid(one_se)) { one_se = k; }
        }
    }

    /** @brief How close the picks are to other ones: the smallest distance of an error from the band and from the
     *  smallest error, relative to it. */
    [[nodiscard]] double margin() const {
        double closest = std::numeric_limits<double>::max();
        for (Eigen::Index k = 0; k < grid.size(); ++k) {
            closest = std::min(closest, std::abs(at(k) - band()));
            if (k != min) { closest = std::min(closest, at(k) - at(min)); }
        }
        return closest / at(min);
    }
};

/** @brief @p size values from @p first to @p last, evenly in the logarithm. */
ct::VectorXd log_grid(double first, double last, Eigen::Index size) {
    ct::VectorXd grid(size);
    for (Eigen::Index k = 0; k < size; ++k) {
        grid(k) = first * std::pow(last / first, static_cast<double>(k) / static_cast<double>(size - 1));
    }
    return grid;
}

/** @brief How far a class is from the definition: relative distances, and counts of integers that differ. */
struct Distance {
    double grid = 0.0, error = 0.0, band = 0.0;
    int lengths = 0, picks = 0;
    int cut_short = 0;    ///< paths that end before the last value of their grid, by the definition
    double margin = 0.0;  ///< of the picks, by the definition
    bool two_picks = false;  ///< the smallest error and the one-standard-error rule name two values

    /** @brief Adds the distance of the picks and of the curve that a class reports. */
    template <class CV>
    void add(const Curve& expected, const CV& cv) {
        margin = expected.margin();
        two_picks = expected.min != expected.one_se;
        lengths += cv.get_lambdas().size() != expected.grid.size() ? 1 : 0;
        lengths += cv.get_cv_mse().size() != expected.grid.size() ? 1 : 0;
        lengths += cv.get_cv_sem().size() != expected.grid.size() ? 1 : 0;
        if (lengths > 0) { return; }
        for (Eigen::Index k = 0; k < expected.grid.size(); ++k) {
            const FoldMean& e = expected.errors[static_cast<std::size_t>(k)];
            grid += std::abs(cv.get_lambdas()(k) / expected.grid(k) - 1.0);
            error += std::abs(cv.get_cv_mse()(k) / e.mean - 1.0);
            band += std::abs(cv.get_cv_sem()(k) / e.error - 1.0);
        }
        picks += cv.get_index_min() != expected.min ? 1 : 0;
        picks += cv.get_index_1se() != expected.one_se ? 1 : 0;
        picks += cv.get_cv_min() != cv.get_lambdas()(expected.min) ? 1 : 0;
        picks += cv.get_cv_1se() != cv.get_lambdas()(expected.one_se) ? 1 : 0;
    }
};

constexpr int sweeps = 1000000;
constexpr double fine = 1e-9;  ///< tolerance of the coordinate descent, for the class and for the single fits

/** @brief The settings of a cross-validation of the elastic net. */
struct Settings {
    double alpha;
    int n_folds;
    Eigen::Index n_lambda;
    double ratio;  ///< a negative one stands for 1e-2 with n < p and for 1e-4 else
    unsigned seed;
    bool intercept;
};

/** @brief The curve of the elastic net by its definition. The grid starts at the largest correlation over
 *  max(alpha, 1e-3) and ends where the path on all rows ends. */
Curve curve_of(const Data& d, const Settings& s) {
    const double root = std::sqrt(static_cast<double>(d.X.rows()));
    const double first = largest_correlation(d, s.intercept) / root / std::max(s.alpha, 1e-3);
    const double ratio = s.ratio > 0.0 ? s.ratio : (d.X.rows() < d.X.cols() ? 1e-2 : 1e-4);
    const auto path_on = [&s](const Data& rows, const ct::VectorXd& grid) -> ct::MatrixXcd {
        ms::ElasticNet fit;
        fit.fit(rows.X, rows.y, grid, s.alpha, /*standardize=*/true, s.intercept, sweeps, fine);
        return fit.get_coef();
    };
    Curve curve;
    curve.grid = log_grid(first, ratio * first, s.n_lambda);
    curve.grid.conservativeResize(points_until_the_end(d, path_on(d, curve.grid), /*cap=*/-1, s.intercept));

    std::vector<std::vector<double>> by_fold(static_cast<std::size_t>(curve.grid.size()));
    for (const Fold& fold : folds_of(d, s.n_folds, s.seed)) {
        const ct::MatrixXcd path = path_on(fold.train, curve.grid);
        for (Eigen::Index k = 0; k < path.cols(); ++k) {
            by_fold[static_cast<std::size_t>(k)].push_back(error_on(fold.test, fold.train, path.col(k), s.intercept));
        }
    }
    for (const std::vector<double>& folds : by_fold) { curve.errors.push_back(mean_over(folds)); }
    curve.pick();
    return curve;
}

/** @brief The distance of ElasticNetCV from the definition. */
Distance distance_of_the_elastic_net(const Data& d, const Settings& s) {
    ms::ElasticNetCV cv;
    cv.fit(d.X, d.y, s.alpha, s.n_folds, s.n_lambda, s.ratio, s.seed, /*standardize=*/true, s.intercept, sweeps, fine);
    const Curve curve = curve_of(d, s);
    Distance distance;
    distance.add(curve, cv);
    distance.cut_short = curve.grid.size() < s.n_lambda ? 1 : 0;
    return distance;
}

/** @brief The settings of a cross-validation of the informed elastic net. */
struct InformedSettings {
    int n_folds;
    Eigen::Index n_lambda2, n_lambda1;
    double lambda2_ratio, lambda1_ratio;
    unsigned seed;
    double cap_ratio;  ///< support cap over the rows of the smallest training fold, none for a value <= 0
};

/** @brief The distance of InformedElasticNetCV from the definition. For each lambda_2 the path in lambda_1 ends where
 *  it ends on all rows, the errors behind that point repeat its error, and the smallest error of the path counts. */
Distance distance_of_the_informed_elastic_net(const Data& d, const InformedSettings& s) {
    ms::InformedElasticNetCV cv;
    cv.fit(d.X, d.y, d.groups, s.n_folds, s.n_lambda2, s.lambda2_ratio, s.n_lambda1, s.lambda1_ratio, s.seed, sweeps,
           fine, s.cap_ratio);

    const double largest = largest_correlation(d, true);
    const std::vector<Fold> folds = folds_of(d, s.n_folds, s.seed);
    Eigen::Index smallest_fold = d.X.rows();
    for (const Fold& fold : folds) { smallest_fold = std::min(smallest_fold, fold.train.X.rows()); }
    const Eigen::Index cap =
        s.cap_ratio > 0.0 ? static_cast<Eigen::Index>(s.cap_ratio * static_cast<double>(smallest_fold)) : -1;

    Curve curve;
    curve.grid = log_grid(largest / s.lambda2_ratio, largest, s.n_lambda2);
    const ct::VectorXd lambda1s =
        log_grid(largest, (s.lambda1_ratio > 0.0 ? s.lambda1_ratio : 1e-2) * largest, s.n_lambda1);
    Distance distance;
    distance.lengths += cv.get_lambda1s().size() != s.n_lambda1 ? 1 : 0;
    distance.lengths += cv.get_path_lengths().size() != s.n_lambda2 ? 1 : 0;
    distance.lengths += cv.get_cv_mse_full().rows() != s.n_lambda2 ? 1 : 0;
    distance.lengths += cv.get_cv_mse_full().cols() != s.n_lambda1 ? 1 : 0;
    if (distance.lengths > 0) { return distance; }
    for (Eigen::Index l = 0; l < s.n_lambda1; ++l) {
        distance.grid += std::abs(cv.get_lambda1s()(l) / lambda1s(l) - 1.0);
    }

    std::vector<Eigen::Index> at_end;  // the lambda_2 whose best lambda_1 is the last point of its path
    for (Eigen::Index k = 0; k < s.n_lambda2; ++k) {
        const auto path_on = [&](const Data& rows) -> ct::MatrixXcd {
            ms::InformedElasticNet fit;
            fit.fit(rows.X, rows.y, curve.grid(k), d.groups, lambda1s, sweeps, fine);
            return fit.get_coef();
        };
        const Eigen::Index length = points_until_the_end(d, path_on(d), cap, true);
        distance.lengths += cv.get_path_lengths()(k) != length ? 1 : 0;
        distance.cut_short += length < s.n_lambda1 ? 1 : 0;

        std::vector<std::vector<double>> by_fold(static_cast<std::size_t>(length));
        for (const Fold& fold : folds) {
            const ct::MatrixXcd path = path_on(fold.train);
            for (Eigen::Index l = 0; l < length; ++l) {
                by_fold[static_cast<std::size_t>(l)].push_back(error_on(fold.test, fold.train, path.col(l), true));
            }
        }
        FoldMean best;
        Eigen::Index at = 0;
        for (Eigen::Index l = 0; l < s.n_lambda1; ++l) {
            const FoldMean here = mean_over(by_fold[static_cast<std::size_t>(std::min(l, length - 1))]);
            distance.error += std::abs(cv.get_cv_mse_full()(k, l) / here.mean - 1.0);
            if (l == 0 || here.mean < best.mean) { best = here; at = l; }
        }
        curve.errors.push_back(best);
        distance.picks += cv.get_lambda1_profile()(k) != cv.get_lambda1s()(at) ? 1 : 0;
        if (at == length - 1) { at_end.push_back(k); }
    }
    curve.pick();
    distance.add(curve, cv);

    const auto ends = [&at_end](Eigen::Index k) { return std::count(at_end.begin(), at_end.end(), k) > 0; };
    distance.picks += cv.get_diagnostics().num_profile_at_edge != static_cast<Eigen::Index>(at_end.size()) ? 1 : 0;
    distance.picks += cv.get_diagnostics(/*one_se=*/true).profile_at_edge != ends(curve.one_se) ? 1 : 0;
    distance.picks += cv.get_diagnostics(/*one_se=*/false).profile_at_edge != ends(curve.min) ? 1 : 0;
    return distance;
}

/** @brief The ridge penalty of the rule CV_1SE_CCD with and without an intercept, a mixed penalty and the lasso. */
constexpr Settings elastic_net_settings[] = {{0.0, 6, 25, 1e-5, 5, true},
                                             {0.0, 7, 25, 1e-5, 6, false},
                                             {0.5, 6, 20, 1e-3, 7, true},
                                             {1.0, 3, 20, -1.0, 8, true}};

/** @brief A support cap that ends some of the paths, and none. */
constexpr InformedSettings informed_settings[] = {{6, 8, 10, 1e4, -1.0, 5, 0.4}, {3, 6, 9, 1e3, 0.02, 6, 0.0}};

// Deep grids for a response that is almost explained: the deviance rules end the paths before the last value
constexpr double quiet = 0.03;
constexpr Settings deep_elastic_net{0.0, 4, 20, 1e-6, 5, true};
constexpr InformedSettings deep_informed{4, 4, 7, 1e4, 3e-3, 5, 0.0};

}  // namespace

/** @brief The elastic net meets the stationarity conditions of its criterion, the one for the intercept included. */
TEST(CrossValidationByDefinition, TheElasticNetIsStationary) {
    for (const DataSet& set : data_sets) {
        const Data d = drawn_data(set);
        for (const double alpha : {0.0, 0.5, 1.0}) {
            for (const bool standardize : {true, false}) {
                for (const bool intercept : {true, false}) {
                    EXPECT_LT(violations_of(d, alpha, standardize, intercept), 1e-7)
                        << set.name << ", alpha " << alpha << ", standardize " << standardize << ", intercept "
                        << intercept;
                }
            }
        }
    }
}

/** @brief The informed elastic net meets the stationarity conditions of its criterion on centered columns of norm 1. */
TEST(CrossValidationByDefinition, TheInformedElasticNetIsStationary) {
    for (const DataSet& set : data_sets) {
        const Data d = drawn_data(set);
        for (const double lambda2 : {0.0, 0.7, 30.0}) {
            EXPECT_LT(violations_of(d, lambda2), 1e-7) << set.name << ", lambda2 " << lambda2;
        }
    }
}

/** @brief Expects a class at its definition, on data where no other pick is close. */
void expect_the_definition(const Distance& distance) {
    EXPECT_GT(distance.margin, 1e-3) << "another pick is close on these data";
    EXPECT_EQ(distance.lengths, 0);
    EXPECT_LT(distance.grid, 1e-10);
    EXPECT_LT(distance.error, 1e-4);
    EXPECT_LT(distance.band, 1e-4);
    EXPECT_EQ(distance.picks, 0);
}

/** @brief ElasticNetCV reports the grid of the path on all rows, the mean of the held-out errors over the folds with
 *  its standard error, the value of the smallest error, and the largest value within one standard error of it. */
TEST(CrossValidationByDefinition, TheCurveAndThePicksOfTheElasticNet) {
    for (const DataSet& set : data_sets) {
        const Data d = drawn_data(set);
        for (const Settings& settings : elastic_net_settings) {
            SCOPED_TRACE(::testing::Message() << set.name << ", alpha " << settings.alpha << ", " << settings.n_folds
                                              << " folds, intercept " << settings.intercept);
            const Distance distance = distance_of_the_elastic_net(d, settings);
            EXPECT_TRUE(distance.two_picks) << "the two picks have to differ on these data";
            expect_the_definition(distance);
        }
    }
}

/** @brief InformedElasticNetCV reports the surface of the held-out errors over both grids, the best lambda_1 for each
 *  lambda_2, the curve that this leaves with its standard error, and the two picks on it. */
TEST(CrossValidationByDefinition, TheSurfaceAndThePicksOfTheInformedElasticNet) {
    for (const DataSet& set : data_sets) {
        const Data d = drawn_data(set);
        for (const InformedSettings& settings : informed_settings) {
            SCOPED_TRACE(::testing::Message() << set.name << ", " << settings.n_folds << " folds, support cap ratio "
                                              << settings.cap_ratio);
            const Distance distance = distance_of_the_informed_elastic_net(d, settings);
            EXPECT_TRUE(distance.two_picks) << "the two picks have to differ on these data";
            expect_the_definition(distance);
        }
    }
}

/** @brief Where the response is almost explained, the path on all rows ends early, and the folds follow it: the grid of
 *  ElasticNetCV loses its last values, and InformedElasticNetCV repeats the error of the last point. */
TEST(CrossValidationByDefinition, TheDevianceRulesEndThePathsOfAQuietResponse) {
    for (const DataSet& set : data_sets) {
        SCOPED_TRACE(set.name);
        const Data d = drawn_data(set, quiet);
        for (const Distance& distance : {distance_of_the_elastic_net(d, deep_elastic_net),
                                         distance_of_the_informed_elastic_net(d, deep_informed)}) {
            EXPECT_GT(distance.cut_short, 0) << "a path has to end early on these data";
            expect_the_definition(distance);
        }
    }
}

}  // namespace ctrex::test::ml_methods
