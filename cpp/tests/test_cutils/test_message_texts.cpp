// The texts of the utilities, the metrics and the ML methods: the owner first, then "<name> must be
// <relation>", then "Got: <value>" with the value as number() writes it. One text per condition.

#include <gtest/gtest.h>

#include <exception>
#include <limits>
#include <string>

#include <Eigen/Dense>

#include <cmetrics/metrics.hpp>
#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cml_methods/svd/svd.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/datageneration/utils_noisegen.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace hac = ctrex::ml_methods::clustering::hierarchical::agglomerative;
namespace ms = ctrex::ml_methods::model_selection;
namespace noisegen = ctrex::utils::datageneration::noisegen;
namespace rnd = ctrex::utils::random;

namespace ctrex::test::utils {

namespace {

/** @brief Returns the text of the exception that @p call throws, or a note that it threw none. */
template <class Call>
std::string text_of(Call&& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "(no exception)";
}

/** @brief Returns an n x p complex matrix of seeded draws. */
ct::MatrixXcd draw(Eigen::Index n, Eigen::Index p, int seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, n, p, seed);
    return M;
}

}  // namespace


/** @brief A refused real number shows every digit that tells it from the bound, and NaN reads "NaN". */
TEST(MessageTexts, ARealNumberIsWrittenByNumber) {
    EXPECT_EQ(text_of([] { (void)noisegen::snr_linear_to_db(-1e-9); }),
              "snr_linear_to_db: snr must be > 0. Got: -1e-09");
    EXPECT_EQ(text_of([] { (void)noisegen::snr_linear_to_db(std::numeric_limits<double>::quiet_NaN()); }),
              "snr_linear_to_db: snr must be > 0. Got: NaN");
    EXPECT_EQ(text_of([] { rnd::UniformReal bounds(2.0, 1.0000001); }),
              "UniformReal: the bounds must be finite with a <= b. Got: a = 2, b = 1.0000001");

    const ct::MatrixXcd X = draw(20, 5, 3);
    const ct::VectorXcd y = draw(20, 1, 4).col(0);
    EXPECT_EQ(text_of([&] { (void)ctrex::ml_methods::ridge::Ridge::solve(X, y, -0.5); }),
              "Ridge: solve(): lambda must be >= 0. Got: -0.5");
    ms::ElasticNetCV enet_cv;
    EXPECT_EQ(text_of([&] { enet_cv.fit(X, y, /*alpha=*/1.5); }), "ElasticNet: alpha must be in [0, 1]. Got: 1.5");
}


/** @brief Sizes that do not fit name both sides, in the same sentence wherever the condition occurs. */
TEST(MessageTexts, OneTextPerCondition) {
    const ct::MatrixXcd X = draw(20, 5, 3);
    const ct::VectorXcd y_short = draw(19, 1, 4).col(0);
    const std::string rows = "y must have one entry per row of X. Got: 19 entries and 20 rows.";

    ms::ElasticNetCV enet_cv;
    EXPECT_EQ(text_of([&] { enet_cv.fit(X, y_short); }), "ElasticNetCV: fit(): " + rows);
    EXPECT_EQ(text_of([&] { (void)ctrex::ml_methods::ridge::Ridge::solve(X, y_short, 1.0); }),
              "Ridge: solve(): " + rows);

    const ct::VectorXcd y = draw(20, 1, 4).col(0);
    EXPECT_EQ(text_of([&] { enet_cv.fit(X, y, 0.0, /*n_folds=*/1); }),
              "ElasticNetCV: fit(): n_folds must be >= 2. Got: 1");
    EXPECT_EQ(text_of([&] { enet_cv.fit(X, y, 0.0, /*n_folds=*/25); }),
              "ElasticNetCV: fit(): n_folds must be <= n, the number of rows of X. Got: n_folds = 25, n = 20");

    const ct::VectorXcd three = draw(3, 1, 5).col(0);
    const ct::VectorXcd four = draw(4, 1, 6).col(0);
    EXPECT_EQ(text_of([&] { (void)ctrex::metrics::fdp_dense(three, four); }),
              "fdp_dense: beta_hat and beta must have the same size. Got: 3 and 4.");
    EXPECT_EQ(text_of([&] { (void)ctrex::metrics::tpp_dense(three, four); }),
              "tpp_dense: beta_hat and beta must have the same size. Got: 3 and 4.");
}


/** @brief A fit without a sweep is refused by every class with an iteration limit, in the same sentence. */
TEST(MessageTexts, AFitWithoutASweepIsRefused) {
    const ct::MatrixXcd X = draw(20, 4, 3);
    const ct::VectorXcd y = draw(20, 1, 4).col(0);
    const Eigen::VectorXi groups{{0, 0, 1, 1}};
    const ct::VectorXd grid{{1.0, 0.1}};
    for (const int max_iter : {0, -3}) {
        const std::string rule = "max_iter must be >= 1. Got: " + std::to_string(max_iter);
        ms::ElasticNet enet;
        EXPECT_EQ(text_of([&] { enet.fit(X, y, 1.0, 20, -1.0, true, true, max_iter); }), "ElasticNet: " + rule);
        EXPECT_EQ(text_of([&] { enet.fit(X, y, grid, 1.0, true, true, max_iter); }), "ElasticNet: " + rule);
        ms::ElasticNetCV enet_cv;
        EXPECT_EQ(text_of([&] { enet_cv.fit(X, y, 0.0, 5, 20, -1.0, 0, true, true, max_iter); }),
                  "ElasticNetCV: fit(): " + rule);
        ms::InformedElasticNet ienet;
        EXPECT_EQ(text_of([&] { ienet.fit(X, y, 0.5, groups, grid, max_iter); }), "InformedElasticNet: " + rule);
        ms::InformedElasticNetCV ienet_cv;
        EXPECT_EQ(text_of([&] { ienet_cv.fit(X, y, groups, 5, 10, 1e4, 10, -1.0, 0, max_iter); }),
                  "InformedElasticNetCV: fit(): " + rule);
    }
}


/** @brief A getter before fit() names the class and itself. */
TEST(MessageTexts, AGetterBeforeFitNamesItself) {
    ms::ElasticNetCV enet_cv;
    EXPECT_EQ(text_of([&] { (void)enet_cv.get_cv_min(); }), "ElasticNetCV: get_cv_min() called before fit().");
    EXPECT_EQ(text_of([&] { (void)enet_cv.get_cv_1se(); }), "ElasticNetCV: get_cv_1se() called before fit().");
    ms::InformedElasticNetCV ienet_cv;
    EXPECT_EQ(text_of([&] { (void)ienet_cv.get_lambda1_at_1se(); }),
              "InformedElasticNetCV: get_lambda1_at_1se() called before fit().");
}


/** @brief A shape that a function refuses is named with the shape it got. */
TEST(MessageTexts, AShapeIsNamedWithWhatWasGot) {
    EXPECT_EQ(text_of([] { (void)hac::agglomerative_cluster(ct::MatrixXd::Zero(3, 2), hac::LinkageMethod::SINGLE); }),
              "agglomerative_cluster: the distance matrix must be square. Got: 3 x 2.");
    EXPECT_EQ(text_of([] { (void)hac::agglomerative_cluster(ct::MatrixXd::Zero(1, 1), hac::LinkageMethod::SINGLE); }),
              "agglomerative_cluster: the number of objects must be >= 2. Got: 1");
    EXPECT_EQ(text_of([] {
                  (void)hac::agglomerative_cluster(ct::MatrixXd::Zero(3, 3), hac::LinkageMethod::SINGLE, -0.5);
              }),
              "agglomerative_cluster: tie_tolerance must be >= 0 and finite. Got: -0.5");
    EXPECT_EQ(text_of([] { (void)hac::cut_tree_by_height({}, 1, 0.5, -0.5); }),
              "cut_tree_by_height: tie_tolerance must be >= 0 and finite. Got: -0.5");
    EXPECT_EQ(text_of([] {
                  ct::MatrixXd huge = ct::MatrixXd::Constant(3, 3, 1e308);
                  huge.diagonal().setZero();
                  (void)hac::agglomerative_cluster(huge, hac::LinkageMethod::AVERAGE);
              }),
              "agglomerative_cluster: no distance below DBL_MAX is left between two clusters, as after an overflow "
              "of a linkage update. Scale the distances down.");
    EXPECT_EQ(text_of([] { (void)ctrex::ml_methods::svd::SVD::compute(ct::MatrixXcd(0, 3)); }),
              "SVD: X must have at least one row and one column. Got: 0 x 3.");
    EXPECT_EQ(text_of([] { (void)ctrex::ml_methods::stats::complex_covariance(draw(1, 3, 7)); }),
              "complex_covariance: the number of rows of X must be >= 2. Got: 1");
    EXPECT_EQ(text_of([] { (void)ctrex::ml_methods::stats::complex_corr(ct::MatrixXcd::Zero(2, 3)); }),
              "complex_corr: cov must be square. Got: 2 x 3.");
}

}  // namespace ctrex::test::utils
