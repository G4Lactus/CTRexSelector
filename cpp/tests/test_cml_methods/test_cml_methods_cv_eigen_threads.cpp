// The numbers of the cross-validation classes depend neither on Eigen's thread count nor on the thread
// budget of the library: a fit runs its products, and the fits inside it, at one Eigen thread. Live in a
// build without BLAS, where Eigen runs its own products. After the reference's
// test_ml_methods_model_selection.cpp (TheCvErrorsAreTheSameForEveryBudget).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>

#include <Eigen/Dense>

#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cml_methods/model_selection/ridge_cv.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/eigen_threads.hpp"

namespace ct = ctrex::cutils::types;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace ms = ctrex::cml_methods::model_selection;

namespace ctrex::test::ml_methods {

namespace {

/** @brief The numbers of the three fits of one run. */
struct CvNumbers {
    ct::VectorXd ridge, elastic_net, informed_elastic_net;
};

/** @brief True when two vectors hold the same bits. */
bool same_bits(const ct::VectorXd& a, const ct::VectorXd& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), static_cast<std::size_t>(a.size()) * sizeof(double)) == 0;
}

} // namespace

/** @brief The CV errors of the ridge, of the elastic net and of the informed elastic net are the same bits
 *  under one and under two Eigen threads, and under a budget of the library of two. At this size and with
 *  these grids each of them differed in its last bits when a fit ran its products on Eigen's own thread
 *  count, or when a fit inside the cross-validation took the budget of the library. */
TEST(CVEigenThreads, TheCvNumbersAreTheSameForEveryEigenThreadCount) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }

    const Eigen::Index n = 200;
    const Eigen::Index p = 200;
    ct::MatrixXcd X(n, p), noise(n, 1);
    dg::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 51);
    dg::generate_dummies(noise, static_cast<std::size_t>(n), 1, 52);
    const ct::VectorXcd y = X.col(0) - X.col(5) + noise.col(0);
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) { groups(j) = static_cast<int>(j / 5); }

    const auto numbers_under = [&](int eigen_threads) {
        const fx::EigenThreads threads(eigen_threads);
        CvNumbers numbers;
        numbers.ridge = ms::lambda_cv(X, y, /*epsilon=*/1e-3, /*L=*/20, /*n_folds=*/5, /*seed=*/0).cv_errors;
        ms::ElasticNetCV elastic_net;
        elastic_net.fit(X, y, /*alpha=*/0.0, /*n_folds=*/5, /*n_lambda=*/20);
        numbers.elastic_net = elastic_net.get_cv_mse();
        ms::InformedElasticNetCV informed;
        informed.fit(X, y, groups, /*n_folds=*/5, /*n_lambda2=*/10, /*lambda2_ratio=*/1e4, /*n_lambda1=*/20);
        numbers.informed_elastic_net = informed.get_cv_mse();
        return numbers;
    };

    const CvNumbers one = numbers_under(1);
    const CvNumbers two = numbers_under(2);
    const int former = ctrex::cutils::openmp::set_num_threads(2);
    const CvNumbers library_budget_of_two = numbers_under(1);
    ctrex::cutils::openmp::set_num_threads(former);
    ASSERT_EQ(one.ridge.size(), 21);
    ASSERT_EQ(one.elastic_net.size(), 20);
    ASSERT_EQ(one.informed_elastic_net.size(), 10);
    EXPECT_TRUE(same_bits(one.ridge, two.ridge)) << "lambda_cv";
    EXPECT_TRUE(same_bits(one.elastic_net, two.elastic_net)) << "ElasticNetCV";
    EXPECT_TRUE(same_bits(one.informed_elastic_net, two.informed_elastic_net)) << "InformedElasticNetCV";
    EXPECT_TRUE(same_bits(one.ridge, library_budget_of_two.ridge)) << "lambda_cv, budget of the library";
    EXPECT_TRUE(same_bits(one.elastic_net, library_budget_of_two.elastic_net))
        << "ElasticNetCV, budget of the library";
    EXPECT_TRUE(same_bits(one.informed_elastic_net, library_budget_of_two.informed_elastic_net))
        << "InformedElasticNetCV, budget of the library";
}

} /* End of namespace ctrex::test::ml_methods */
