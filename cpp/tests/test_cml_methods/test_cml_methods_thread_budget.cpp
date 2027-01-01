// The thread budget of the classes for a single fit: ElasticNet, InformedElasticNet, Ridge, the SVD and the
// PCA. The budget is the one of the library by default and checked, a result follows the budget and not the
// thread count that Eigen holds for the process, and a budget changes no result beyond rounding.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <cml_methods/pca/pca.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cml_methods/svd/svd.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/eigen_threads.hpp"

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace ms = ctrex::ml_methods::model_selection;
namespace omp_utils = ctrex::utils::openmp;
using ctrex::ml_methods::pca::PCA;
using ctrex::ml_methods::ridge::Ridge;
using ctrex::ml_methods::svd::SVD;
using ctrex::ml_methods::svd::SVDMethod;

namespace ctrex::test::ml_methods {

namespace {

/** @brief A white complex design of n rows and p columns with a response of two active columns. */
struct Design {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    ct::VectorXi groups;
    Design(Eigen::Index n, Eigen::Index p) : X(n, p), y(n), groups(p) {
        ct::MatrixXcd noise(n, 1);
        dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 51);
        dummygen::generate_dummies(noise, static_cast<std::size_t>(n), 1, 52);
        y = X.col(0) - X.col(5) + noise.col(0);
        for (Eigen::Index j = 0; j < p; ++j) { groups(j) = static_cast<int>(j / 5); }
    }
};

/** @brief Returns the text of the std::invalid_argument that @p action throws, or a note that none came. */
template <typename Action>
std::string refusal_of(Action&& action) {
    try {
        action();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(no std::invalid_argument)";
}

/** @brief True when two matrices or vectors hold the same bits. */
template <typename Derived>
bool same_bits(const Eigen::PlainObjectBase<Derived>& A, const Eigen::PlainObjectBase<Derived>& B) {
    using Entry = typename Derived::Scalar;
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(Entry)) == 0;
}

/** @brief Returns the largest modulus of the difference of two matrices or vectors. */
template <typename Derived>
double largest_difference(const Eigen::PlainObjectBase<Derived>& A, const Eigen::PlainObjectBase<Derived>& B) {
    return (A - B).cwiseAbs().maxCoeff();
}

/** @brief The descending lambda1 grid of the informed elastic net in these tests. */
ct::VectorXd lambda1_grid() { return ct::VectorXd::LinSpaced(10, 1.0, 0.05); }

} // namespace

/** @brief A model takes the budget of the library at its construction, or the one of its constructor or its
 *  setter. A budget below 1 is refused under the name of the class, and the budget stays. */
TEST(MLThreadBudget, TheBudgetIsTheOneOfTheLibraryByDefaultAndChecked) {
    EXPECT_EQ(ms::ElasticNet().get_num_threads(), 1);
    EXPECT_EQ(ms::InformedElasticNet().get_num_threads(), 1);
    const int former = omp_utils::set_num_threads(3);
    EXPECT_EQ(ms::ElasticNet().get_num_threads(), 3);
    EXPECT_EQ(ms::InformedElasticNet().get_num_threads(), 3);
    EXPECT_EQ(omp_utils::set_num_threads(former), 3);

    ms::ElasticNet elastic_net(2);
    EXPECT_EQ(elastic_net.get_num_threads(), 2);
    elastic_net.set_num_threads(4);
    EXPECT_EQ(elastic_net.get_num_threads(), 4);
    EXPECT_EQ(refusal_of([&] { elastic_net.set_num_threads(0); }), "ElasticNet: n_threads must be >= 1. Got: 0");
    EXPECT_EQ(elastic_net.get_num_threads(), 4);
    EXPECT_EQ(refusal_of([] { ms::ElasticNet refused(0); }), "ElasticNet: n_threads must be >= 1. Got: 0");

    ms::InformedElasticNet informed(2);
    EXPECT_EQ(informed.get_num_threads(), 2);
    EXPECT_EQ(refusal_of([&] { informed.set_num_threads(-1); }),
              "InformedElasticNet: n_threads must be >= 1. Got: -1");
    EXPECT_EQ(informed.get_num_threads(), 2);
    EXPECT_EQ(refusal_of([] { ms::InformedElasticNet refused(0); }),
              "InformedElasticNet: n_threads must be >= 1. Got: 0");

    const Design d(30, 8);
    EXPECT_EQ(refusal_of([&] { (void)Ridge::solve(d.X, d.y, 0.5, 0); }),
              "Ridge: solve(): n_threads must be >= 1. Got: 0");
    EXPECT_EQ(refusal_of([&] { SVD refused(SVDMethod::JACOBI, 0); }),
              "SVD: n_threads must be >= 1. Got: 0");
    EXPECT_EQ(refusal_of([&] { PCA refused(true, false, SVDMethod::JACOBI, -2); }),
              "PCA: n_threads must be >= 1. Got: -2");
}

/** @brief A budget of two gives the results of a budget of one up to rounding, for every class. At these sizes
 *  Eigen splits the products of predict(), Ridge::solve() and the divide-and-conquer SVD over the two threads,
 *  so the bits do differ. A product of 60 x 20 it does not split. */
TEST(MLThreadBudget, ABudgetChangesNoResultBeyondRounding) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const Design d(200, 200);
    const Design tall(600, 400);
    const double rounding = 1e-10;

    ms::ElasticNet one(1), two(2);
    one.fit(d.X, d.y, /*alpha=*/0.5, /*n_lambda=*/8);
    two.fit(d.X, d.y, /*alpha=*/0.5, /*n_lambda=*/8);
    EXPECT_LT(largest_difference(one.get_coef(), two.get_coef()), rounding);
    EXPECT_LT(largest_difference(one.predict(d.X), two.predict(d.X)), rounding);

    ms::InformedElasticNet informed_one(1), informed_two(2);
    informed_one.fit(d.X, d.y, /*lambda2=*/0.5, d.groups, lambda1_grid());
    informed_two.fit(d.X, d.y, /*lambda2=*/0.5, d.groups, lambda1_grid());
    EXPECT_LT(largest_difference(informed_one.get_coef(), informed_two.get_coef()), rounding);
    EXPECT_LT(largest_difference(informed_one.predict(d.X), informed_two.predict(d.X)), rounding);

    EXPECT_LT(largest_difference(Ridge::solve(d.X, d.y, 0.7, 1), Ridge::solve(d.X, d.y, 0.7, 2)), rounding);
    const auto method = SVDMethod::DIVIDE_AND_CONQUER;
    EXPECT_LT(largest_difference(SVD(method, 1).compute(tall.X).U, SVD(method, 2).compute(tall.X).U), rounding);
    PCA pca_one(true, false, method, 1), pca_two(true, false, method, 2);
    EXPECT_LT(largest_difference(pca_one.fit(tall.X).Z, pca_two.fit(tall.X).Z), rounding);
}

/** @brief A result holds the same bits whatever thread count Eigen holds for the process, under the default
 *  budget and under a budget of two: the call sets its own count. At these sizes predict() of both elastic
 *  nets, Ridge::solve() and the divide-and-conquer SVD followed Eigen's count before they had a budget.
 *  Live in a build without BLAS. */
TEST(MLThreadBudget, AResultDoesNotFollowTheThreadCountOfEigen) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const Design d(200, 200);
    const Design tall(600, 400);

    for (const int budget : {1, 2}) {
        SCOPED_TRACE("budget " + std::to_string(budget));
        ms::ElasticNet elastic_net(budget);
        elastic_net.fit(d.X, d.y, /*alpha=*/0.5, /*n_lambda=*/8);
        ms::InformedElasticNet informed(budget);
        informed.fit(d.X, d.y, /*lambda2=*/0.5, d.groups, lambda1_grid());

        struct Results {
            ct::MatrixXcd elastic_net, informed, svd_U;
            ct::VectorXcd ridge;
        };
        const auto results_under = [&](int eigen_threads) {
            const fx::EigenThreadsScope threads(eigen_threads);
            return Results{elastic_net.predict(d.X), informed.predict(d.X),
                           SVD(SVDMethod::DIVIDE_AND_CONQUER, budget).compute(tall.X).U,
                           Ridge::solve(d.X, d.y, 0.7, budget)};
        };
        const Results one = results_under(1);
        const Results two = results_under(2);
        EXPECT_TRUE(same_bits(one.elastic_net, two.elastic_net)) << "ElasticNet::predict";
        EXPECT_TRUE(same_bits(one.informed, two.informed)) << "InformedElasticNet::predict";
        EXPECT_TRUE(same_bits(one.ridge, two.ridge)) << "Ridge::solve";
        EXPECT_TRUE(same_bits(one.svd_U, two.svd_U)) << "SVD::compute";
    }
}

} /* End of namespace ctrex::test::ml_methods */
