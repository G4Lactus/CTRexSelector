#include <gtest/gtest.h>

#include <vector>

#include <ctrex_ml_methods/clustering/hierarchical/hclust.hpp>
#include <ctrex_ml_methods/model_selection/ridge_cv.hpp>
#include <ctrex_ml_methods/ridge_regression/ridge.hpp>
#include <ctrex_ml_methods/scaler_methods/complex_scaler.hpp>
#include <ctrex_ml_methods/stats/complex_moments.hpp>

#include "../support/fixture_io.hpp"

namespace hc = ctrex::ctrex_ml_methods::clustering::hierarchical;
namespace ms = ctrex::ctrex_ml_methods::model_selection;
namespace ridge = ctrex::ctrex_ml_methods::ridge_regression;
namespace scaler = ctrex::ctrex_ml_methods::scaler_methods;
namespace stats = ctrex::ctrex_ml_methods::stats;
namespace fx = ctrex::test::support;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ml_methods {

class MlMethodsRFixtureTest : public ::testing::Test {
protected:
    ct::MatrixXcd X_;
    ct::VectorXcd y_;

    void SetUp() override {
        X_ = fx::readComplexMatrix("base_X");
        y_ = fx::readComplexVector("base_y");
    }
};

TEST_F(MlMethodsRFixtureTest, ScaleXMatchesR) {
    const auto expected = fx::readComplexMatrix("scale_x_out");
    ct::MatrixXcd scaled = X_;
    scaler::scaleXInPlace(scaled);
    EXPECT_LT((scaled - expected).norm(), 1e-10 * expected.norm());
}

TEST_F(MlMethodsRFixtureTest, ComplexCovMatchesR) {
    // R's complex_cov is the UNCENTERED Hermitian second moment (R quirk)
    const auto expected = fx::readComplexMatrix("complex_cov_out");
    const auto moment = stats::hermitianSecondMoment(X_);
    EXPECT_LT((moment - expected).norm(), 1e-10 * expected.norm());
}

TEST_F(MlMethodsRFixtureTest, CorrDistMatchesR) {
    const Eigen::MatrixXd expected = fx::readRealMatrix("corr_dist_out");
    const ct::MatrixXd dist = stats::correlationDistanceMatrix(X_);
    EXPECT_LT((dist - expected).norm(), 1e-10);
}

TEST_F(MlMethodsRFixtureTest, RidgeMatchesR) {
    const double lambda = fx::readRealVector("ridge_lambda")(0);
    const auto expected = fx::readComplexVector("ridge_beta");
    const ct::VectorXcd beta = ridge::RidgeSolver::solve(X_, y_, lambda);
    EXPECT_LT((beta - expected).norm(), 1e-9 * std::max(1.0, expected.norm()));
}

TEST_F(MlMethodsRFixtureTest, LambdaGridMatchesR) {
    const Eigen::VectorXd params = fx::readRealVector("lambda_grid_params");
    const Eigen::VectorXd expected = fx::readRealVector("lambda_grid_out");
    const ct::VectorXd grid =
        ms::lambdaGrid(X_, y_, params(0), static_cast<int>(params(1)));
    ASSERT_EQ(grid.size(), expected.size());
    EXPECT_LT((grid - expected).norm(), 1e-10 * expected.norm());
}

TEST_F(MlMethodsRFixtureTest, LambdaCVMatchesRWithSameFolds) {
    const Eigen::VectorXd params = fx::readRealVector("lambda_grid_params");
    const Eigen::VectorXd folds_r = fx::readRealVector("lambda_cv_folds");
    const Eigen::VectorXd expected_errors = fx::readRealVector("lambda_cv_errors");
    const Eigen::VectorXd expected_sel = fx::readRealVector("lambda_cv_selection");

    std::vector<int> folds(static_cast<std::size_t>(folds_r.size()));
    for (Eigen::Index i = 0; i < folds_r.size(); ++i) {
        folds[static_cast<std::size_t>(i)] = static_cast<int>(folds_r(i));
    }

    const auto result =
        ms::lambdaCV(X_, y_, folds, params(0), static_cast<int>(params(1)));

    ASSERT_EQ(result.cv_errors.size(), expected_errors.size());
    EXPECT_LT((result.cv_errors - expected_errors).norm(),
              1e-9 * expected_errors.norm());
    EXPECT_NEAR(result.best_lambda, expected_sel(0),
                1e-10 * expected_sel(0));
    EXPECT_NEAR(result.lambda_1se, expected_sel(1),
                1e-10 * expected_sel(1));
}

TEST_F(MlMethodsRFixtureTest, HclustMatchesRHeightsAndCutree) {
    const ct::MatrixXd dist = stats::correlationDistanceMatrix(X_);

    struct Case { const char* tag; hc::LinkageMethod method; };
    const Case cases[] = {
        {"single", hc::LinkageMethod::Single},
        {"complete", hc::LinkageMethod::Complete},
        {"average", hc::LinkageMethod::Average},
        {"wardD2", hc::LinkageMethod::WardD2},
    };

    for (const auto& c : cases) {
        const Eigen::VectorXd expected_heights =
            fx::readRealVector(std::string("hclust_") + c.tag + "_heights");
        const Eigen::VectorXd expected_labels =
            fx::readRealVector(std::string("hclust_") + c.tag + "_labels_h05");

        const auto merges = hc::hclust(dist, c.method);
        ASSERT_EQ(merges.size(),
                  static_cast<std::size_t>(expected_heights.size())) << c.tag;
        for (std::size_t t = 0; t < merges.size(); ++t) {
            EXPECT_NEAR(merges[t].distance,
                        expected_heights(static_cast<Eigen::Index>(t)), 1e-10)
                << c.tag << " height " << t;
        }

        const auto labels = hc::cutreeByHeight(merges, dist.rows(), 0.5);
        ASSERT_EQ(labels.size(),
                  static_cast<std::size_t>(expected_labels.size())) << c.tag;
        for (std::size_t i = 0; i < labels.size(); ++i) {
            EXPECT_EQ(labels[i],
                      static_cast<int>(expected_labels(
                          static_cast<Eigen::Index>(i))))
                << c.tag << " label " << i;
        }
    }
}

} /* End of namespace ctrex::test::ml_methods */
