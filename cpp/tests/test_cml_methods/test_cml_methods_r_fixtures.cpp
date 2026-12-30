#include <gtest/gtest.h>

#include <vector>

#include <cml_methods/clustering/hierarchical/hclust.hpp>
#include <cml_methods/ridge_regression/ridge.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/stats/complex_moments.hpp>

#include "../support/fixture_io.hpp"

namespace hc = ctrex::cml_methods::clustering::hierarchical;
namespace ridge = ctrex::cml_methods::ridge_regression;
namespace scaler = ctrex::cml_methods::scaler_methods;
namespace stats = ctrex::cml_methods::stats;
namespace fx = ctrex::test::support;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ml_methods {

class MlMethodsRFixtureTest : public ::testing::Test {
protected:
    ct::MatrixXcd X_;
    ct::VectorXcd y_;

    void SetUp() override {
        X_ = fx::read_complex_matrix("base_X");
        y_ = fx::read_complex_vector("base_y");
    }
};

TEST_F(MlMethodsRFixtureTest, ScaleXMatchesR) {
    const auto expected = fx::read_complex_matrix("scale_x_out");
    ct::MatrixXcd scaled = X_;
    scaler::scale_X_in_place(scaled);
    EXPECT_LT((scaled - expected).norm(), 1e-10 * expected.norm());
}

TEST_F(MlMethodsRFixtureTest, ComplexCovMatchesR) {
    // R's complex_cov is the UNCENTERED Hermitian second moment (R quirk)
    const auto expected = fx::read_complex_matrix("complex_cov_out");
    const auto moment = stats::hermitian_second_moment(X_);
    EXPECT_LT((moment - expected).norm(), 1e-10 * expected.norm());
}

TEST_F(MlMethodsRFixtureTest, CorrDistMatchesR) {
    const Eigen::MatrixXd expected = fx::read_real_matrix("corr_dist_out");
    const ct::MatrixXd dist = stats::corr_distance_matrix(X_);
    EXPECT_LT((dist - expected).norm(), 1e-10);
}

TEST_F(MlMethodsRFixtureTest, RidgeMatchesR) {
    const double lambda = fx::read_real_vector("ridge_lambda")(0);
    const auto expected = fx::read_complex_vector("ridge_beta");
    const ct::VectorXcd beta = ridge::Ridge::solve(X_, y_, lambda);
    EXPECT_LT((beta - expected).norm(), 1e-9 * std::max(1.0, expected.norm()));
}

TEST_F(MlMethodsRFixtureTest, HclustMatchesRHeightsAndCutree) {
    const ct::MatrixXd dist = stats::corr_distance_matrix(X_);
    const double cut_height = 0.775;  // between the merges of every linkage, as in generate_fixtures.R

    struct Case { const char* tag; hc::LinkageMethod method; };
    const Case cases[] = {
        {"single", hc::LinkageMethod::SINGLE},
        {"complete", hc::LinkageMethod::COMPLETE},
        {"average", hc::LinkageMethod::AVERAGE},
        {"wardD2", hc::LinkageMethod::WARD_D2},
    };

    for (const auto& c : cases) {
        const Eigen::VectorXd expected_heights =
            fx::read_real_vector(std::string("hclust_") + c.tag + "_heights");
        const Eigen::VectorXd expected_labels =
            fx::read_real_vector(std::string("hclust_") + c.tag + "_labels_h0775");

        const auto merges = hc::hclust(dist, c.method);
        ASSERT_EQ(merges.size(),
                  static_cast<std::size_t>(expected_heights.size())) << c.tag;
        for (std::size_t t = 0; t < merges.size(); ++t) {
            EXPECT_NEAR(merges[t].distance,
                        expected_heights(static_cast<Eigen::Index>(t)), 1e-10)
                << c.tag << " height " << t;
        }

        const auto labels = hc::cut_tree_by_height(merges, dist.rows(), cut_height);
        ASSERT_EQ(labels.size(),
                  static_cast<std::size_t>(expected_labels.size())) << c.tag;
        ASSERT_LT(expected_labels.maxCoeff(), static_cast<double>(dist.rows())) << c.tag << ": the cut merges";
        for (std::size_t i = 0; i < labels.size(); ++i) {
            EXPECT_EQ(labels[i],
                      static_cast<int>(expected_labels(
                          static_cast<Eigen::Index>(i))))
                << c.tag << " label " << i;
        }
    }
}

} /* End of namespace ctrex::test::ml_methods */
