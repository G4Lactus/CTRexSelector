#include <gtest/gtest.h>

#include <complex>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::utils {

class DummyGenTest : public ::testing::Test {
protected:
    static constexpr std::size_t n_ = 4000;
    static constexpr std::size_t p_ = 8;
    static constexpr unsigned int seed_ = 42;

    ct::MatrixXcd D_;

    void SetUp() override { D_.resize(n_, p_); }
};

TEST_F(DummyGenTest, MixSeedIsDeterministicAndSpread) {
    EXPECT_EQ(dg::mix_seed(1, 0), dg::mix_seed(1, 0));
    EXPECT_NE(dg::mix_seed(1, 0), dg::mix_seed(1, 1));
    EXPECT_NE(dg::mix_seed(1, 0), dg::mix_seed(2, 0));
}

TEST_F(DummyGenTest, ComplexGaussianMomentsMatchCN01) {
    dg::generate_dummies(D_, n_, p_, seed_, dg::Distribution::ComplexGaussian());

    for (std::size_t j = 0; j < p_; ++j) {
        const auto col = D_.col(static_cast<Eigen::Index>(j));

        // Centered
        const ct::Scalar mean = col.mean();
        EXPECT_NEAR(std::abs(mean), 0.0, 0.1);

        // Total complex variance E[|z|^2] = 1
        const double var = col.squaredNorm() / static_cast<double>(n_);
        EXPECT_NEAR(var, 1.0, 0.1);

        // Circular symmetry: pseudo-variance E[z^2] approx 0
        ct::Scalar pseudo(0.0, 0.0);
        for (Eigen::Index i = 0; i < col.size(); ++i) { pseudo += col(i) * col(i); }
        pseudo /= static_cast<double>(n_);
        EXPECT_NEAR(std::abs(pseudo), 0.0, 0.1);
    }
}

TEST_F(DummyGenTest, CircularUniformHasUnitModulus) {
    dg::generate_dummies(D_, n_, p_, seed_,
                         dg::Distribution::ComplexCircularUniform());

    for (std::size_t j = 0; j < p_; ++j) {
        const auto col = D_.col(static_cast<Eigen::Index>(j));
        for (Eigen::Index i = 0; i < 50; ++i) {
            EXPECT_NEAR(std::abs(col(i)), 1.0, 1e-12);
        }
        // Uniform phase implies E[z] approx 0
        EXPECT_NEAR(std::abs(col.mean()), 0.0, 0.1);
    }
}

TEST_F(DummyGenTest, GenerationIsReproducibleAndColumnsIndependent) {
    ct::MatrixXcd D2(n_, p_);
    dg::generate_dummies(D_, n_, p_, seed_);
    dg::generate_dummies(D2, n_, p_, seed_);
    EXPECT_TRUE(D_.isApprox(D2));

    // Different seeds change the draw
    dg::generate_dummies(D2, n_, p_, seed_ + 1);
    EXPECT_FALSE(D_.isApprox(D2));

    // Distinct columns differ (per-column seeding)
    EXPECT_FALSE(D_.col(0).isApprox(D_.col(1)));
}

} /* End of namespace ctrex::test::utils */
