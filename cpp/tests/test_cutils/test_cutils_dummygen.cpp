#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace dg = ctrex::cutils::datageneration::dummygen;
namespace ct = ctrex::cutils::types;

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
    dg::generate_dummies(D_, n_, p_, seed_, dg::DummyDistribution::complex_gaussian());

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

TEST_F(DummyGenTest, MixSeed64IsDeterministicSpreadAndInjective) {
    EXPECT_EQ(dg::mix_seed64(1, 0), dg::mix_seed64(1, 0));
    EXPECT_NE(dg::mix_seed64(1, 0), dg::mix_seed64(1, 1));
    EXPECT_NE(dg::mix_seed64(1, 0), dg::mix_seed64(2, 0));

    // Injective in the index for a fixed base (dense spot check)
    std::set<std::uint64_t> seen;
    for (std::uint64_t i = 0; i < 10000; ++i) {
        seen.insert(dg::mix_seed64(42, i));
    }
    EXPECT_EQ(seen.size(), 10000u);
}

TEST_F(DummyGenTest, SeedsBeyond32BitsDoNotAlias) {
    // Two bases with identical low 32 bits must produce different draws
    // (regression: a 32-bit pipeline would truncate them to the same seed).
    const std::uint64_t base = 42;
    ct::MatrixXcd D2(n_, p_);
    dg::generate_dummies(D_, n_, p_, base);
    dg::generate_dummies(D2, n_, p_, base + (1ULL << 32));
    EXPECT_FALSE(D_.isApprox(D2));
}

TEST_F(DummyGenTest, ColOffsetGrowthIsPrefixStable) {
    // Incremental growth under the SAME base with the global column offset
    // must reproduce the one-shot generation bit-exactly (HCONCAT contract).
    const std::uint64_t base = 4711;
    dg::generate_dummies(D_, n_, p_, base);

    constexpr std::size_t p1 = 5;
    ct::MatrixXcd grown(n_, p_);
    auto left = grown.leftCols(static_cast<Eigen::Index>(p1));
    dg::generate_dummies(left, n_, p1, base);
    auto right = grown.rightCols(static_cast<Eigen::Index>(p_ - p1));
    dg::generate_dummies(right, n_, p_ - p1, base,
                         dg::DummyDistribution::complex_gaussian(),
                         /*col_offset=*/p1);

    EXPECT_TRUE((D_.array() == grown.array()).all());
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

/** @brief Both generators refuse sizes that are not those of D, larger or smaller, before they write D. */
TEST(DummyGenSizes, SizesOtherThanThoseOfDAreRefused) {
    const ct::MatrixXcd before = ct::MatrixXcd::Constant(4, 2, ct::Scalar(7.0, -3.0));
    const ct::VectorXcd quotients = ct::VectorXcd::Zero(2);
    ct::MatrixXcd D = before;
    const auto text_of = [](auto&& action) -> std::string {
        try {
            action();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(no std::invalid_argument)";
    };
    for (const auto& [n, p] : {std::pair<std::size_t, std::size_t>{400, 2}, {4, 3}, {3, 2}, {4, 1}, {2, 4}}) {
        const std::string text = ": D must have n rows and p columns. Got: 4 x 2, n = " + std::to_string(n) +
                                 ", p = " + std::to_string(p);
        EXPECT_EQ(text_of([&] { dg::generate_dummies(D, n, p, 1); }), "generate_dummies" + text);
        EXPECT_EQ(text_of([&] { dg::generate_matched_dummies(D, n, p, 1, quotients); }),
                  "generate_matched_dummies" + text);
    }
    EXPECT_TRUE((D.array() == before.array()).all());
    dg::generate_dummies(D, 4, 2, 1);
    EXPECT_FALSE((D.array() == before.array()).any());
}

} /* End of namespace ctrex::test::utils */
