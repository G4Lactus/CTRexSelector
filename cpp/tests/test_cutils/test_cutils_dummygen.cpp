#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;

namespace ctrex::test::utils {

class DummyGenTest : public ::testing::Test {
protected:
    static constexpr std::size_t n_ = 4000;
    static constexpr std::size_t p_ = 8;
    static constexpr unsigned int seed_ = 42;

    ct::MatrixXcd D_;

    void SetUp() override { D_.resize(n_, p_); }
};

/** @brief The values of the two mixers for one pair, from an implementation of their own. */
TEST_F(DummyGenTest, TheMixersReturnTheirLiteralValues) {
    EXPECT_EQ(dummygen::mix_seed(42, 7), 0x1B1881E8u);
    EXPECT_EQ(dummygen::mix_seed64(42, 7), 0x35CA405CFA2C2C2EULL);
}

TEST_F(DummyGenTest, ComplexGaussianMomentsMatchCN01) {
    dummygen::generate_dummies(D_, n_, p_, seed_, dummygen::DummyDistribution::complex_gaussian());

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

/** @brief Blocks whose bases are neighbors, as the ones of the experiments of a selector, share no column. With a
 *  linear seed (base plus index) column j + 1 of a block is column j of the next one. */
TEST_F(DummyGenTest, NeighboringBlocksShareNoColumn) {
    constexpr std::size_t n = 4, p = 50, blocks = 8;
    std::set<std::array<double, 2>> first_entries;
    for (std::uint64_t k = 0; k < blocks; ++k) {
        ct::MatrixXcd D(n, p);
        dummygen::generate_dummies(D, n, p, dummygen::mix_seed64(42, k));
        for (Eigen::Index j = 0; j < D.cols(); ++j) { first_entries.insert({D(0, j).real(), D(0, j).imag()}); }
    }
    EXPECT_EQ(first_entries.size(), blocks * p);
}

/** @brief The first entries of two columns are literal values, so a seeded dummy is the same on every platform. */
TEST_F(DummyGenTest, ADummyColumnHoldsItsLiteralValues) {
    ct::MatrixXcd D(3, 2);
    dummygen::generate_dummies(D, 3, 2, 42);
    const ct::Scalar first_column[] = {{0.8237771380203895, -1.351326691759818},
                                       {-0.2440447374294536, -0.5672624893218056},
                                       {0.09062725186855548, -1.782373437412848}};
    for (Eigen::Index i = 0; i < 3; ++i) {
        EXPECT_NEAR(std::abs(D(i, 0) - first_column[i]), 0.0, 1e-14) << "row " << i;
    }
    EXPECT_NEAR(std::abs(D(0, 1) - ct::Scalar(-2.0216730084036976, -0.6408552067700326)), 0.0, 1e-14);
}

TEST_F(DummyGenTest, SeedsBeyond32BitsDoNotAlias) {
    // Two bases with identical low 32 bits must produce different draws
    // (regression: a 32-bit pipeline would truncate them to the same seed).
    const std::uint64_t base = 42;
    ct::MatrixXcd D2(n_, p_);
    dummygen::generate_dummies(D_, n_, p_, base);
    dummygen::generate_dummies(D2, n_, p_, base + (1ULL << 32));
    EXPECT_FALSE(D_.isApprox(D2));
}

TEST_F(DummyGenTest, ColOffsetGrowthIsPrefixStable) {
    // Incremental growth under the SAME base with the global column offset
    // must reproduce the one-shot generation bit-exactly (HCONCAT contract).
    const std::uint64_t base = 4711;
    dummygen::generate_dummies(D_, n_, p_, base);

    constexpr std::size_t p1 = 5;
    ct::MatrixXcd grown(n_, p_);
    auto left = grown.leftCols(static_cast<Eigen::Index>(p1));
    dummygen::generate_dummies(left, n_, p1, base);
    auto right = grown.rightCols(static_cast<Eigen::Index>(p_ - p1));
    dummygen::generate_dummies(right, n_, p_ - p1, base,
                         dummygen::DummyDistribution::complex_gaussian(),
                         /*col_offset=*/p1);

    EXPECT_TRUE((D_.array() == grown.array()).all());
}

TEST_F(DummyGenTest, GenerationIsReproducibleAndColumnsIndependent) {
    ct::MatrixXcd D2(n_, p_);
    dummygen::generate_dummies(D_, n_, p_, seed_);
    dummygen::generate_dummies(D2, n_, p_, seed_);
    EXPECT_TRUE(D_.isApprox(D2));

    // Different seeds change the draw
    dummygen::generate_dummies(D2, n_, p_, seed_ + 1);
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
        EXPECT_EQ(text_of([&] { dummygen::generate_dummies(D, n, p, 1); }), "generate_dummies" + text);
        EXPECT_EQ(text_of([&] { dummygen::generate_matched_dummies(D, n, p, 1, quotients); }),
                  "generate_matched_dummies" + text);
    }
    EXPECT_TRUE((D.array() == before.array()).all());
    dummygen::generate_dummies(D, 4, 2, 1);
    EXPECT_FALSE((D.array() == before.array()).any());
}

} /* End of namespace ctrex::test::utils */
