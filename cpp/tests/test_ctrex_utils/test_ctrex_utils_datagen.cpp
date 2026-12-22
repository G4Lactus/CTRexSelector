#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include <ctrex_utils/datageneration/utils_datagen.hpp>
#include <ctrex_utils/datageneration/utils_noisegen.hpp>
#include <ctrex_utils/random/portable_distributions.hpp>

namespace datagen = ctrex::ctrex_utils::datageneration::datagen;
namespace noisegen = ctrex::ctrex_utils::datageneration::noisegen;
namespace rnd = ctrex::ctrex_utils::random;

namespace ctrex::test::utils {

TEST(NoiseGenTest, SnrConversionsRoundTrip) {
    EXPECT_NEAR(noisegen::snr_db_to_linear(10.0), 10.0, 1e-12);
    EXPECT_NEAR(noisegen::snr_linear_to_db(100.0), 20.0, 1e-12);
    EXPECT_NEAR(noisegen::snr_linear_to_db(noisegen::snr_db_to_linear(7.3)),
                7.3, 1e-12);
    EXPECT_THROW(noisegen::snr_linear_to_db(0.0), std::invalid_argument);
}

TEST(NoiseGenTest, NoisePowerMatchesTarget) {
    const auto z = noisegen::generate_ccg_noise(20000, 2.5, 7);
    const double realized = z.squaredNorm() / static_cast<double>(z.size());
    EXPECT_NEAR(realized, 2.5, 0.15);
}

TEST(DataGenTest, DimensionsSupportAndSnr) {
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = 5;
    config.snr_linear = 2.0;

    const auto data = datagen::generate_ccg_data(300, 100, 123, config);

    EXPECT_EQ(data.X.rows(), 300);
    EXPECT_EQ(data.X.cols(), 100);
    EXPECT_EQ(data.y.size(), 300);
    EXPECT_EQ(data.beta.size(), 100);
    EXPECT_EQ(data.support.size(), 5u);

    // Support entries carry the configured coefficient value
    for (auto idx : data.support) {
        EXPECT_EQ(data.beta(static_cast<Eigen::Index>(idx)),
                  config.beta_value);
    }
    EXPECT_EQ((data.beta.array().abs() > 0.0).count(), 5);

    // Realized SNR should be near the target
    const double sig_pow = noisegen::signal_power(data.y_true);
    const double realized_noise_pow =
        (data.y - data.y_true).squaredNorm() / static_cast<double>(data.y.size());
    EXPECT_NEAR(sig_pow / realized_noise_pow, 2.0, 0.5);
}

TEST(DataGenTest, ReproducibleWithSeed) {
    const auto a = datagen::generate_ccg_data(50, 30, 99);
    const auto b = datagen::generate_ccg_data(50, 30, 99);
    EXPECT_TRUE(a.X.isApprox(b.X));
    EXPECT_TRUE(a.y.isApprox(b.y));
    EXPECT_EQ(a.support, b.support);
}

TEST(DataGenTest, InvalidArgumentsThrow) {
    EXPECT_THROW(datagen::generate_ccg_data(0, 10, 1), std::invalid_argument);
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = 11;
    EXPECT_THROW(datagen::generate_ccg_data(5, 10, 1, config),
                 std::invalid_argument);
}

/** @brief The range checks of the noise generator refuse a NaN SNR and a NaN noise power. */
TEST(NoiseGenTest, RangeChecksRefuseNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto y = noisegen::generate_ccg_noise(10, 1.0, 3);
    EXPECT_THROW(noisegen::snr_linear_to_db(nan), std::invalid_argument);
    EXPECT_THROW(noisegen::noise_power_for_snr(y, nan), std::invalid_argument);
    EXPECT_THROW(noisegen::noise_power_for_snr(y, -2.0), std::invalid_argument);
    EXPECT_THROW(noisegen::generate_ccg_noise(10, nan, 3), std::invalid_argument);
    EXPECT_THROW(noisegen::generate_ccg_noise(10, -1.0, 3), std::invalid_argument);
    EXPECT_NO_THROW(noisegen::generate_ccg_noise(10, 0.0, 3));
}

/** @brief The data generator refuses a NaN target SNR and a NaN explicit noise power. */
TEST(DataGenTest, RangeChecksRefuseNaN) {
    datagen::SyntheticCCGConfig config;
    config.snr_linear = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(datagen::generate_ccg_data(20, 10, 1, config), std::invalid_argument);

    config = datagen::SyntheticCCGConfig();
    config.set_snr = false;
    config.noise_power = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(datagen::generate_ccg_data(20, 10, 1, config), std::invalid_argument);
}

/** @brief UniformReal refuses a NaN or infinite bound and a reversed range; a point range is valid. */
TEST(PortableDistributionsTest, UniformRealRefusesNonFiniteBounds) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(rnd::UniformReal(nan, 1.0), std::invalid_argument);
    EXPECT_THROW(rnd::UniformReal(0.0, nan), std::invalid_argument);
    EXPECT_THROW(rnd::UniformReal(-inf, 1.0), std::invalid_argument);
    EXPECT_THROW(rnd::UniformReal(0.0, inf), std::invalid_argument);
    EXPECT_THROW(rnd::UniformReal(1.0, 0.0), std::invalid_argument);
    EXPECT_NO_THROW(rnd::UniformReal(2.0, 2.0));
}

} /* End of namespace ctrex::test::utils */
