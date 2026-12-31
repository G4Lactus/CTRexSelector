#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/datageneration/utils_noisegen.hpp>
#include <cutils/random/portable_distributions.hpp>

namespace datagen = ctrex::cutils::datageneration::datagen;
namespace noisegen = ctrex::cutils::datageneration::noisegen;
namespace rnd = ctrex::cutils::random;

namespace ctrex::test::utils {

namespace {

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

} // namespace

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
    config.noise_power = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(datagen::generate_ccg_data(20, 10, 1, config), std::invalid_argument);
}

/** @brief The data generator refuses a standard deviation that is negative or not finite. A zero is taken: a
 *  design with one component is real or imaginary. */
TEST(DataGenTest, AStandardDeviationOutOfRangeIsRefused) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto& [value, number] : std::vector<std::pair<double, std::string>>{
             {-1.0, "-1"}, {nan, "NaN"}, {inf, "Inf"}}) {
        datagen::SyntheticCCGConfig config;
        config.sd_xr = value;
        EXPECT_EQ(refusal_of([&] { (void)datagen::generate_ccg_data(20, 10, 1, config); }),
                  "generate_ccg_data: sd_xr must be >= 0 and finite. Got: " + number);
        config = datagen::SyntheticCCGConfig();
        config.sd_xi = value;
        EXPECT_EQ(refusal_of([&] { (void)datagen::generate_ccg_data(20, 10, 1, config); }),
                  "generate_ccg_data: sd_xi must be >= 0 and finite. Got: " + number);
    }
    datagen::SyntheticCCGConfig real_design;
    real_design.sd_xi = 0.0;
    EXPECT_EQ(datagen::generate_ccg_data(20, 10, 1, real_design).X.imag().cwiseAbs().maxCoeff(), 0.0);
}

/** @brief A noise power that is negative or not finite is refused by the data generator and by the noise generator.
 *  An infinite one would give a response without a finite entry. */
TEST(DataGenTest, ANoisePowerOutOfRangeIsRefused) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto& [value, number] : std::vector<std::pair<double, std::string>>{
             {-1.0, "-1"}, {nan, "NaN"}, {inf, "Inf"}, {-inf, "-Inf"}}) {
        datagen::SyntheticCCGConfig config;
        config.noise_power = value;
        EXPECT_EQ(refusal_of([&] { (void)datagen::generate_ccg_data(20, 10, 1, config); }),
                  "generate_ccg_data: noise_power must be >= 0 and finite. Got: " + number);
        EXPECT_EQ(refusal_of([&] { (void)noisegen::generate_ccg_noise(20, value, 1); }),
                  "generate_ccg_noise: noise_power must be >= 0 and finite. Got: " + number);
    }
}

/** @brief A model without a signal has no SNR: the data generator refuses the target SNR and takes the explicit
 *  noise power, with which y is the noise. */
TEST(DataGenTest, ATargetSnrWithoutASignalIsRefused) {
    const std::string text = "generate_ccg_data: a target SNR needs a signal, and X * beta is zero. Set noise_power "
                             "instead. Got: beta_cardinality = ";
    datagen::SyntheticCCGConfig config;
    config.beta_cardinality = 0;
    EXPECT_EQ(refusal_of([&] { (void)datagen::generate_ccg_data(20, 10, 1, config); }),
              text + "0, beta_value = (1, 1)");
    config.noise_power = 1.0;
    const auto null_model = datagen::generate_ccg_data(20, 10, 1, config);
    EXPECT_EQ(null_model.y_true.norm(), 0.0);
    EXPECT_GT(null_model.y.norm(), 0.0);
    EXPECT_EQ(null_model.snr_linear, 0.0);

    config = datagen::SyntheticCCGConfig();
    config.beta_value = {0.0, 0.0};
    EXPECT_EQ(refusal_of([&] { (void)datagen::generate_ccg_data(20, 10, 1, config); }),
              text + "5, beta_value = (0, 0)");
}

/** @brief A noise power that is given sets the noise, whatever the target SNR says, and without one the SNR does.
 *  The result holds the two numbers of the model: their product is the power of the noise-free response. */
TEST(DataGenTest, TheNoisePowerSetsTheNoiseAndWithoutOneTheSnrDoes) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{20, 60}, {60, 20}}) {
        for (const double sd_xi : {0.0, 1.0}) {
            datagen::SyntheticCCGConfig config;
            config.sd_xi = sd_xi;
            EXPECT_FALSE(config.noise_power.has_value());
            const auto of_snr = datagen::generate_ccg_data(n, p, 11, config);
            const double signal = noisegen::signal_power(of_snr.y_true);
            EXPECT_EQ(of_snr.snr_linear, 2.0);
            EXPECT_EQ(of_snr.noise_power, signal / 2.0);

            // The same noise power as a value gives the same data
            config.noise_power = of_snr.noise_power;
            config.snr_linear = 17.0;
            const auto of_power = datagen::generate_ccg_data(n, p, 11, config);
            EXPECT_EQ(of_power.y, of_snr.y);
            EXPECT_EQ(of_power.noise_power, of_snr.noise_power);
            EXPECT_DOUBLE_EQ(of_power.snr_linear, 2.0);

            // Another value scales the same draws
            config.noise_power = 4.0 * of_snr.noise_power;
            const auto of_four = datagen::generate_ccg_data(n, p, 11, config);
            EXPECT_EQ(of_four.X, of_snr.X);
            EXPECT_LE(((of_four.y - of_four.y_true) - 2.0 * (of_snr.y - of_snr.y_true)).norm(),
                      1e-13 * of_snr.y.norm());
            EXPECT_DOUBLE_EQ(of_four.snr_linear, 0.5);

            config.noise_power = 0.0;
            const auto exact = datagen::generate_ccg_data(n, p, 11, config);
            EXPECT_EQ(exact.y, exact.y_true);
            EXPECT_EQ(exact.snr_linear, std::numeric_limits<double>::max());
        }
    }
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

namespace {

/** @brief The draws of one engine with the seed 42, one fresh engine per transform. */
struct LiteralDraws {
    std::array<std::uint64_t, 2> words;    ///< detail::draw64()
    std::array<double, 3> uniforms;        ///< uniform01()
    double uniform_in_range;               ///< uniform_real() on [-3, 5)
    std::array<std::size_t, 8> indices;    ///< uniform_index() of 10
    std::array<std::uint64_t, 6> large;    ///< uniform_index() of 3 * 2^62, which rejects a quarter of the words
    std::array<int, 10> shuffled;          ///< shuffle() of 0..9
    std::array<double, 4> normals;         ///< two calls of normal_pair()
};

/** @brief Compares the transforms on the engine @p Engine with the literal values of @p expected. */
template <class Engine>
void expect_literal_draws(const LiteralDraws& expected) {
    const auto engine = [] { return Engine(42); };
    {
        Engine g = engine();
        for (const std::uint64_t word : expected.words) { EXPECT_EQ(rnd::detail::draw64(g), word); }
    }
    {
        Engine g = engine();
        for (const double u : expected.uniforms) { EXPECT_EQ(rnd::uniform01(g), u); }
    }
    {
        Engine g = engine();
        EXPECT_NEAR(rnd::uniform_real(g, -3.0, 5.0), expected.uniform_in_range, 1e-15);
    }
    {
        Engine g = engine();
        for (const std::size_t index : expected.indices) { EXPECT_EQ(rnd::uniform_index(g, 10), index); }
    }
    {
        Engine g = engine();
        for (const std::uint64_t index : expected.large) {
            EXPECT_EQ(rnd::uniform_index(g, std::size_t{3} << 62), index);
        }
    }
    {
        Engine g = engine();
        std::array<int, 10> values{};
        std::iota(values.begin(), values.end(), 0);
        rnd::shuffle(values.begin(), values.end(), g);
        EXPECT_EQ(values, expected.shuffled);
    }
    {
        Engine g = engine();
        const auto [z1, z2] = rnd::normal_pair(g);
        const auto [z3, z4] = rnd::normal_pair(g);
        EXPECT_NEAR(z1, expected.normals[0], 1e-14);
        EXPECT_NEAR(z2, expected.normals[1], 1e-14);
        EXPECT_NEAR(z3, expected.normals[2], 1e-14);
        EXPECT_NEAR(z4, expected.normals[3], 1e-14);

        // The functor serves the same pairs, first value first
        Engine h = engine();
        rnd::Normal normal;
        for (const double z : {z1, z2, z3, z4}) { EXPECT_EQ(normal(h), z); }
    }
}

}  // namespace

/** @brief Every transform returns its literal values on both engines. The values come from an implementation of
 *  their own, and the uniforms and the normals of std::mt19937 agree with those of numpy's RandomState(42). A
 *  std:: distribution or std::shuffle draws other numbers, and other ones on every platform. */
TEST(PortableDistributionsTest, TheTransformsReturnTheirLiteralValues) {
    expect_literal_draws<std::mt19937>({
        .words = {0x5FE1DC66CBEA3DB3ULL, 0xF362035C2EF5950EULL},
        .uniforms = {0.37454011884736249, 0.95071430640991617, 0.73199394181140509},
        .uniform_in_range = -0.0036790492211000725,
        .indices = {9, 0, 1, 4, 3, 2, 4, 8},
        .large = {6909045637428952499ULL, 3702525538111689998ULL, 13502904847239337031ULL,
                  11043299886329703444ULL, 2143071682933157236ULL, 11088614774354930535ULL},
        .shuffled = {0, 8, 1, 6, 2, 3, 4, 7, 5, 9},
        .normals = {-0.13826430117118466, 0.4967141530112327, 1.5230298564080254, 0.6476885381006925}});
    expect_literal_draws<std::mt19937_64>({
        .words = {0xC151DF7D6EE5E2D6ULL, 0xA3978FB9B92502A8ULL},
        .uniforms = {0.75515553295453897, 0.63903139385469743, 0.7521452007480266},
        .uniform_in_range = 3.0412442636363117,
        .indices = {6, 4, 0, 2, 1, 8, 6, 4},
        .large = {95102796975956694ULL, 11788048577503494824ULL, 39571969185577738ULL,
                  2827313398146275669ULL, 10598951352238613536ULL, 6878563960102566144ULL},
        .shuffled = {1, 7, 9, 0, 3, 8, 4, 2, 5, 6},
        .normals = {1.2938204232729367, 0.7049882664208599, 0.3979773961837887, -0.5740948067202614}});
}

} /* End of namespace ctrex::test::utils */
