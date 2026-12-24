// The checks at construction: a derived selector refuses its options before X is claimed and normalized, so X
// keeps its bits, the checks of the base come first, and a selector that was built resolves its control.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
namespace dn = ctrex::ctrex_selector_methods::ad::ctrex_utils::data_normalizer;
namespace datagen = ctrex::cutils::datageneration::datagen;
namespace ct = ctrex::cutils::types;

namespace ctrex::test::ctrex_selector_methods {

namespace {

/** @brief Data of the tests: n = 80, p = 30, five active variables at SNR 5. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Data() {
        datagen::SyntheticCCGConfig config;
        config.beta_cardinality = 5;
        config.snr_linear = 5.0;
        auto data = datagen::generate_ccg_data(80, 30, 1234, config);
        X = data.X;
        y = data.y;
    }
};

/** @brief A copy of the data with its maps, and the design as it was. */
struct Copy {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    const ct::MatrixXcd X_before;
    Eigen::Map<Eigen::MatrixXcd> X_map;
    Eigen::Map<Eigen::VectorXcd> y_map;
    explicit Copy(const Data& d)
        : X(d.X), y(d.y), X_before(d.X), X_map(X.data(), X.rows(), X.cols()), y_map(y.data(), y.size()) {}

    /** @brief Returns whether X holds the bytes it had, which is more than equal values. */
    bool X_keeps_its_bits() const {
        return std::memcmp(X.data(), X_before.data(),
                           static_cast<std::size_t>(X.size()) * sizeof(ct::Scalar)) == 0;
    }
};

/** @brief Returns a control of a small run without output; T-Rex+GVS gets a fixed lambda2. */
template <class Control>
Control small_control() {
    Control control;
    control.K = 10;
    control.max_dummy_multiplier = 2;
    control.verbose = false;
    return control;
}

/** @brief Returns the text of the exception that the construction throws, or a note that none came. */
template <class Selector, class Control>
std::string refusal_text(Copy& c, const Control& control) {
    try {
        const Selector selector(c.X_map, c.y_map, control);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "(no exception)";
}

bool starts_with(const std::string& text, const std::string& head) { return text.compare(0, head.size(), head) == 0; }

}  // namespace


/** @brief An option of a derived selector is refused before X is claimed and normalized: X keeps its bits,
 *  and its buffer is free for the next selector. Before, the base had normalized X in place and gave it
 *  back equal up to rounding only. */
TEST(ConstructionChecks, ADerivedSelectorRefusesItsOptionsBeforeXIsTouched) {
    const Data d;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (const auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
        for (const bool center : {false, true}) {
            const std::string where =
                "scaling mode " + std::to_string(static_cast<int>(mode)) + ", center " + (center ? "on" : "off");

            // T-Rex+DA: a threshold out of range, and a grid longer than p
            for (int wrong = 0; wrong < 2; ++wrong) {
                Copy c(d);
                auto control = small_control<da::CTRexDAControl>();
                control.scaling_mode = mode;
                control.center = center;
                if (wrong == 0) { control.rho_thresh_da = 2.0; } else { control.hc_grid_length = 31; }
                const std::string text = refusal_text<da::CTRexDASelector>(c, control);
                EXPECT_TRUE(starts_with(text, "CTRexDASelector: ")) << where << ": " << text;
                EXPECT_TRUE(c.X_keeps_its_bits()) << where << ", T-Rex+DA, option " << wrong;
                EXPECT_NO_THROW(da::CTRexDASelector(c.X_map, c.y_map, small_control<da::CTRexDAControl>()))
                    << where << ": the buffer of X is free after the refusal";
            }

            // T-Rex+GVS: corr_max out of range, a lambda2 that is not finite, and prior groups of another size
            for (int wrong = 0; wrong < 3; ++wrong) {
                Copy c(d);
                auto control = small_control<tg::CTRexGVSControl>();
                control.scaling_mode = mode;
                control.center = center;
                control.lambda2 = 0.1;
                if (wrong == 0) { control.corr_max = 1.5; }
                if (wrong == 1) { control.lambda2 = nan; }
                if (wrong == 2) { control.prior_groups = {0, 0, 1}; }
                const std::string text = refusal_text<tg::CTRexGVSSelector>(c, control);
                EXPECT_TRUE(starts_with(text, "CTRexGVSSelector: ")) << where << ": " << text;
                EXPECT_TRUE(c.X_keeps_its_bits()) << where << ", T-Rex+GVS, option " << wrong;
                auto valid = small_control<tg::CTRexGVSControl>();
                valid.lambda2 = 0.1;
                EXPECT_NO_THROW(tg::CTRexGVSSelector(c.X_map, c.y_map, valid))
                    << where << ": the buffer of X is free after the refusal";
            }
        }
    }
}


/** @brief The checks of the base come first: a control with a wrong base field and a wrong field of its own
 *  stops at the base field. */
TEST(ConstructionChecks, TheBaseCheckComesBeforeTheCheckOfTheDerivedSelector) {
    const Data d;
    {
        Copy c(d);
        auto control = small_control<tg::CTRexGVSControl>();
        control.K = 1;
        control.corr_max = 1.5;
        EXPECT_EQ(refusal_text<tg::CTRexGVSSelector>(c, control), "CTRexGVSSelector: K must be >= 2. Got: 1");
        EXPECT_TRUE(c.X_keeps_its_bits());
    }
    {
        Copy c(d);
        auto control = small_control<da::CTRexDAControl>();
        control.tFDR = 1.5;
        control.rho_thresh_da = 2.0;
        EXPECT_EQ(refusal_text<da::CTRexDASelector>(c, control), "CTRexDASelector: tFDR must be in [0, 1]. Got: 1.5");
        EXPECT_TRUE(c.X_keeps_its_bits());
    }
}


/** @brief A design that the base refuses is found by the first pass of the normalizer, which runs behind the
 *  checks of the derived selector. So a wrong option of the derived selector stops in front of it. */
TEST(ConstructionChecks, AWrongDerivedOptionStopsInFrontOfADesignThatIsRefused) {
    const Data d;
    Copy c(d);
    c.X(3, 5) = ct::Scalar(std::numeric_limits<double>::quiet_NaN(), 1.0);
    auto control = small_control<tg::CTRexGVSControl>();
    control.corr_max = 1.5;
    const std::string text = refusal_text<tg::CTRexGVSSelector>(c, control);
    EXPECT_TRUE(starts_with(text, "CTRexGVSSelector: corr_max must be in (0, 1). Got: 1.5")) << text;

    // With a valid option the design is refused, under the name of the selector
    control.corr_max = 0.5;
    control.lambda2 = 0.1;
    const std::string design = refusal_text<tg::CTRexGVSSelector>(c, control);
    EXPECT_TRUE(starts_with(design, "CTRexGVSSelector: X(3, 5) is not finite")) << design;
}


/** @brief A selector that was built still resolves its control as before: prior groups set the method of
 *  T-Rex+DA, and a grid length of 0 stands for min(20, p). */
TEST(ConstructionChecks, ADerivedSelectorStillResolvesItsControl) {
    const Data d;
    {
        Copy c(d);
        auto control = small_control<da::CTRexDAControl>();
        control.da_method = da::DAMethod::BT;
        da::CTRexDASelector selector(c.X_map, c.y_map, control);
        selector.select();
        EXPECT_EQ(selector.get_da_method_used(), da::DAMethod::BT);
        EXPECT_EQ(selector.get_rho_grid().size(), 20) << "hc_grid_length = 0 stands for min(20, p)";
    }
    {
        Copy c(d);
        auto control = small_control<da::CTRexDAControl>();
        control.da_method = da::DAMethod::AR1;
        std::vector<Eigen::Index> level;
        for (Eigen::Index j = 0; j < 30; ++j) { level.push_back(j / 5); }
        control.prior_groups = {level};
        da::CTRexDASelector selector(c.X_map, c.y_map, control);
        selector.select();
        EXPECT_EQ(selector.get_da_method_used(), da::DAMethod::PRIOR_GROUPS) << "prior groups set the method";
    }
}

}  // namespace ctrex::test::ctrex_selector_methods
