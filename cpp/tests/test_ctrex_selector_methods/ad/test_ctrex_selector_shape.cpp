// ===================================================================================
// test_ctrex_selector_shape.cpp
// ===================================================================================
/**
 * @file test_ctrex_selector_shape.cpp
 *
 * @brief The shape of the selectors: data and one control, with the target, the seed
 *        and the output as fields of the control.
 */
// ===================================================================================

#include <gtest/gtest.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <Eigen/Dense>

#include <cutils/datageneration/utils_datagen.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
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

/** @brief A run on its own copy of the data, so two runs never share a buffer. */
struct Copy {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    Eigen::Map<Eigen::MatrixXcd> X_map;
    Eigen::Map<Eigen::VectorXcd> y_map;
    explicit Copy(const Data& d)
        : X(d.X), y(d.y), X_map(X.data(), X.rows(), X.cols()), y_map(y.data(), y.size()) {}
};

/** @brief Returns a control of a small run without output; T-Rex+GVS gets a fixed lambda2. */
template <class Control>
Control small_control() {
    Control control;
    control.K = 10;
    control.max_dummy_multiplier = 2;
    control.verbose = false;
    if constexpr (std::same_as<Control, tg::CTRexGVSControl>) { control.lambda2 = 0.1; }
    return control;
}

/** @brief Returns the result of one run of Selector on a copy of the data. */
template <class Selector, class Control>
tc::CTRexResult run(const Data& d, const Control& control) {
    Copy c(d);
    Selector selector(c.X_map, c.y_map, control);
    return selector.select();
}

/** @brief Equal size and equal entries, without reading past a matrix of another size. */
bool same(const ct::MatrixXd& a, const ct::MatrixXd& b) {
    return a.rows() == b.rows() && a.cols() == b.cols() && a == b;
}

/** @brief Returns the text of the std::invalid_argument that the construction throws. */
template <class Selector, class Control>
std::string refusal_text(const Data& d, const Control& control) {
    Copy c(d);
    try {
        const Selector selector(c.X_map, c.y_map, control);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

/** @brief Exposes the seed that a selector took from its control. */
template <class Selector>
struct SeedProbe : Selector {
    using Selector::Selector;
    std::int64_t user_seed() const { return this->user_seed_; }
    std::uint64_t seed_base() const { return this->seed_base_; }
};

/** @brief Returns what one run of Selector writes to std::cout. */
template <class Selector, class Control>
std::string output_of(const Data& d, const Control& control) {
    Copy c(d);
    testing::internal::CaptureStdout();
    try {
        Selector selector(c.X_map, c.y_map, control);
        selector.select();
    } catch (...) {
        testing::internal::GetCapturedStdout();
        throw;
    }
    return testing::internal::GetCapturedStdout();
}

/** @brief The plain selector and its control. */
struct Plain {
    using Selector = tc::CTRexSelector;
    using Control = tc::CTRexControl;
    static constexpr const char* name = "Plain";
};

/** @brief T-Rex+DA and its control. */
struct DependencyAware {
    using Selector = da::CTRexDASelector;
    using Control = da::CTRexDAControl;
    static constexpr const char* name = "DependencyAware";
};

/** @brief T-Rex+GVS and its control. */
struct Grouped {
    using Selector = tg::CTRexGVSSelector;
    using Control = tg::CTRexGVSControl;
    static constexpr const char* name = "Grouped";
};

/** @brief Names a typed test by its selector. */
struct SelectorNames {
    template <class Kind>
    static std::string GetName(int) { return Kind::name; }
};

}  // namespace

/** @brief The tests that hold for every selector with its own control. */
template <class Kind>
class CTRexSelectorShape : public ::testing::Test {
protected:
    const Data d_;
};

using SelectorKinds = ::testing::Types<Plain, DependencyAware, Grouped>;
TYPED_TEST_SUITE(CTRexSelectorShape, SelectorKinds, SelectorNames);

// A derived control derives from CTRexControl without being it; the concept decides the guard of the
// plain selector, and compile_refusals/refused_control.cpp pins the guard with its text.
static_assert(tc::DerivedCTRexControl<da::CTRexDAControl>);
static_assert(tc::DerivedCTRexControl<tg::CTRexGVSControl>);
static_assert(!tc::DerivedCTRexControl<tc::CTRexControl>);
static_assert(!tc::DerivedCTRexControl<int>);

// The counts of the controls have the types of the real-valued reference, and the seeds are 64 bits wide.
static_assert(std::is_same_v<decltype(tc::CTRexControl::K), std::size_t>);
static_assert(std::is_same_v<decltype(tc::CTRexControl::max_dummy_multiplier), std::size_t>);
static_assert(std::is_same_v<decltype(tg::CTRexGVSControl::cv_n_lambda), Eigen::Index>);
static_assert(std::is_same_v<decltype(tc::CTRexControl::seed), std::int64_t>);
static_assert(std::is_same_v<decltype(tg::CTRexGVSControl::cv_seed), std::int64_t>);

/** @brief tFDR 0.1, seed -1 and verbose true in every control. */
TYPED_TEST(CTRexSelectorShape, TheControlHasTheDefaults) {
    const typename TypeParam::Control control;
    EXPECT_EQ(control.tFDR, 0.1);
    EXPECT_EQ(control.seed, -1);
    EXPECT_TRUE(control.verbose);
}

/** @brief The selector reads the target from its control: a target out of range is refused with its value. */
TYPED_TEST(CTRexSelectorShape, TheSelectorReadsTheTargetFromItsControl) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.tFDR = 1.5;
    const std::string text = refusal_text<Selector>(this->d_, control);
    EXPECT_NE(text.find("tFDR must be in [0, 1]. Got: 1.5"), std::string::npos) << text;
    control.tFDR = 0.2;
    EXPECT_EQ(refusal_text<Selector>(this->d_, control), "");
}

/** @brief The selector reads the seed from its control: all 64 bits arrive, and one seed gives one result. */
TYPED_TEST(CTRexSelectorShape, TheSelectorReadsTheSeedFromItsControl) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.tFDR = 0.2;
    control.seed = std::int64_t{5} + (std::int64_t{1} << 32);
    {
        Copy c(this->d_);
        const SeedProbe<Selector> probe(c.X_map, c.y_map, control);
        EXPECT_EQ(probe.user_seed(), control.seed);
        EXPECT_EQ(probe.seed_base(), static_cast<std::uint64_t>(control.seed));
    }
    const tc::CTRexResult first = run<Selector>(this->d_, control);
    const tc::CTRexResult again = run<Selector>(this->d_, control);
    EXPECT_TRUE(same(first.Phi_mat, again.Phi_mat));
    EXPECT_TRUE(same(first.FDP_hat_mat, again.FDP_hat_mat));
    EXPECT_EQ(first.selected_var, again.selected_var);

    control.seed = -1;
    Copy c(this->d_);
    const SeedProbe<Selector> unseeded(c.X_map, c.y_map, control);
    EXPECT_EQ(unseeded.user_seed(), -1);
}

/** @brief The selector reads the output from its control: no line to std::cout without verbose. */
TYPED_TEST(CTRexSelectorShape, TheSelectorReadsTheOutputFromItsControl) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    control.verbose = false;
    EXPECT_EQ(output_of<Selector>(this->d_, control), "");
    control.verbose = true;
    EXPECT_NE(output_of<Selector>(this->d_, control), "");
}

/** @brief Braces name the default control of the class, and the control can be left out. */
TYPED_TEST(CTRexSelectorShape, BracesNameTheDefaultControl) {
    using Selector = typename TypeParam::Selector;
    { Copy c(this->d_); EXPECT_NO_THROW(Selector(c.X_map, c.y_map, {})); }
    { Copy c(this->d_); EXPECT_NO_THROW(Selector(c.X_map, c.y_map)); }
}

/** @brief The base part of a derived control, passed with a cast, runs the plain selector with its fields. */
TEST(CTRexSelectorShapeOfTheBase, TheBasePartOfADerivedControlRunsThePlainSelector) {
    const Data d;
    auto plain_control = small_control<tc::CTRexControl>();
    plain_control.tFDR = 0.3;
    plain_control.seed = 5;
    auto gvs_control = small_control<tg::CTRexGVSControl>();
    gvs_control.tFDR = 0.3;
    gvs_control.seed = 5;

    const tc::CTRexResult plain = run<tc::CTRexSelector>(d, plain_control);
    const tc::CTRexResult from_gvs =
        run<tc::CTRexSelector>(d, static_cast<const tc::CTRexControl&>(gvs_control));
    EXPECT_TRUE(same(plain.Phi_mat, from_gvs.Phi_mat));
    EXPECT_TRUE(same(plain.FDP_hat_mat, from_gvs.FDP_hat_mat));
    EXPECT_EQ(plain.selected_var, from_gvs.selected_var);
    EXPECT_EQ(plain.v_thresh, from_gvs.v_thresh);
}

}  // namespace ctrex::test::ctrex_selector_methods
