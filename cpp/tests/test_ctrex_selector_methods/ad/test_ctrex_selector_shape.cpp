// ===================================================================================
// test_ctrex_selector_shape.cpp
// ===================================================================================
/**
 * @file test_ctrex_selector_shape.cpp
 *
 * @brief The shape of the selectors: data, the target and one control, with the seed
 *        and the output as fields of the control, and the run state with its result,
 *        its getters, can_select() and restore().
 */
// ===================================================================================

#include <gtest/gtest.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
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
tc::CTRexResult run(const Data& d, double tFDR, const Control& control) {
    Copy c(d);
    Selector selector(c.X_map, c.y_map, tFDR, control);
    return selector.select();
}

/** @brief Equal size and equal entries, without reading past a matrix of another size. */
bool same(const ct::MatrixXd& a, const ct::MatrixXd& b) {
    return a.rows() == b.rows() && a.cols() == b.cols() && a == b;
}

/** @brief Equal size and equal entries of two selection indicators. */
bool same_indicator(const ct::VectorXi& a, const ct::VectorXi& b) {
    return a.size() == b.size() && (a.array() == b.array()).all();
}

/** @brief Expects two results to agree in every field. */
void expect_same_result(const tc::CTRexResult& a, const tc::CTRexResult& b) {
    EXPECT_TRUE(same_indicator(a.selected_var, b.selected_var));
    EXPECT_EQ(a.selected_indices, b.selected_indices);
    EXPECT_EQ(a.v_thresh, b.v_thresh);
    EXPECT_TRUE(same(a.R_mat, b.R_mat));
    EXPECT_EQ(a.T_stop, b.T_stop);
    EXPECT_EQ(a.T_star, b.T_star);
    EXPECT_EQ(a.num_dummies, b.num_dummies);
    EXPECT_EQ(a.dummy_multiplier_L, b.dummy_multiplier_L);
    EXPECT_TRUE(same(a.FDP_hat_mat, b.FDP_hat_mat));
    EXPECT_TRUE(same(a.Phi_mat, b.Phi_mat));
    EXPECT_TRUE(same(a.Phi_prime, b.Phi_prime));
    EXPECT_TRUE(same(a.voting_grid, b.voting_grid));
    EXPECT_EQ(a.mean_FDP_hat, b.mean_FDP_hat);
    EXPECT_EQ(a.sd_FDP_hat, b.sd_FDP_hat);
}

/** @brief Returns the text of the std::invalid_argument that the construction throws. */
template <class Selector, class Control>
std::string refusal_text(const Data& d, double tFDR, const Control& control) {
    Copy c(d);
    try {
        const Selector selector(c.X_map, c.y_map, tFDR, control);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

/** @brief A control with a field for the target FDR level. */
template <class Control>
concept HasATargetField = requires(Control control) { control.tFDR; };

/** @brief A selector that is built with braces in the place of the target. */
template <class Selector>
concept TakesBracesAsTheTarget =
    requires(Eigen::Map<Eigen::MatrixXcd>& X, const Eigen::Map<Eigen::VectorXcd>& y) { Selector(X, y, {}); };

/** @brief A selector that is built with braces in the place of the target and a control behind them. */
template <class Selector, class Control>
concept TakesBracesBeforeAControl =
    requires(Eigen::Map<Eigen::MatrixXcd>& X, const Eigen::Map<Eigen::VectorXcd>& y, const Control& control) {
        Selector(X, y, {}, control);
    };

/** @brief Exposes the seed that a selector took from its control. */
template <class Selector>
struct SeedProbe : Selector {
    using Selector::Selector;
    std::int64_t user_seed() const { return this->user_seed_; }
    std::uint64_t seed_base() const { return this->seed_base_; }
};

/** @brief Returns what one run of Selector writes to std::cout. */
template <class Selector, class Control>
std::string output_of(const Data& d, double tFDR, const Control& control) {
    Copy c(d);
    testing::internal::CaptureStdout();
    try {
        Selector selector(c.X_map, c.y_map, tFDR, control);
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
    static constexpr const char* selector = "CTRexSelector";
};

/** @brief T-Rex+DA and its control. */
struct DependencyAware {
    using Selector = da::CTRexDASelector;
    using Control = da::CTRexDAControl;
    static constexpr const char* name = "DependencyAware";
    static constexpr const char* selector = "CTRexDASelector";
};

/** @brief T-Rex+GVS and its control. */
struct Grouped {
    using Selector = tg::CTRexGVSSelector;
    using Control = tg::CTRexGVSControl;
    static constexpr const char* name = "Grouped";
    static constexpr const char* selector = "CTRexGVSSelector";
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

// The results form a hierarchy with a virtual destructor, and they keep their move operations.
static_assert(std::has_virtual_destructor_v<tc::CTRexResult>);
static_assert(std::has_virtual_destructor_v<da::CTRexDAResult>);
static_assert(std::has_virtual_destructor_v<tg::CTRexGVSResult>);
static_assert(std::is_nothrow_move_constructible_v<tc::CTRexResult>);
static_assert(std::is_nothrow_move_constructible_v<da::CTRexDAResult>);
static_assert(std::is_nothrow_move_constructible_v<tg::CTRexGVSResult>);
static_assert(std::is_nothrow_move_assignable_v<tc::CTRexResult>);

// The correlation grid of T-Rex+DA is an Eigen vector, as in the real-valued reference.
static_assert(std::is_same_v<decltype(da::CTRexDAResult::rho_grid), Eigen::VectorXd>);
static_assert(std::is_same_v<decltype(std::declval<const da::CTRexDASelector&>().get_rho_grid()),
                             const Eigen::VectorXd&>);

// rho_thresh without a selected cell is -2, as in the real-valued reference: a grid point is never negative.
static_assert(da::NO_RHO_THRESH == -2.0);

// The counts of the controls have the types of the real-valued reference, and the seeds are 64 bits wide.
static_assert(std::is_same_v<decltype(tc::CTRexControl::K), std::size_t>);
static_assert(std::is_same_v<decltype(tc::CTRexControl::max_dummy_multiplier), std::size_t>);
static_assert(std::is_same_v<decltype(tg::CTRexGVSControl::cv_n_lambda), Eigen::Index>);
static_assert(std::is_same_v<decltype(tc::CTRexControl::seed), std::int64_t>);
static_assert(std::is_same_v<decltype(tg::CTRexGVSControl::cv_seed), std::int64_t>);

/** @brief Seed -1 and verbose true in every control, and no control has a field for the target. */
TYPED_TEST(CTRexSelectorShape, TheControlHasTheDefaults) {
    const typename TypeParam::Control control;
    EXPECT_EQ(control.seed, -1);
    EXPECT_TRUE(control.verbose);
    EXPECT_FALSE(HasATargetField<typename TypeParam::Control>);
}

/** @brief The target is the third argument: a target out of range is refused with its value, and the selector
 *  keeps the one it was given. */
TYPED_TEST(CTRexSelectorShape, TheTargetIsTheThirdArgument) {
    using Selector = typename TypeParam::Selector;
    const auto control = small_control<typename TypeParam::Control>();
    const std::string text = refusal_text<Selector>(this->d_, 1.5, control);
    EXPECT_NE(text.find("tFDR must be in [0, 1]. Got: 1.5"), std::string::npos) << text;
    EXPECT_EQ(refusal_text<Selector>(this->d_, 0.2, control), "");
    for (const double target : {0.0, 0.05, 1.0}) {
        Copy c(this->d_);
        EXPECT_EQ(Selector(c.X_map, c.y_map, target, control).get_tFDR(), target);
    }
}

/** @brief The target has no default and is written as a number: a call without it, braces in its place and
 *  the control in its place do not compile. The control behind it can be left out or written as braces. */
TYPED_TEST(CTRexSelectorShape, TheTargetIsStatedAsANumber) {
    using Selector = typename TypeParam::Selector;
    using Control = typename TypeParam::Control;
    using X = Eigen::Map<Eigen::MatrixXcd>&;
    using Y = const Eigen::Map<Eigen::VectorXcd>&;
    EXPECT_FALSE((std::constructible_from<Selector, X, Y>)) << "the target has a default";
    EXPECT_FALSE((std::constructible_from<Selector, X, Y, Control>)) << "the control stands in the place of the target";
    EXPECT_FALSE(TakesBracesAsTheTarget<Selector>) << "braces would mean the target 0";
    EXPECT_FALSE((TakesBracesBeforeAControl<Selector, Control>));
    EXPECT_TRUE((std::constructible_from<Selector, X, Y, double>));
    EXPECT_TRUE((std::constructible_from<Selector, X, Y, int>)) << "the literal 0 is a number";
    EXPECT_TRUE((std::constructible_from<Selector, X, Y, double, Control>));
    { Copy c(this->d_); EXPECT_NO_THROW(Selector(c.X_map, c.y_map, 0.1, {})); }
    { Copy c(this->d_); EXPECT_NO_THROW(Selector(c.X_map, c.y_map, 0.1)); }
}

/** @brief The selector reads the seed from its control: all 64 bits arrive, and one seed gives one result. */
TYPED_TEST(CTRexSelectorShape, TheSelectorReadsTheSeedFromItsControl) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = std::int64_t{5} + (std::int64_t{1} << 32);
    {
        Copy c(this->d_);
        const SeedProbe<Selector> probe(c.X_map, c.y_map, 0.2, control);
        EXPECT_EQ(probe.user_seed(), control.seed);
        EXPECT_EQ(probe.seed_base(), static_cast<std::uint64_t>(control.seed));
    }
    const tc::CTRexResult first = run<Selector>(this->d_, 0.2, control);
    const tc::CTRexResult again = run<Selector>(this->d_, 0.2, control);
    EXPECT_TRUE(same(first.Phi_mat, again.Phi_mat));
    EXPECT_TRUE(same(first.FDP_hat_mat, again.FDP_hat_mat));
    EXPECT_EQ(first.selected_var, again.selected_var);

    control.seed = -1;
    Copy c(this->d_);
    const SeedProbe<Selector> unseeded(c.X_map, c.y_map, 0.2, control);
    EXPECT_EQ(unseeded.user_seed(), -1);
}

/** @brief The selector reads the output from its control: no line to std::cout without verbose. */
TYPED_TEST(CTRexSelectorShape, TheSelectorReadsTheOutputFromItsControl) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    control.verbose = false;
    EXPECT_EQ(output_of<Selector>(this->d_, 0.1, control), "");
    control.verbose = true;
    EXPECT_NE(output_of<Selector>(this->d_, 0.1, control), "");
}

// ========================================================================================
// The run state: the result, the getters, can_select() and restore()
// ========================================================================================

/** @brief Before select() the selector can run, its settings are readable and its result is empty. */
TYPED_TEST(CTRexSelectorShape, BeforeSelectTheResultIsEmpty) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    Copy c(this->d_);
    const Selector selector(c.X_map, c.y_map, 0.2, control);
    const tc::CTRexSelector& base = selector;

    EXPECT_TRUE(selector.can_select());
    EXPECT_EQ(selector.get_tFDR(), 0.2);
    EXPECT_EQ(selector.get_K(), control.K);
    EXPECT_EQ(selector.get_max_dummy_multiplier(), control.max_dummy_multiplier);
    EXPECT_EQ(selector.get_use_max_T_stop(), control.use_max_T_stop);
    EXPECT_FALSE(selector.get_tloop_stagnation_stop());

    // The normalization of the constructor: unit-L2 columns, no centering
    ASSERT_EQ(selector.get_X_scales().size(), this->d_.X.cols());
    ASSERT_EQ(selector.get_X_means().size(), this->d_.X.cols());
    for (Eigen::Index j = 0; j < this->d_.X.cols(); ++j) {
        EXPECT_DOUBLE_EQ(selector.get_X_scales()(j), this->d_.X.col(j).norm()) << "column " << j;
        EXPECT_EQ(selector.get_X_means()(j), ct::Scalar(0.0, 0.0)) << "column " << j;
    }
    EXPECT_EQ(selector.get_y_mean(), ct::Scalar(0.0, 0.0));

    expect_same_result(base.get_result(), tc::CTRexResult{});
    EXPECT_EQ(selector.get_selected_var().size(), 0);
    EXPECT_TRUE(selector.get_selected_indices().empty());
    EXPECT_EQ(selector.get_num_selected(), 0u);
    EXPECT_EQ(selector.get_num_dummies(), 0u);
    EXPECT_EQ(selector.get_dummy_multiplier_L(), 0u);
    EXPECT_EQ(selector.get_T_stop(), 0u);
    EXPECT_EQ(selector.get_T_star(), 0u);
    EXPECT_EQ(selector.get_v_thresh(), 0.0);
    EXPECT_EQ(selector.get_voting_grid().size(), 0);
    EXPECT_EQ(selector.get_FDP_hat_mat().size(), 0);
    EXPECT_EQ(selector.get_Phi_mat().size(), 0);
    EXPECT_EQ(selector.get_R_mat().size(), 0);
    EXPECT_EQ(selector.get_Phi_prime().size(), 0);
    EXPECT_EQ(selector.get_mean_FDP_hat(), 0.0);
    EXPECT_EQ(selector.get_sd_FDP_hat(), 0.0);
}

/** @brief select() stores what it returns: get_result() and the getters give the same fields. */
TYPED_TEST(CTRexSelectorShape, SelectStoresItsResult) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    Copy c(this->d_);
    Selector selector(c.X_map, c.y_map, 0.2, control);
    const tc::CTRexResult returned = selector.select();
    const tc::CTRexSelector& base = selector;

    EXPECT_FALSE(selector.can_select());
    expect_same_result(base.get_result(), returned);
    // A derived selector hides get_result() with its own result type, which holds the same base part
    expect_same_result(selector.get_result(), returned);

    EXPECT_TRUE(same_indicator(selector.get_selected_var(), returned.selected_var));
    EXPECT_EQ(selector.get_selected_indices(), returned.selected_indices);
    EXPECT_EQ(selector.get_num_selected(), returned.selected_indices.size());
    EXPECT_EQ(selector.get_num_dummies(), returned.num_dummies);
    EXPECT_EQ(selector.get_dummy_multiplier_L(), returned.dummy_multiplier_L);
    EXPECT_EQ(selector.get_T_stop(), returned.T_stop);
    EXPECT_EQ(selector.get_T_star(), returned.T_star);
    EXPECT_EQ(selector.get_v_thresh(), returned.v_thresh);
    EXPECT_TRUE(same(selector.get_voting_grid(), returned.voting_grid));
    EXPECT_TRUE(same(selector.get_FDP_hat_mat(), returned.FDP_hat_mat));
    EXPECT_TRUE(same(selector.get_Phi_mat(), returned.Phi_mat));
    EXPECT_TRUE(same(selector.get_R_mat(), returned.R_mat));
    EXPECT_TRUE(same(selector.get_Phi_prime(), returned.Phi_prime));
    EXPECT_EQ(selector.get_mean_FDP_hat(), returned.mean_FDP_hat);
    EXPECT_EQ(selector.get_sd_FDP_hat(), returned.sd_FDP_hat);

    // The fields agree with each other
    EXPECT_EQ(returned.selected_indices, tc::selected_indices_of(returned.selected_var));
    EXPECT_EQ(static_cast<Eigen::Index>(returned.selected_indices.size()), returned.selected_var.sum());
    EXPECT_EQ(returned.num_dummies, returned.dummy_multiplier_L * static_cast<std::size_t>(this->d_.X.cols()));
    EXPECT_EQ(static_cast<std::size_t>(returned.Phi_mat.rows()), returned.T_stop);
}

/** @brief The selection is taken at T_star: the cell (T_star, v_thresh) of R_mat counts the selected
 *  variables. Without a feasible cell T_star is 0, v_thresh is 1 and nothing is selected. */
TYPED_TEST(CTRexSelectorShape, TheSelectionIsTakenAtTStar) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    const tc::CTRexResult result = run<Selector>(this->d_, 0.2, control);

    if (result.T_star == 0) {
        EXPECT_EQ(result.v_thresh, 1.0);
        EXPECT_TRUE(result.selected_indices.empty());
        return;
    }
    // The last T row is dropped when the T-loop ran, so the selection lies before T_stop
    EXPECT_LE(result.T_star, result.T_stop > 1 ? result.T_stop - 1 : 1u);
    Eigen::Index level = -1;
    for (Eigen::Index v = 0; v < result.voting_grid.size(); ++v) {
        if (result.voting_grid(v) == result.v_thresh) { level = v; }
    }
    ASSERT_GE(level, 0) << "v_thresh is a point of the voting grid";
    const auto row = static_cast<Eigen::Index>(result.T_star) - 1;
    ASSERT_LT(row, result.R_mat.rows());
    EXPECT_EQ(result.R_mat(row, level), static_cast<double>(result.selected_indices.size()));
}

/** @brief The plain selector selects the variables whose occurrence at T_star exceeds v_thresh. */
TEST(CTRexSelectorShapeOfTheBase, TheSelectedVariablesExceedTheThresholdAtTStar) {
    const Data d;
    auto control = small_control<tc::CTRexControl>();
    control.seed = 5;
    const tc::CTRexResult result = run<tc::CTRexSelector>(d, 0.2, control);
    ASSERT_GT(result.selected_indices.size(), 0u) << "the design has a strong signal";
    ASSERT_GE(result.T_star, 1u);
    const auto row = static_cast<Eigen::Index>(result.T_star) - 1;
    for (Eigen::Index j = 0; j < result.selected_var.size(); ++j) {
        EXPECT_EQ(result.selected_var(j) == 1, result.Phi_mat(row, j) > result.v_thresh) << "variable " << j;
    }
}

/** @brief A selector runs once: a second select() throws and leaves the stored result as it is. */
TYPED_TEST(CTRexSelectorShape, ASecondSelectThrowsAndKeepsTheResult) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    Copy c(this->d_);
    Selector selector(c.X_map, c.y_map, 0.1, control);
    const tc::CTRexResult returned = selector.select();
    EXPECT_THROW(selector.select(), std::logic_error);
    EXPECT_FALSE(selector.can_select());
    expect_same_result(selector.get_result(), returned);
}

/** @brief restore() gives X back before a run and retires the selector, and it is a no-op after a run. */
TYPED_TEST(CTRexSelectorShape, RestoreGivesXBackAndRetiresTheSelector) {
    using Selector = typename TypeParam::Selector;
    auto control = small_control<typename TypeParam::Control>();
    control.seed = 5;
    {
        Copy c(this->d_);
        Selector selector(c.X_map, c.y_map, 0.1, control);
        ASSERT_FALSE(c.X.isApprox(this->d_.X, 1e-12)) << "normalized in place";
        selector.restore();
        EXPECT_TRUE(c.X.isApprox(this->d_.X, 1e-12)) << "restore() gives X back";
        EXPECT_FALSE(selector.can_select());
        EXPECT_NO_THROW(selector.restore()) << "idempotent";

        std::string text;
        try {
            selector.select();
        } catch (const std::logic_error& e) {
            text = e.what();
        }
        EXPECT_NE(text.find("restore() gave X back before select() ran"), std::string::npos) << text;
        expect_same_result(static_cast<const tc::CTRexSelector&>(selector).get_result(), tc::CTRexResult{});

        // The claim on the buffer is released: a new selector takes the same X
        EXPECT_NO_THROW(Selector(c.X_map, c.y_map, 0.1, control));
    }
    {
        Copy c(this->d_);
        Selector selector(c.X_map, c.y_map, 0.1, control);
        const tc::CTRexResult returned = selector.select();
        const ct::MatrixXcd X_after = c.X;
        EXPECT_NO_THROW(selector.restore()) << "a no-op after select()";
        EXPECT_EQ(c.X, X_after);
        expect_same_result(selector.get_result(), returned);
    }
}

/** @brief A check of the base answers under the name of the selector that was built, not under its own. */
TYPED_TEST(CTRexSelectorShape, ACheckOfTheBaseNamesTheSelectorThatWasBuilt) {
    using Selector = typename TypeParam::Selector;
    using Control = typename TypeParam::Control;
    const std::string who = std::string(TypeParam::selector) + ": ";
    const auto text_of = [](auto&& call) -> std::string {
        try {
            call();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "(no exception)";
    };
    const auto starts_with = [](const std::string& text, const std::string& head) {
        return text.compare(0, head.size(), head) == 0;
    };

    // Fields of the base control
    auto control = small_control<Control>();
    control.K = 1;
    EXPECT_EQ((refusal_text<Selector, Control>(this->d_, 0.1, control)), who + "K must be >= 2. Got: 1");
    control = small_control<Control>();
    EXPECT_EQ((refusal_text<Selector, Control>(this->d_, 1.5, control)), who + "tFDR must be in [0, 1]. Got: 1.5");

    // The data: a y of another length, and an entry of y and of X that is not finite
    const double nan = std::numeric_limits<double>::quiet_NaN();
    {
        Copy c(this->d_);
        ct::VectorXcd y_short = c.y.head(c.y.size() - 1);
        Eigen::Map<Eigen::VectorXcd> y_short_map(y_short.data(), y_short.size());
        EXPECT_EQ(text_of([&] { Selector selector(c.X_map, y_short_map, 0.1, small_control<Control>()); }),
                  who + "y must have one entry per row of X. Got: 79 entries and 80 rows.");
    }
    {
        Copy c(this->d_);
        c.y(2) = ct::Scalar(0.0, nan);
        EXPECT_EQ(text_of([&] { Selector selector(c.X_map, c.y_map, 0.1, small_control<Control>()); }),
                  who + "y(2) is not finite (NaN or Inf in the real or imaginary part; 0-based index).");
    }
    {
        Copy c(this->d_);
        c.X(3, 5) = ct::Scalar(nan, 1.0);
        const std::string text = text_of([&] { Selector selector(c.X_map, c.y_map, 0.1, small_control<Control>()); });
        EXPECT_TRUE(starts_with(text, who + "X(3, 5)")) << text;
    }

    // The run state: X held by a live selector, and a second select()
    Copy c(this->d_);
    Selector selector(c.X_map, c.y_map, 0.1, small_control<Control>());
    const std::string held = text_of([&] { Selector second(c.X_map, c.y_map, 0.1, small_control<Control>()); });
    EXPECT_TRUE(starts_with(held, who + "the input matrix X is already held by another live")) << held;
    selector.select();
    const std::string again = text_of([&] { selector.select(); });
    EXPECT_TRUE(starts_with(again, who + "select(): this selector has run already")) << again;
}

/** @brief The base part of a derived control, passed with a cast, runs the plain selector with its fields. */
TEST(CTRexSelectorShapeOfTheBase, TheBasePartOfADerivedControlRunsThePlainSelector) {
    const Data d;
    auto plain_control = small_control<tc::CTRexControl>();
    plain_control.seed = 5;
    // The one field of the base in which a CTRexGVSControl has a default of its own
    plain_control.solver_type = tc::sd::CTSolverType::CTENET;
    auto gvs_control = small_control<tg::CTRexGVSControl>();
    gvs_control.seed = 5;

    const tc::CTRexResult plain = run<tc::CTRexSelector>(d, 0.3, plain_control);
    const tc::CTRexResult from_gvs =
        run<tc::CTRexSelector>(d, 0.3, static_cast<const tc::CTRexControl&>(gvs_control));
    EXPECT_TRUE(same(plain.Phi_mat, from_gvs.Phi_mat));
    EXPECT_TRUE(same(plain.FDP_hat_mat, from_gvs.FDP_hat_mat));
    EXPECT_EQ(plain.selected_var, from_gvs.selected_var);
    EXPECT_EQ(plain.v_thresh, from_gvs.v_thresh);
}

}  // namespace ctrex::test::ctrex_selector_methods
