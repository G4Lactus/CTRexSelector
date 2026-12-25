// The checks at construction: a derived selector refuses its options before X is claimed and normalized, so X
// keeps its bits, the checks of the base come first and cover the control in full, a solver of another
// selector is refused there, and a selector that was built resolves its control.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_datagen.hpp>
#include <cutils/logging/logger.hpp>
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

/** @brief The plain selector, T-Rex+DA and T-Rex+GVS with their controls and names. */
struct Plain {
    using Selector = tc::CTRexSelector;
    using Control = tc::CTRexControl;
    static constexpr const char* selector = "CTRexSelector";
};
struct DependencyAware {
    using Selector = da::CTRexDASelector;
    using Control = da::CTRexDAControl;
    static constexpr const char* selector = "CTRexDASelector";
};
struct Grouped {
    using Selector = tg::CTRexGVSSelector;
    using Control = tg::CTRexGVSControl;
    static constexpr const char* selector = "CTRexGVSSelector";
};

/** @brief Returns a small control that builds: T-Rex+GVS gets a fixed lambda2, so no cross-validation runs. */
template <class Kind>
typename Kind::Control valid_control() {
    auto control = small_control<typename Kind::Control>();
    if constexpr (std::is_same_v<typename Kind::Control, tg::CTRexGVSControl>) { control.lambda2 = 0.1; }
    return control;
}

/** @brief Expects that the selector of Kind refuses the control with @p expected behind its name, as a
 *  std::invalid_argument and nothing derived from it, and that X keeps its bits. */
template <class Kind>
void expect_refused(const Data& d, const typename Kind::Control& control, const std::string& expected) {
    Copy c(d);
    try {
        const typename Kind::Selector selector(c.X_map, c.y_map, control);
        ADD_FAILURE() << Kind::selector << " accepted a control that must be refused: " << expected;
    } catch (const std::exception& e) {
        EXPECT_EQ(std::string(e.what()), std::string(Kind::selector) + ": " + expected);
        EXPECT_EQ(typeid(e), typeid(std::invalid_argument)) << e.what();
    }
    EXPECT_TRUE(c.X_keeps_its_bits()) << Kind::selector << ": " << expected;
}

}  // namespace


/** @brief The claim of a selector is the address range of X: a second selector on a view that shares columns
 *  with a held design is refused, one on the columns beside it is built, and X is given back in the end. */
TEST(ConstructionChecks, ASelectorOnAViewThatSharesMemoryWithAHeldDesignIsRefused) {
    const Data d;
    Copy c(d);
    const Eigen::Index n = c.X.rows();
    Eigen::Map<Eigen::MatrixXcd> left(c.X.data(), n, 20);              // columns 0 to 19
    Eigen::Map<Eigen::MatrixXcd> overlap(c.X.data() + 10 * n, n, 20);  // columns 10 to 29
    Eigen::Map<Eigen::MatrixXcd> beside(c.X.data() + 20 * n, n, 10);   // columns 20 to 29
    const auto control = small_control<tc::CTRexControl>();
    {
        const tc::CTRexSelector first(left, c.y_map, control);
        try {
            const tc::CTRexSelector second(overlap, c.y_map, control);
            ADD_FAILURE() << "a selector was built on columns that a live selector holds";
        } catch (const std::logic_error& e) {
            EXPECT_TRUE(starts_with(e.what(), "CTRexSelector: the input matrix X is already held by another live "
                                              "CT-Rex selector or CT-solver, which preprocesses X in place, also "
                                              "through a view")) << e.what();
        }
        EXPECT_NO_THROW({ const tc::CTRexSelector third(beside, c.y_map, control); });
    }
    EXPECT_TRUE(c.X.isApprox(c.X_before, 1e-12));
    EXPECT_FALSE(ctrex::cutils::buffer_registry::is_claimed(
        c.X.data(), static_cast<std::size_t>(c.X.size()) * sizeof(ct::Scalar)));
}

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



/** @brief Every selector checks the fields of the base control that it reads, under its own name. Before, a
 *  threshold of NaN picked the first point of the voting grid, and the other four fields had no check. */
template <class Kind>
void expect_the_base_control_is_checked(const Data& d) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    auto control = valid_control<Kind>();

    control.opt_thresh = nan;
    expect_refused<Kind>(d, control, "opt_thresh must be in [0, 1]. Got: NaN");
    control.opt_thresh = 1.5;
    expect_refused<Kind>(d, control, "opt_thresh must be in [0, 1]. Got: 1.5");
    control.opt_thresh = -0.25;
    expect_refused<Kind>(d, control, "opt_thresh must be in [0, 1]. Got: -0.25");

    control = valid_control<Kind>();
    control.tloop_max_stagnant_steps = 0;
    expect_refused<Kind>(d, control, "tloop_max_stagnant_steps must be >= 1. Got: 0");

    control = valid_control<Kind>();
    control.solver_params.tol = 0.0;
    expect_refused<Kind>(d, control, "solver_params.tol must be positive and finite. Got: 0");
    control.solver_params.tol = inf;
    expect_refused<Kind>(d, control, "solver_params.tol must be positive and finite. Got: Inf");

    control = valid_control<Kind>();
    control.eps = -1e-9;
    expect_refused<Kind>(d, control, "eps must be positive and finite. Got: -1e-09");
    control.eps = nan;
    expect_refused<Kind>(d, control, "eps must be positive and finite. Got: NaN");

    // The bounds themselves build
    control = valid_control<Kind>();
    control.opt_thresh = 0.0;
    control.tloop_max_stagnant_steps = 1;
    Copy c(d);
    EXPECT_NO_THROW((typename Kind::Selector(c.X_map, c.y_map, control))) << Kind::selector;
}

TEST(ConstructionChecks, TheBaseControlIsCheckedInFull) {
    const Data d;
    expect_the_base_control_is_checked<Plain>(d);
    expect_the_base_control_is_checked<DependencyAware>(d);
    expect_the_base_control_is_checked<Grouped>(d);
}


/** @brief CTIENET and CTIENET_AUG need the groups of T-Rex+GVS. The plain selector and T-Rex+DA refuse them
 *  at construction with one text, also with groups in the solver parameters. Before, the dispatch refused
 *  them inside the first random experiment, and ran them when the groups were filled. */
template <class Kind>
void expect_a_grouped_solver_is_refused(const Data& d) {
    namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
    for (const auto& [type, name] : {std::pair{sd::CTSolverType::CTIENET, std::string("CTIENET")},
                                    std::pair{sd::CTSolverType::CTIENET_AUG, std::string("CTIENET_AUG")}}) {
        for (const bool with_groups : {false, true}) {
            auto control = valid_control<Kind>();
            control.solver_type = type;
            if (with_groups) { control.solver_params.groups = Eigen::VectorXi::LinSpaced(30, 0, 29) / 5; }
            expect_refused<Kind>(d, control, "solver_type = " + name +
                                 " needs a group assignment. Use CTRexGVSSelector with gvs_type = IEN.");
        }
    }
}

TEST(ConstructionChecks, ASolverOfAnotherSelectorIsRefusedAtConstruction) {
    const Data d;
    expect_a_grouped_solver_is_refused<Plain>(d);
    expect_a_grouped_solver_is_refused<DependencyAware>(d);
}


/** @brief T-Rex+GVS reads the lambda2 of its own control, so it does not check the one of the solver
 *  parameters: a negative value or a NaN there builds and changes no result. The plain selector and T-Rex+DA,
 *  whose elastic-net solvers read the field, refuse it under their names. */
TEST(ConstructionChecks, TheLambda2OfTheSolverParametersIsCheckedWhereItIsRead) {
    const Data d;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    auto run_grouped = [&](double solver_lambda2) {
        Copy c(d);
        auto control = valid_control<Grouped>();
        control.seed = 21;
        control.solver_params.lambda2 = solver_lambda2;
        tg::CTRexGVSSelector selector(c.X_map, c.y_map, control);
        return selector.select();
    };
    const tc::CTRexResult with_default = run_grouped(tc::sd::CTSolverParams{}.lambda2);
    for (const double value : {-1.0, nan}) {
        const tc::CTRexResult other = run_grouped(value);
        EXPECT_EQ(other.selected_indices, with_default.selected_indices);
        EXPECT_EQ(other.v_thresh, with_default.v_thresh);
        EXPECT_EQ(other.T_stop, with_default.T_stop);
    }

    auto plain = valid_control<Plain>();
    plain.solver_params.lambda2 = -1.0;
    expect_refused<Plain>(d, plain, "solver_params.lambda2 must be >= 0. Got: -1");
    auto aware = valid_control<DependencyAware>();
    aware.solver_params.lambda2 = nan;
    expect_refused<DependencyAware>(d, aware, "solver_params.lambda2 must be >= 0. Got: NaN");
}


/** @brief The warning about a stagnation stop that is switched off for a greedy solver is a warning and no
 *  progress line: it comes without verbose. The default (not set) gives none, and the switch mutes it. */
TEST(ConstructionChecks, TheStagnationWarningDoesNotWaitForVerbose) {
    namespace lg = ctrex::cutils::logging;
    namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
    const Data d;
    auto build = [&](bool set_off) {
        Copy c(d);
        auto control = valid_control<Plain>();
        control.solver_type = sd::CTSolverType::CTOMP;
        if (set_off) { control.tloop_stagnation_stop = false; }
        ASSERT_FALSE(control.verbose);
        const tc::CTRexSelector selector(c.X_map, c.y_map, control);
    };

    lg::ScopedWarningCollector collector;
    build(/*set_off=*/true);
    const std::vector<std::string> taken = collector.take();
    ASSERT_EQ(taken.size(), 1u);
    EXPECT_TRUE(starts_with(taken.front(), "CTRexSelector: tloop_stagnation_stop is disabled for a greedy solver."))
        << taken.front();

    build(/*set_off=*/false);
    EXPECT_TRUE(collector.take().empty()) << "the default keeps the stop on for a greedy solver";

    {
        const lg::ScopedWarningsOff quiet(true);
        build(/*set_off=*/true);
    }
    EXPECT_TRUE(collector.take().empty()) << "the switch mutes the warning";
}

}  // namespace ctrex::test::ctrex_selector_methods
