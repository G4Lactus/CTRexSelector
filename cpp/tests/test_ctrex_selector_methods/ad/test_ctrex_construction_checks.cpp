// The checks at construction: a derived selector refuses its options before X is claimed and normalized, so X
// keeps its bits, the checks of the base come first and cover the control in full, a solver of another
// selector is refused there, and a selector that was built resolves its control.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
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
std::string refusal_text(Copy& c, const Control& control, double tFDR = 0.1) {
    try {
        const Selector selector(c.X_map, c.y_map, tFDR, control);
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
        const typename Kind::Selector selector(c.X_map, c.y_map, 0.1, control);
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
        const tc::CTRexSelector first(left, c.y_map, 0.1, control);
        try {
            const tc::CTRexSelector second(overlap, c.y_map, 0.1, control);
            ADD_FAILURE() << "a selector was built on columns that a live selector holds";
        } catch (const std::logic_error& e) {
            EXPECT_TRUE(starts_with(e.what(), "CTRexSelector: the input matrix X is already held by another live "
                                              "CT-Rex selector or CT-solver, which preprocesses X in place, also "
                                              "through a view")) << e.what();
        }
        EXPECT_NO_THROW({ const tc::CTRexSelector third(beside, c.y_map, 0.1, control); });
    }
    EXPECT_TRUE(c.X.isApprox(c.X_before, 1e-12));
    EXPECT_FALSE(ctrex::cutils::buffer_registry::is_claimed(
        c.X.data(), static_cast<std::size_t>(c.X.size()) * sizeof(ct::Scalar)));
}

/** @brief An option of a derived selector is refused before X is claimed and normalized: X keeps its bits,
 *  and its buffer is free for the next selector. A base that normalized X in place first would give it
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
                EXPECT_NO_THROW(da::CTRexDASelector(c.X_map, c.y_map, 0.1, small_control<da::CTRexDAControl>()))
                    << where << ": the buffer of X is free after the refusal";
            }

            // T-Rex+GVS: corr_max out of range, a lambda2 that is not finite, prior groups of another size, and
            // the two lambda2 rules of the IEN track on the EN track, beside a given lambda2 and without one
            for (int wrong = 0; wrong < 5; ++wrong) {
                Copy c(d);
                auto control = small_control<tg::CTRexGVSControl>();
                control.scaling_mode = mode;
                control.center = center;
                control.lambda2 = 0.1;
                if (wrong == 0) { control.corr_max = 1.5; }
                if (wrong == 1) { control.lambda2 = nan; }
                if (wrong == 2) { control.prior_groups = {0, 0, 1}; }
                if (wrong == 3) { control.lambda2_method = tg::GVSLambda2Method::CV_1SE_IEN_CCD; }
                if (wrong == 4) {
                    control.lambda2_method = tg::GVSLambda2Method::CV_MIN_IEN_CCD;
                    control.lambda2 = -1.0;
                }
                const std::string text = refusal_text<tg::CTRexGVSSelector>(c, control);
                EXPECT_TRUE(starts_with(text, "CTRexGVSSelector: ")) << where << ": " << text;
                if (wrong >= 3) {
                    EXPECT_EQ(text, "CTRexGVSSelector: the rules CV_1SE_IEN_CCD and CV_MIN_IEN_CCD of lambda2_method "
                                    "read the group structure and need gvs_type = IEN.") << where;
                }
                EXPECT_TRUE(c.X_keeps_its_bits()) << where << ", T-Rex+GVS, option " << wrong;
                auto valid = small_control<tg::CTRexGVSControl>();
                valid.lambda2 = 0.1;
                EXPECT_NO_THROW(tg::CTRexGVSSelector(c.X_map, c.y_map, 0.1, valid))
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
        control.rho_thresh_da = 2.0;
        EXPECT_EQ(refusal_text<da::CTRexDASelector>(c, control, 1.5),
                  "CTRexDASelector: tFDR must be in [0, 1]. Got: 1.5");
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
        da::CTRexDASelector selector(c.X_map, c.y_map, 0.1, control);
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
        da::CTRexDASelector selector(c.X_map, c.y_map, 0.1, control);
        selector.select();
        EXPECT_EQ(selector.get_da_method_used(), da::DAMethod::PRIOR_GROUPS) << "prior groups set the method";
    }
}



/** @brief Every selector checks the fields of the base control that it reads, under its own name. Without
 *  its check a threshold of NaN would pick the first point of the voting grid. */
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

    // The bounds themselves build
    control = valid_control<Kind>();
    control.opt_thresh = 0.0;
    control.tloop_max_stagnant_steps = 1;
    Copy c(d);
    EXPECT_NO_THROW((typename Kind::Selector(c.X_map, c.y_map, 0.1, control))) << Kind::selector;
}

TEST(ConstructionChecks, TheBaseControlIsCheckedInFull) {
    const Data d;
    expect_the_base_control_is_checked<Plain>(d);
    expect_the_base_control_is_checked<DependencyAware>(d);
    expect_the_base_control_is_checked<Grouped>(d);
}


/** @brief CTIENET and CTIENET_AUG need the groups of T-Rex+GVS. The plain selector and T-Rex+DA refuse them
 *  at construction with one text, not only in the dispatch of the first random experiment. */
template <class Kind>
void expect_a_grouped_solver_is_refused(const Data& d) {
    namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
    for (const auto& [type, name] : {std::pair{sd::CTSolverType::CTIENET, std::string("CTIENET")},
                                    std::pair{sd::CTSolverType::CTIENET_AUG, std::string("CTIENET_AUG")}}) {
        auto control = valid_control<Kind>();
        control.solver_type = type;
        expect_refused<Kind>(d, control, "solver_type = " + name +
                             " needs a group assignment. Use CTRexGVSSelector with gvs_type = IEN.");
    }
}

TEST(ConstructionChecks, ASolverOfAnotherSelectorIsRefusedAtConstruction) {
    const Data d;
    expect_a_grouped_solver_is_refused<Plain>(d);
    expect_a_grouped_solver_is_refused<DependencyAware>(d);
}


/** @brief The plain selector and T-Rex+DA, whose elastic-net solvers read the lambda2 of the solver
 *  parameters, refuse a negative value or a NaN under their names. T-Rex+GVS reads the lambda2 of its own
 *  control and refuses the two values with the name of that field. */
TEST(ConstructionChecks, TheLambda2OfTheSolverParametersIsCheckedWhereItIsRead) {
    const Data d;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (const auto& [value, text] : {std::pair{-1.0, std::string("-1")}, std::pair{nan, std::string("NaN")}}) {
        auto grouped = valid_control<Grouped>();
        grouped.solver_params.lambda2 = value;
        expect_refused<Grouped>(d, grouped, "solver_params.lambda2 is not read by T-Rex+GVS. Set lambda2 of its own "
                                "control: a value >= 0, or a negative one for the rule of lambda2_method. Got: "
                                "solver_params.lambda2 = " + text + ".");
    }

    auto plain = valid_control<Plain>();
    plain.solver_params.lambda2 = -1.0;
    expect_refused<Plain>(d, plain, "solver_params.lambda2 must be >= 0. Got: -1");
    auto aware = valid_control<DependencyAware>();
    aware.solver_params.lambda2 = nan;
    expect_refused<DependencyAware>(d, aware, "solver_params.lambda2 must be >= 0. Got: NaN");
}


/** @brief An infinite lambda2 of the solver parameters is refused by the plain selector and by T-Rex+DA, minus
 *  infinity as a negative value. X and y keep their bits. T-Rex+GVS does not read the field and refuses
 *  every value but the default. */
TEST(ConstructionChecks, AnInfiniteLambda2OfTheSolverParametersIsRefusedWhereItIsRead) {
    const Data d;
    const double inf = std::numeric_limits<double>::infinity();
    const auto check = [&]<class Kind>(const Kind&) {
        auto control = valid_control<Kind>();
        control.solver_params.lambda2 = inf;
        expect_refused<Kind>(d, control, "solver_params.lambda2 must be finite. Got: Inf");
        Copy c(d);
        EXPECT_THROW((typename Kind::Selector(c.X_map, c.y_map, 0.1, control)), std::invalid_argument)
            << Kind::selector;
        EXPECT_EQ(std::memcmp(c.y.data(), d.y.data(), static_cast<std::size_t>(d.y.size()) * sizeof(ct::Scalar)), 0);

        control.solver_params.lambda2 = -inf;
        expect_refused<Kind>(d, control, "solver_params.lambda2 must be >= 0. Got: -Inf");
        control.solver_params.lambda2 = 1e10;
        Copy large(d);
        EXPECT_NO_THROW((typename Kind::Selector(large.X_map, large.y_map, 0.1, control))) << Kind::selector;
    };
    check(Plain{});
    check(DependencyAware{});

    auto grouped = valid_control<Grouped>();
    grouped.solver_params.lambda2 = inf;
    expect_refused<Grouped>(d, grouped, "solver_params.lambda2 is not read by T-Rex+GVS. Set lambda2 of its own "
                            "control: a value >= 0, or a negative one for the rule of lambda2_method. Got: "
                            "solver_params.lambda2 = Inf.");
}


/** @brief A finite lambda2 whose product with n - 1 is not finite is refused at construction under ZSCORE, by all
 *  three selectors under the name of the field that each reads. Under L2 nothing is converted and it is taken. */
TEST(ConstructionChecks, ALambda2ThatOverflowsUnderZScoreIsRefused) {
    const Data d;
    const double large = 1e307;
    const auto check = [&]<class Kind>(const Kind&) {
        auto control = valid_control<Kind>();
        control.solver_params.lambda2 = large;
        Copy taken(d);
        EXPECT_NO_THROW((typename Kind::Selector(taken.X_map, taken.y_map, 0.1, control))) << Kind::selector;
        control.scaling_mode = dn::ScalingMode::ZSCORE;
        expect_refused<Kind>(
            d, control, "solver_params.lambda2 must be finite, also times n - 1 under ZSCORE. Got: 1e+307");
    };
    check(Plain{});
    check(DependencyAware{});

    auto grouped = valid_control<Grouped>();
    grouped.lambda2 = large;
    Copy taken(d);
    EXPECT_NO_THROW((tg::CTRexGVSSelector(taken.X_map, taken.y_map, 0.1, grouped)));
    grouped.scaling_mode = dn::ScalingMode::ZSCORE;
    expect_refused<Grouped>(d, grouped, "lambda2 must be finite, also times n - 1 under ZSCORE. Got: 1e+307");
}


/** @brief The plain selector and T-Rex+DA refuse a tie band of the solver parameters whose width is negative or
 *  not finite or whose floor lies outside [0, 1), also for a solver that does not read the band. T-Rex+GVS
 *  refuses the same values with its own text, because it does not read the two fields. */
TEST(ConstructionChecks, ATieBandOutOfRangeIsRefusedAtConstruction) {
    namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
    const Data d;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<std::pair<double, std::string>> bad_alphas{
        {-0.25, "-0.25"}, {nan, "NaN"}, {inf, "Inf"}, {-inf, "-Inf"}};
    const std::vector<std::pair<double, std::string>> bad_floors{
        {7.0, "7"}, {1.0, "1"}, {-0.1, "-0.1"}, {nan, "NaN"}, {inf, "Inf"}};
    const auto check = [&]<class Kind>(const Kind&) {
        for (const auto type : {sd::CTSolverType::CTLARS, sd::CTSolverType::CTOMP}) {
            auto control = valid_control<Kind>();
            control.solver_type = type;
            for (const auto& [value, number] : bad_alphas) {
                control.solver_params.exch_tie_alpha = value;
                expect_refused<Kind>(d, control,
                                     "solver_params.exch_tie_alpha must be >= 0 and finite. Got: " + number);
            }
            control.solver_params.exch_tie_alpha = 0.25;
            for (const auto& [value, number] : bad_floors) {
                control.solver_params.exch_tie_floor = value;
                expect_refused<Kind>(d, control, "solver_params.exch_tie_floor must be in [0, 1). Got: " + number);
            }
            control.solver_params.exch_tie_floor = 0.0;
            Copy c(d);
            EXPECT_NO_THROW((typename Kind::Selector(c.X_map, c.y_map, 0.1, control))) << Kind::selector;
        }
    };
    check(Plain{});
    check(DependencyAware{});

    auto grouped = valid_control<Grouped>();
    grouped.solver_params.exch_tie_alpha = -0.25;
    expect_refused<Grouped>(d, grouped, "solver_params.exch_tie_alpha is not read by T-Rex+GVS, which runs no greedy "
                            "solver. Got: -0.25.");
    grouped = valid_control<Grouped>();
    grouped.solver_params.exch_tie_floor = 7.0;
    expect_refused<Grouped>(d, grouped, "solver_params.exch_tie_floor is not read by T-Rex+GVS, which runs no greedy "
                            "solver. Got: 7.");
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
        const tc::CTRexSelector selector(c.X_map, c.y_map, 0.1, control);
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

/** @brief SKIPL warns once from a multiplier of 10 on, for a path solver without the stagnation stop. A smaller
 *  multiplier, the stop, a greedy solver (which has the stop by default) and STANDARD give no warning. */
TEST(ConstructionChecks, SkiplWarnsWhereTheTLoopRunsDeep) {
    namespace lg = ctrex::cutils::logging;
    using Solver = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch::CTSolverType;
    using Strategy = tc::LLoopStrategy;
    const Data d;
    auto warnings = [&](Strategy strategy, std::size_t multiplier, bool stop, Solver solver) {
        Copy c(d);
        auto control = valid_control<Plain>();
        control.lloop_strategy = strategy;
        control.max_dummy_multiplier = multiplier;
        if (stop) { control.tloop_stagnation_stop = true; }
        control.solver_type = solver;
        lg::ScopedWarningCollector collector;
        const tc::CTRexSelector selector(c.X_map, c.y_map, 0.1, control);
        return collector.take();
    };

    for (const std::size_t multiplier : {std::size_t{10}, std::size_t{20}}) {
        const std::vector<std::string> taken = warnings(Strategy::SKIPL, multiplier, /*stop=*/false, Solver::CTLARS);
        ASSERT_EQ(taken.size(), 1u) << multiplier;
        EXPECT_TRUE(starts_with(taken.front(), "CTRexSelector: lloop_strategy = SKIPL with max_dummy_multiplier = " +
                                                   std::to_string(multiplier) + " and without tloop_stagnation_stop"))
            << taken.front();
    }
    EXPECT_TRUE(warnings(Strategy::SKIPL, 9, /*stop=*/false, Solver::CTLARS).empty());
    EXPECT_TRUE(warnings(Strategy::SKIPL, 10, /*stop=*/true, Solver::CTLARS).empty());
    EXPECT_TRUE(warnings(Strategy::SKIPL, 10, /*stop=*/false, Solver::CTOMP).empty());
    EXPECT_TRUE(warnings(Strategy::STANDARD, 10, /*stop=*/false, Solver::CTLARS).empty());
}


namespace {
constexpr double pi = 3.14159265358979323846;

/** @brief A run of columns with one relative mean: its modulus is the level, a negative level turns the
 *  phase by pi, and spread phases walk once around the circle, so their means cancel. */
struct MeanBlock {
    Eigen::Index count;
    double level;
    bool spread = false;
};

/** @brief The data with every column of X centered and then given the relative mean of its block, exactly:
 *  a centered column of norm r takes the mean level * r / sqrt(n * (n - level^2)). */
Data with_relative_means(const Data& d, const std::vector<MeanBlock>& blocks) {
    Data out = d;
    const auto n = static_cast<double>(d.X.rows());
    Eigen::Index j = 0;
    for (const MeanBlock& block : blocks) {
        for (Eigen::Index c = 0; c < block.count; ++c, ++j) {
            out.X.col(j).array() -= out.X.col(j).mean();
            const double size = block.level * out.X.col(j).norm() / std::sqrt(n * (n - block.level * block.level));
            const double turn = static_cast<double>(c) / static_cast<double>(block.count);
            const double phase = block.spread ? 2.0 * pi * turn : 0.0;
            out.X.col(j).array() += size * std::polar(1.0, phase);
        }
    }
    if (j != d.X.cols()) { throw std::logic_error("with_relative_means: the blocks do not cover the columns"); }
    return out;
}

/** @brief The data with the columns of X centered, except the last ones, which stay as drawn. */
Data centered_but_the_last(const Data& d, Eigen::Index last) {
    Data out = d;
    for (Eigen::Index j = 0; j < d.X.cols() - last; ++j) { out.X.col(j).array() -= out.X.col(j).mean(); }
    return out;
}

/** @brief The data with a Fourier dictionary as X: atom j has the frequency j / grid. The grid of n rows
 *  holds the constant atom beside atoms of mean zero, a finer grid also holds atoms with a mean. */
Data dictionary(const Data& d, double grid) {
    Data out = d;
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
            out.X(i, j) = std::polar(1.0, 2.0 * pi * static_cast<double>(i * j) / grid);
        }
    }
    return out;
}

/** @brief The warnings of the construction of a selector. */
template <class Kind>
std::vector<std::string> warnings_of(const Data& data, bool center = false) {
    Copy c(data);
    auto control = valid_control<Kind>();
    control.center = center;
    ctrex::cutils::logging::ScopedWarningCollector collector;
    const typename Kind::Selector selector(c.X_map, c.y_map, 0.1, control);
    return collector.take();
}

const std::string mean_advice = " Set center = true if the model has an intercept.";

/** @brief The text of the warning about columns that carry a mean, behind the name of the selector. */
std::string mean_text(const std::string& typical, const std::string& common, const std::string& common_bound) {
    return ": center = false, and the columns of X carry a mean. Relative to the mean of a random column, the "
           "typical column has " + typical + " (warning above 2) and the average over the columns is " + common +
           " (warning above " + common_bound + "). Such columns correlate with each other through their mean, "
           "and the selection can exceed the target FDR." + mean_advice;
}

/** @brief The text of the warning about columns that are centered only in part. */
std::string part_text(const std::string& centered, const std::string& others, const std::string& first) {
    return ": center = false, and the columns of X are centered only in part: " + centered + " are and " + others +
           " are not (the first: column " + first + ", 0-based). In a dictionary whose atoms have such means by "
           "construction, nothing is to be done. In data that were centered in part, a constant offset in y can "
           "exceed the target FDR or lose the power: center the other columns as well, or set center = true if "
           "the model has an intercept.";
}

/** @brief Every selector warns once under its name about columns with a mean, and about a part of the
 *  columns that is not centered. Centering and the switch of the logger mute both. */
template <class Kind>
void expect_the_mean_warnings() {
    const Data d;
    const std::string name(Kind::selector);
    const Data with_a_mean = with_relative_means(d, {{30, 4.0}});
    const Data partly_centered = centered_but_the_last(d, 2);

    const std::vector<std::string> about_the_mean = warnings_of<Kind>(with_a_mean);
    ASSERT_EQ(about_the_mean.size(), 1u) << name;
    EXPECT_EQ(about_the_mean.front(), name + mean_text("4", "4", "0.75"));
    const std::vector<std::string> about_a_part = warnings_of<Kind>(partly_centered);
    ASSERT_EQ(about_a_part.size(), 1u) << name;
    EXPECT_EQ(about_a_part.front(), name + part_text("28", "2", "28"));

    EXPECT_TRUE(warnings_of<Kind>(with_a_mean, /*center=*/true).empty()) << name;
    EXPECT_TRUE(warnings_of<Kind>(partly_centered, /*center=*/true).empty()) << name;
    const ctrex::cutils::logging::ScopedWarningsOff quiet(true);
    EXPECT_TRUE(warnings_of<Kind>(with_a_mean).empty()) << name;
}

/** @brief Expects the one warning with this text from the plain selector, or none for an empty text. */
void expect_warning(const Data& data, const std::string& text, const char* what) {
    const std::vector<std::string> taken = warnings_of<Plain>(data);
    if (text.empty()) {
        EXPECT_TRUE(taken.empty()) << what << ": " << (taken.empty() ? "" : taken.front());
        return;
    }
    ASSERT_EQ(taken.size(), 1u) << what;
    EXPECT_EQ(taken.front(), "CTRexSelector" + text) << what;
}
}  // namespace

TEST(ConstructionChecks, ColumnsWithAMeanGiveAWarningWithoutCentering) {
    expect_the_mean_warnings<Plain>();
    expect_the_mean_warnings<DependencyAware>();
    expect_the_mean_warnings<Grouped>();
}

/** @brief The two statistics of the warning about columns with a mean, each on both sides of its bound.
 *  The typical column is the lower median of the moduli. The average over the columns sees a small common
 *  mean, and its bound rises to 3 / sqrt(q) for few columns. */
TEST(ConstructionChecks, TheMeanWarningReadsTheTypicalColumnAndTheCommonMean) {
    const Data d;
    const Data built = with_relative_means(d, {{10, 0.0}, {13, 2.5}, {7, -2.5}});
    const ct::VectorXcd means = dn::relative_column_means(built.X);
    for (const Eigen::Index j : {Eigen::Index{0}, Eigen::Index{10}, Eigen::Index{23}}) {
        EXPECT_LT(std::abs(means(j) - (j == 0 ? 0.0 : j == 10 ? 2.5 : -2.5)), 1e-12) << "column " << j;
    }

    // Means of opposite phases cancel in the average, a third is left: the typical column decides. The text
    // has three digits: 2.1234 and 2.1234 * (20 - 10) / 30 = 0.7078.
    expect_warning(with_relative_means(d, {{20, 1.9}, {10, -1.9}}), "", "typical column below 2");
    expect_warning(with_relative_means(d, {{20, 2.1234}, {10, -2.1234}}), mean_text("2.12", "0.708", "0.75"),
                   "typical column above 2");
    // 20 of 30 columns with a mean, and their average is 2.5 * (13 - 7) / 30
    expect_warning(built, mean_text("2.5", "0.5", "0.75"), "a majority with a mean");
    expect_warning(with_relative_means(d, {{16, 0.5, true}, {7, 2.5}, {7, -2.5}}), "", "a minority with a mean");

    // A common mean below the scatter of the typical column
    expect_warning(with_relative_means(d, {{30, 0.7}}), "", "common mean below 0.75");
    expect_warning(with_relative_means(d, {{30, 0.8}}), mean_text("0.8", "0.8", "0.75"), "common mean above 0.75");
    Data few = d;
    few.X = d.X.leftCols(4).eval();
    expect_warning(with_relative_means(few, {{4, 1.4}}), "", "four columns, below 3 / sqrt(4)");
    expect_warning(with_relative_means(few, {{4, 1.9}}), mean_text("1.9", "1.9", "1.5"), "four columns, above");
}

/** @brief Columns that share a factor have a large average mean in most data sets, also when the factor has
 *  the mean zero in expectation. No centering repairs that, so no warning comes: the average of the scaled
 *  columns is then a random column and not a nearly constant one. */
TEST(ConstructionChecks, ColumnsThatShareAFactorGiveNoMeanWarning) {
    const Data d;
    // Column 0 is the factor with the given relative mean, every other column is the factor plus half as much
    // of its own
    const auto sharing = [](const Data& data, double level) {
        const Eigen::Index p = data.X.cols();
        const Data base = with_relative_means(data, {{1, level}, {p - 1, 0.0}});
        Data shared = base;
        for (Eigen::Index j = 1; j < p; ++j) {
            shared.X.col(j) = base.X.col(0) + 0.5 * base.X.col(0).norm() / base.X.col(j).norm() * base.X.col(j);
        }
        return shared;
    };
    const auto average_column_level = [](const ct::MatrixXcd& X) {
        ct::VectorXcd average = ct::VectorXcd::Zero(X.rows());
        for (Eigen::Index j = 0; j < X.cols(); ++j) { average += X.col(j) / X.col(j).norm(); }
        return std::abs(average.sum()) / average.norm();
    };

    // A relative mean of 1.5, which a random column has in one draw of ten
    const Data shared = sharing(d, 1.5);
    const ct::VectorXcd means = dn::relative_column_means(shared.X);
    EXPECT_GT(std::abs(means.mean()), 1.2) << "far above the bound 0.75 of the average";
    EXPECT_LT(means.cwiseAbs().maxCoeff(), 2.0) << "the typical column stays below its bound";
    EXPECT_LT(average_column_level(shared.X), 2.0) << "the average column is no constant";
    expect_warning(shared, "", "a shared factor");
    // The same average mean as a common mean of every column: the average column is nearly constant
    expect_warning(with_relative_means(d, {{30, 1.3}}), mean_text("1.3", "1.3", "0.75"), "a common mean");

    // Four columns that share a factor beside a column of ones, which is left out of the average column
    Data five = d;
    five.X = d.X.leftCols(5).eval();
    Data beside_ones = sharing(five, 1.9);
    beside_ones.X.col(0) = beside_ones.X.col(4);
    beside_ones.X.col(4).setOnes();
    const ct::VectorXcd four_means = dn::relative_column_means(beside_ones.X.leftCols(4));
    EXPECT_GT(std::abs(four_means.mean()), 1.6) << "above the bound 3 / sqrt(4) of the average";
    EXPECT_LT(four_means.cwiseAbs().maxCoeff(), 2.0);
    EXPECT_LT(average_column_level(beside_ones.X.leftCols(4)), 2.5);
    EXPECT_GT(average_column_level(beside_ones.X), 3.3) << "with the column of ones it would count as constant";
    expect_warning(beside_ones, "", "a shared factor beside a column of ones");
}

/** @brief The warning about a part of the columns: a majority counts as centered, up to a relative mean of
 *  3e-3, and at least one other column is no constant. */
TEST(ConstructionChecks, AFewColumnsWithAMeanAmongCenteredOnesGiveAWarning) {
    const Data d;
    expect_warning(with_relative_means(d, {{28, 0.0}, {2, 2e-3}}), "", "every column below the line");
    expect_warning(with_relative_means(d, {{28, 0.0}, {2, 4e-3}}), part_text("28", "2", "28"), "two above the line");
    expect_warning(with_relative_means(d, {{3, 0.0}, {1, 1.0}, {26, 0.0}}), part_text("29", "1", "3"), "one column");
    expect_warning(with_relative_means(d, {{16, 0.0}, {14, 1.0, true}}), part_text("16", "14", "16"), "16 of 30");
    expect_warning(with_relative_means(d, {{15, 0.0}, {15, 1.0, true}}), "", "half is no majority");
}

/** @brief A constant column models an offset by itself and is judged by neither warning: it is no column
 *  with a mean beside centered ones, and it does not count in the typical column, in the average or in the
 *  number of columns. A column that is nearly constant is judged. */
TEST(ConstructionChecks, AConstantColumnIsNotJudgedByTheMeanWarnings) {
    const Data d;
    const double largest = std::sqrt(static_cast<double>(d.X.rows()));
    Data ones_beside_centered = with_relative_means(d, {{30, 0.0}});
    ones_beside_centered.X.col(7).setConstant(ct::Scalar(0.3, -2.0));
    expect_warning(ones_beside_centered, "", "a column of ones beside centered columns");
    // The warning names the column by its place in X, also behind a constant column
    Data ones_and_one_mean = with_relative_means(d, {{20, 0.0}, {1, 1.0}, {9, 0.0}});
    ones_and_one_mean.X.col(7).setConstant(ct::Scalar(0.3, -2.0));
    expect_warning(ones_and_one_mean, part_text("28", "1", "20"), "one column with a mean behind a constant one");
    expect_warning(with_relative_means(d, {{7, 0.0}, {1, 0.9 * largest}, {22, 0.0}}), part_text("29", "1", "7"),
                   "a nearly constant column beside centered ones");

    // Eight atoms of the orthogonal Fourier grid: the constant atom alone would give the average sqrt(80) / 8
    Data eight_atoms = dictionary(d, 80.0);
    eight_atoms.X = eight_atoms.X.leftCols(8).eval();
    expect_warning(eight_atoms, "", "eight atoms of the grid with the constant atom");

    // Without the constant column 9 columns are left: 6 of them with the mean 2.1 are the majority, and the
    // bound of the average is 3 / sqrt(9)
    Data ten = d;
    ten.X = d.X.leftCols(10).eval();
    Data judged = with_relative_means(ten, {{1, 0.0}, {3, 0.5, true}, {6, 2.1}});
    judged.X.col(0).setConstant(ct::Scalar(1.0, 0.0));
    expect_warning(judged, mean_text("2.1", "1.4", "1"), "nine columns are judged");
}

/** @brief No warning comes for random columns, for columns that the caller centered, also when z-scored and
 *  stored with three decimals, and for Fourier dictionaries with the constant atom. */
TEST(ConstructionChecks, RandomCenteredAndDictionaryColumnsGiveNoMeanWarning) {
    const Data d;
    expect_warning(d, "", "random columns");
    const Data centered = centered_but_the_last(d, 0);
    expect_warning(centered, "", "centered by the caller");
    Data three_decimals = centered;
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
        three_decimals.X.col(j) *= std::sqrt(static_cast<double>(d.X.rows() - 1)) / centered.X.col(j).norm();
        for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
            const ct::Scalar value = three_decimals.X(i, j);
            three_decimals.X(i, j) = {std::round(value.real() * 1e3) / 1e3, std::round(value.imag() * 1e3) / 1e3};
        }
    }
    expect_warning(three_decimals, "", "centered by the caller, three decimals");
    expect_warning(dictionary(d, 80.0), "", "orthogonal dictionary with the constant atom");
    expect_warning(dictionary(d, 160.0), "", "dictionary, two times oversampled");
    expect_warning(dictionary(d, 60.0), "", "dictionary, coarser than the rows");
}

namespace {

/** @brief The text of the warning about the residue of centered constant columns, behind the name of the selector. */
std::string residue_text(int count, Eigen::Index p, Eigen::Index first) {
    return ": center = false, and " + std::to_string(count) + " of " + std::to_string(p) + " columns of X have a norm "
           "of at most 2^-26 times the median norm (the first: column " + std::to_string(first) + ", 0-based). Such a "
           "column looks like a constant one that was centered before, or it stands in units that are much smaller, "
           "which needs nothing under L2 and ZSCORE. The rounding residue of a constant column runs as a column of "
           "the design, and with an offset in y the selection can then exceed the target FDR or lose the power. Drop "
           "such a residue, or set center = true and pass X and y as they were before the centering.";
}

/** @brief The warnings of a construction that speak of the median norm. Under NONE the norms give others beside. */
template <class Kind>
std::vector<std::string> residue_warnings(const Data& data, dn::ScalingMode mode) {
    Copy c(data);
    auto control = valid_control<Kind>();
    control.scaling_mode = mode;
    ctrex::cutils::logging::ScopedWarningCollector collector;
    const typename Kind::Selector selector(c.X_map, c.y_map, 0.1, control);
    std::vector<std::string> out;
    for (const std::string& text : collector.take()) {
        if (text.find("the median norm") != std::string::npos) { out.push_back(text); }
    }
    return out;
}

/** @brief Every selector names the residue of a centered constant column once, in every scaling mode, and says
 *  nothing about a column in other units above the bound. Real and complex data with n rows and p columns. */
template <class Kind>
void expect_the_residue_warning(Eigen::Index n, Eigen::Index p, bool real_valued) {
    datagen::SyntheticCCGConfig config;
    if (real_valued) { config.sd_xi = 0.0; }
    const auto drawn = datagen::generate_ccg_data(n, p, 77, config);
    Data raw;
    raw.X = drawn.X;
    raw.y = drawn.y;
    const std::string name(Kind::selector);
    const std::string where = name + ", n = " + std::to_string(n) + ", p = " + std::to_string(p) +
                              (real_valued ? ", real" : ", complex");
    using Texts = std::vector<std::string>;

    Data one = raw;
    one.X.col(7).setConstant(ct::Scalar(0.1, real_valued ? 0.0 : 0.7));
    Data two = one;
    two.X.col(12).setConstant(ct::Scalar(1234.567, 0.0));
    one = centered_but_the_last(one, 0);
    two = centered_but_the_last(two, 0);
    ASSERT_GT(one.X.col(7).norm(), 0.0) << where << ": the mean of the constant is rounded";
    ASSERT_GT(two.X.col(12).norm(), 0.0) << where << ": the mean of the constant is rounded";

    // Column 7 at a multiple of the median norm, the other columns as drawn
    ct::VectorXd norms = raw.X.colwise().norm().transpose();
    std::sort(norms.data(), norms.data() + p);
    const auto at = [&](double share) {
        Data out = raw;
        out.X.col(7) *= share * norms(p / 2) / raw.X.col(7).norm();
        return out;
    };
    for (const auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
        const std::string in_mode = where + ", scaling mode " + std::to_string(static_cast<int>(mode));
        EXPECT_EQ(residue_warnings<Kind>(one, mode), (Texts{name + residue_text(1, p, 7)})) << in_mode;
        EXPECT_EQ(residue_warnings<Kind>(two, mode), (Texts{name + residue_text(2, p, 7)})) << in_mode;
        EXPECT_EQ(residue_warnings<Kind>(at(0x1p-27), mode), (Texts{name + residue_text(1, p, 7)})) << in_mode;
        EXPECT_TRUE(residue_warnings<Kind>(at(0x1p-25), mode).empty()) << in_mode;
        EXPECT_TRUE(residue_warnings<Kind>(at(0x1p-20), mode).empty()) << in_mode;
        EXPECT_TRUE(residue_warnings<Kind>(raw, mode).empty()) << in_mode;
    }
}

}  // namespace

/** @brief Centering leaves the rounding residue of a constant column, which runs as a column of the design under
 *  center = false. The constructor names it, and it says nothing about ordinary data in mixed units. */
TEST(ConstructionChecks, TheResidueOfACenteredConstantColumnGivesAWarning) {
    for (const bool real_valued : {false, true}) {
        for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{30, 60}, {80, 30}}) {
            expect_the_residue_warning<Plain>(n, p, real_valued);
            expect_the_residue_warning<DependencyAware>(n, p, real_valued);
            expect_the_residue_warning<Grouped>(n, p, real_valued);
        }
    }

    // Of two columns the larger one is the measure, and one column alone has none
    const Data d;
    Data few = d;
    few.X = d.X.leftCols(2).eval();
    few.X.col(1) *= 1e-9;
    EXPECT_EQ(warnings_of<Plain>(few), (std::vector<std::string>{"CTRexSelector" + residue_text(1, 2, 1)}));
    few.X = d.X.leftCols(1) * 1e-12;
    EXPECT_TRUE(warnings_of<Plain>(few).empty());
}

}  // namespace ctrex::test::ctrex_selector_methods
