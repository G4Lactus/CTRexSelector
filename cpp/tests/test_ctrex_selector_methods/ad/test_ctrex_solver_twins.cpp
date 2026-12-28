// The solvers inside the selectors. The native elastic nets and their wrappers by row augmentation select alike,
// one field of the control names the solver of T-Rex+GVS, its tolerance reaches the solver, and T-Rex+GVS refuses
// a value in a field of the base control that it does not read.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_da/ctrex_da.hpp>
#include <ctrex_selector_methods/ad/ctrex_gvs/ctrex_gvs.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_solver_dispatch.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace bufreg = ctrex::cutils::buffer_registry;
namespace ct = ctrex::cutils::types;
namespace da = ctrex::ctrex_selector_methods::ad::ctrex_da;
namespace er = ctrex::ctrex_selector_methods::ad::ctrex_utils;
namespace fx = ctrex::test::support;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::cutils::logging;
namespace rnd = ctrex::cutils::random;
namespace sd = ctrex::ctrex_selector_methods::ad::ctrex_utils::solver_dispatch;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace tg = ctrex::ctrex_selector_methods::ad::ctrex_gvs;
using ctrex::ctsolvers::ad::CTSolverBase;
using ctrex::cutils::datageneration::dummygen::DummyDistribution;
using sd::CTSolverType;

namespace ctrex::test::ctrex_selector_methods {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

constexpr double inf_value = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr double default_tolerance = std::numeric_limits<double>::epsilon();

// ------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------

/** @brief A design, a response and the group of every column. */
struct Data {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    std::vector<Eigen::Index> groups;
};

/** @brief Neighbouring columns share a complex Gaussian factor and carry noise of their own of the size @p own.
 *  All entries have a small offset. The response holds the noise and an offset alone. */
Data correlated_columns(Eigen::Index n, Eigen::Index p, Eigen::Index group_size, double own, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    rnd::Normal normal;
    const Eigen::Index num_groups = (p + group_size - 1) / group_size;
    ct::MatrixXcd factors(n, num_groups);
    for (Eigen::Index m = 0; m < num_groups; ++m) {
        for (Eigen::Index i = 0; i < n; ++i) { factors(i, m) = fx::draw_complex(normal, gen); }
    }
    Data d{ct::MatrixXcd(n, p), ct::VectorXcd(n), {}};
    for (Eigen::Index j = 0; j < p; ++j) {
        d.groups.push_back(j / group_size);
        for (Eigen::Index i = 0; i < n; ++i) {
            d.X(i, j) = factors(i, j / group_size) + fx::draw_complex(normal, gen, own) + ct::Scalar(0.1, -0.1);
        }
    }
    for (Eigen::Index i = 0; i < n; ++i) { d.y(i) = fx::draw_complex(normal, gen) + ct::Scalar(0.4, -0.2); }
    return d;
}

/** @brief Data for T-Rex+GVS: strongly correlated groups, and every column of the groups 0 and 2 is active. */
Data grouped_data(Eigen::Index n, Eigen::Index p, Eigen::Index group_size, std::uint64_t seed) {
    Data d = correlated_columns(n, p, group_size, /*own=*/0.5, seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (d.groups[static_cast<std::size_t>(j)] == 0) { d.y += ct::Scalar(0.4, 0.3) * d.X.col(j); }
        if (d.groups[static_cast<std::size_t>(j)] == 2) { d.y -= ct::Scalar(0.2, 0.5) * d.X.col(j); }
    }
    return d;
}

/** @brief The grouped data of the tests that run one data set: n = 60 and six groups of four columns. */
Data small_grouped_data() { return grouped_data(60, 24, 4, 2); }

/** @brief Data for the other two selectors, n = 80 and p = 25: weakly correlated groups of five columns, and one
 *  active column in each of the groups 0, 2 and 4. */
Data weakly_correlated_data(std::uint64_t seed) {
    Data d = correlated_columns(80, 25, 5, /*own=*/2.0, seed);
    d.y += ct::Scalar(0.9, 0.7) * d.X.col(1) + ct::Scalar(0.1, 0.7) * d.X.col(11) - ct::Scalar(0.7, -0.7) * d.X.col(21);
    return d;
}

// ------------------------------------------------------------------------------------------------
// Runs
// ------------------------------------------------------------------------------------------------

/** @brief What a selector handed to one solver, read from the solver when it was built. */
struct SolverRecord {
    std::string name;          // the type of the solver
    double tolerance{};
    double lambda2{-1.0};      // -1 for a solver without one
    double exch_tie_alpha{};
    double exch_tie_floor{};
    std::size_t num_groups{};  // 0 for a solver without groups
    bool precentered{};
    std::mt19937 tie_engine;

    bool operator==(const SolverRecord&) const = default;
};

/** @brief Reads the protected settings of a solver. */
struct SolverSettings : CTSolverBase {
    static double tolerance(const CTSolverBase& solver) { return solver.*(&SolverSettings::eps_); }
    static double alpha(const CTSolverBase& solver) { return solver.*(&SolverSettings::exch_tie_alpha_); }
    static double floor(const CTSolverBase& solver) { return solver.*(&SolverSettings::exch_tie_floor_); }
    static bool precentered(const CTSolverBase& solver) { return solver.*(&SolverSettings::precentered_); }
};

/** @brief Returns the record of a solver. */
SolverRecord record_of(const CTSolverBase& solver) {
    SolverRecord record;
    record.name = solver.solver_type_to_string();
    record.tolerance = SolverSettings::tolerance(solver);
    record.exch_tie_alpha = SolverSettings::alpha(solver);
    record.exch_tie_floor = SolverSettings::floor(solver);
    record.precentered = SolverSettings::precentered(solver);
    record.tie_engine = solver.get_rng();
    const auto read_penalty = [&]<class Solver>(const Solver* typed) {
        if (typed == nullptr) { return; }
        record.lambda2 = typed->get_lambda2();
        if constexpr (requires { typed->get_num_groups(); }) { record.num_groups = typed->get_num_groups(); }
    };
    read_penalty(dynamic_cast<const lars::CTSolverENET*>(&solver));
    read_penalty(dynamic_cast<const lars::CTSolverENETAug*>(&solver));
    read_penalty(dynamic_cast<const lars::CTSolverIENET*>(&solver));
    read_penalty(dynamic_cast<const lars::CTSolverIENETAug*>(&solver));
    return record;
}

/** @brief A runner that records every solver it builds. The experiments of the tests run in sequence. */
class RecordingRunner : public er::ExperimentRunner {
public:
    using er::ExperimentRunner::ExperimentRunner;

    std::vector<SolverRecord> records;

protected:
    std::unique_ptr<CTSolverBase> make_solver(int k) override {
        auto solver = er::ExperimentRunner::make_solver(k);
        records.push_back(record_of(*solver));
        return solver;
    }
};

/** @brief A selector with a RecordingRunner in the place of its runner, with the same settings. */
template <class Selector>
class Recorded : public Selector {
public:
    template <class Control>
    Recorded(MatMap& X, const VecMap& y, const Control& control) : Selector(X, y, control) {
        const tc::CTRexControl& resolved = this->ctrex_control_;
        auto runner = std::make_unique<RecordingRunner>(static_cast<int>(resolved.K), this->p_, resolved.eps);
        runner->set_thread_options(this->runner_->get_max_outer_threads(), this->runner_->get_max_inner_threads());
        runner->set_tie_seed_base(this->runner_->get_tie_seed_base());
        runner->set_precentered(this->runner_->get_precentered());
        runner->set_solver_spec(resolved.solver_type, resolved.solver_params);
        recording_runner_ = runner.get();
        this->runner_ = std::move(runner);
    }

    /** @brief Returns the name of the solver type in the resolved control. */
    std::string solver_type() const { return sd::solver_type_name(this->ctrex_control_.solver_type); }

    /** @brief Returns the records of the solvers, in the order in which they were built. */
    const std::vector<SolverRecord>& records() const { return recording_runner_->records; }

    /** @brief Returns the dummies of the last L iteration, one block per experiment. */
    const std::vector<ct::MatrixXcd>& dummies() const { return this->runner_->get_dummy_blocks(); }

private:
    RecordingRunner* recording_runner_;
};

/** @brief The three selectors with their controls and results, and the name in front of their texts. The first
 *  two also carry the name of a typed test. */
struct Plain {
    using Selector = tc::CTRexSelector;
    using Control = tc::CTRexControl;
    using Result = tc::CTRexResult;
    static constexpr const char* name = "Plain";
    static constexpr const char* selector = "CTRexSelector";
};
struct DependencyAware {
    using Selector = da::CTRexDASelector;
    using Control = da::CTRexDAControl;
    using Result = da::CTRexDAResult;
    static constexpr const char* name = "DependencyAware";
    static constexpr const char* selector = "CTRexDASelector";
};
struct Grouped {
    using Selector = tg::CTRexGVSSelector;
    using Control = tg::CTRexGVSControl;
    using Result = tg::CTRexGVSResult;
    static constexpr const char* selector = "CTRexGVSSelector";
};

/** @brief A copy of the data with its maps, so two runs never share a buffer, and the data as they were. */
struct Copy {
    ct::MatrixXcd X;
    ct::VectorXcd y;
    const ct::MatrixXcd X_before;
    const ct::VectorXcd y_before;
    MatMap X_map;
    VecMap y_map;
    explicit Copy(const Data& d)
        : X(d.X), y(d.y), X_before(d.X), y_before(d.y), X_map(X.data(), X.rows(), X.cols()),
          y_map(y.data(), y.size()) {}

    // The maps point into the members
    Copy(const Copy&) = delete;
    Copy& operator=(const Copy&) = delete;
};

/** @brief A finished run: the result of the selector, its solvers and its dummies. */
template <class Kind>
struct FinishedRun {
    typename Kind::Result result;
    std::vector<SolverRecord> solvers;
    std::vector<ct::MatrixXcd> dummies;
};

/** @brief Returns whether two matrices have one shape and the same bits. */
template <class Matrix>
bool same_bits(const Matrix& a, const Matrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) { return false; }
    return a.size() == 0 ||
           std::memcmp(a.data(), b.data(), static_cast<std::size_t>(a.size()) * sizeof(typename Matrix::Scalar)) == 0;
}

/** @brief Returns whether two numbers have the same bits. */
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

/** @brief Returns whether two lists of matrices agree in their length and bit for bit. */
template <class Matrix>
bool same_bits(const std::vector<Matrix>& a, const std::vector<Matrix>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const Matrix& left, const Matrix& right) { return same_bits(left, right); });
}

/** @brief Expects that two results agree bit for bit in every field of the plain selector. */
void expect_same_result(const tc::CTRexResult& a, const tc::CTRexResult& b) {
    EXPECT_EQ(a.selected_indices, b.selected_indices);
    EXPECT_TRUE(same_bits(a.selected_var, b.selected_var));
    EXPECT_EQ(a.T_stop, b.T_stop);
    EXPECT_EQ(a.T_star, b.T_star);
    EXPECT_EQ(a.num_dummies, b.num_dummies);
    EXPECT_EQ(a.dummy_multiplier_L, b.dummy_multiplier_L);
    EXPECT_TRUE(same_bits(a.v_thresh, b.v_thresh)) << a.v_thresh << " and " << b.v_thresh;
    EXPECT_TRUE(same_bits(a.Phi_mat, b.Phi_mat)) << "the votes at every T";
    EXPECT_TRUE(same_bits(a.Phi_prime, b.Phi_prime));
    EXPECT_TRUE(same_bits(a.FDP_hat_mat, b.FDP_hat_mat));
    EXPECT_TRUE(same_bits(a.R_mat, b.R_mat));
    EXPECT_TRUE(same_bits(a.voting_grid, b.voting_grid));
}

/** @brief The same with the fields of T-Rex+DA. */
void expect_same_result(const da::CTRexDAResult& a, const da::CTRexDAResult& b) {
    expect_same_result(static_cast<const tc::CTRexResult&>(a), static_cast<const tc::CTRexResult&>(b));
    EXPECT_EQ(a.da_method_used, b.da_method_used);
    EXPECT_TRUE(same_bits(a.rho_thresh, b.rho_thresh)) << a.rho_thresh << " and " << b.rho_thresh;
    EXPECT_TRUE(same_bits(a.corr_coef_used, b.corr_coef_used));
    EXPECT_TRUE(same_bits(a.rho_grid, b.rho_grid));
    EXPECT_TRUE(same_bits(a.Phi_array_bt, b.Phi_array_bt));
    EXPECT_TRUE(same_bits(a.FDP_hat_array_bt, b.FDP_hat_array_bt));
    EXPECT_TRUE(same_bits(a.R_array_bt, b.R_array_bt));
}

/** @brief The same with the fields of T-Rex+GVS. */
void expect_same_result(const tg::CTRexGVSResult& a, const tg::CTRexGVSResult& b) {
    expect_same_result(static_cast<const tc::CTRexResult&>(a), static_cast<const tc::CTRexResult&>(b));
    EXPECT_EQ(a.gvs_type, b.gvs_type);
    EXPECT_TRUE(same_bits(a.lambda2_used, b.lambda2_used)) << a.lambda2_used << " and " << b.lambda2_used;
    EXPECT_EQ(a.num_groups, b.num_groups);
    EXPECT_TRUE(same_bits(a.assigned_groups, b.assigned_groups));
    EXPECT_EQ(a.hc_linkage_used, b.hc_linkage_used);
}

/** @brief Runs the selector of Kind on a copy of the data. The offsets of the data give no warning. */
template <class Kind>
FinishedRun<Kind> run(const Data& d, const typename Kind::Control& control) {
    const lg::ScopedWarningsOff quiet(true);
    Copy c(d);
    Recorded<typename Kind::Selector> selector(c.X_map, c.y_map, control);
    selector.select();
    // The probe sets the solver of its runner itself, so the selector without it must give the same result
    Copy other(d);
    typename Kind::Selector unprobed(other.X_map, other.y_map, control);
    unprobed.select();
    expect_same_result(selector.get_result(), unprobed.get_result());
    return {selector.get_result(), selector.records(), selector.dummies()};
}

/** @brief A control of a small seeded run without output. T-Rex+GVS gets a fixed lambda2, so no
 *  cross-validation runs. */
template <class Kind>
typename Kind::Control small_control() {
    auto control = fx::quiet_control<typename Kind::Control>(/*tFDR=*/0.2, /*seed=*/42);
    control.K = 10;
    control.max_dummy_multiplier = 5;
    if constexpr (std::is_same_v<Kind, Grouped>) { control.lambda2 = 0.5; }
    return control;
}

/** @brief The small control of T-Rex+GVS on one track. */
tg::CTRexGVSControl track_control(tg::GVSType track) {
    auto control = small_control<Grouped>();
    control.gvs_type = track;
    return control;
}

/** @brief Returns the distinct values of one field over the solvers of a run. */
template <class Field>
std::set<Field> values_of(const std::vector<SolverRecord>& solvers, Field SolverRecord::*field) {
    std::set<Field> values;
    for (const SolverRecord& solver : solvers) { values.insert(solver.*field); }
    return values;
}

// ------------------------------------------------------------------------------------------------
// Tracks and solvers
// ------------------------------------------------------------------------------------------------

/** @brief A track of T-Rex+GVS with the native solver and the wrapper that can run it. */
struct Track {
    tg::GVSType type;
    const char* name;
    CTSolverType native;
    CTSolverType wrapper;
};

const std::vector<Track>& tracks() {
    static const std::vector<Track> both{
        {tg::GVSType::EN, "EN", CTSolverType::CTENET, CTSolverType::CTENET_AUG},
        {tg::GVSType::IEN, "IEN", CTSolverType::CTIENET, CTSolverType::CTIENET_AUG}};
    return both;
}

/** @brief Returns the name under which a solver of this type reports itself. */
std::string reported_name(CTSolverType type) {
    switch (type) {
        case CTSolverType::CTLARS: return "CTLARS";
        case CTSolverType::CTENET: return "CTENET";
        case CTSolverType::CTENET_AUG: return "CTENETAug";
        case CTSolverType::CTIENET: return "CTIENET";
        case CTSolverType::CTIENET_AUG: return "CTIENETAug";
        case CTSolverType::CTOMP: return "CTOMP";
    }
    return "unknown";
}

/** @brief The text with which T-Rex+GVS refuses the solver @p got, which does not fit the track. */
std::string unfit_solver_text(tg::GVSType track, CTSolverType got) {
    const std::string must = track == tg::GVSType::EN
        ? "CTRexGVSSelector: solver_type must be CTENET (the default) or CTENET_AUG for gvs_type = EN."
        : "CTRexGVSSelector: solver_type must be CTIENET (which the default CTENET stands for) or CTIENET_AUG "
          "for gvs_type = IEN.";
    return must + " Got: " + sd::solver_type_name(got) + ".";
}

/** @brief The solver types that do not fit a track, one outside of the enumeration included. */
std::vector<CTSolverType> unfit_solvers(tg::GVSType track) {
    std::vector<CTSolverType> unfit{CTSolverType::CTLARS, CTSolverType::CTOMP, static_cast<CTSolverType>(99)};
    if (track == tg::GVSType::EN) {
        unfit.insert(unfit.end(), {CTSolverType::CTIENET, CTSolverType::CTIENET_AUG});
    } else {
        unfit.push_back(CTSolverType::CTENET_AUG);
    }
    return unfit;
}

// ------------------------------------------------------------------------------------------------
// Comparisons
// ------------------------------------------------------------------------------------------------

/** @brief Returns whether two runs handed the same settings to their solvers, whatever the types of these. */
bool same_settings(const std::vector<SolverRecord>& a, const std::vector<SolverRecord>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](SolverRecord left, const SolverRecord& right) {
        left.name = right.name;
        return left == right;
    });
}

/** @brief Runs the control with the native solver and with the wrapper, and expects that each run built the
 *  solver that the control names, with the same settings on the same dummies, and one result bit for bit.
 *  Returns the native result. */
template <class Kind>
typename Kind::Result expect_twins_select_alike(const Data& d, typename Kind::Control control, CTSolverType native,
                                                CTSolverType wrapper) {
    control.solver_type = native;
    const FinishedRun<Kind> with_native = run<Kind>(d, control);
    control.solver_type = wrapper;
    const FinishedRun<Kind> with_wrapper = run<Kind>(d, control);

    EXPECT_EQ(values_of(with_native.solvers, &SolverRecord::name), std::set<std::string>{reported_name(native)});
    EXPECT_EQ(values_of(with_wrapper.solvers, &SolverRecord::name), std::set<std::string>{reported_name(wrapper)});
    EXPECT_TRUE(same_settings(with_native.solvers, with_wrapper.solvers)) << "the solvers got other settings";
    EXPECT_TRUE(same_bits(with_native.dummies, with_wrapper.dummies)) << "the solvers got other dummies";
    expect_same_result(with_native.result, with_wrapper.result);
    EXPECT_EQ(values_of(with_native.solvers, &SolverRecord::lambda2), std::set<double>{0.5});
    EXPECT_GT(with_native.result.Phi_mat.maxCoeff(), 0.0) << "a run without votes compares nothing";
    return with_native.result;
}

/** @brief Expects that the selector of Kind refuses the control with the full text @p expected, as a
 *  std::invalid_argument and nothing derived from it, that X and y keep their bits, and that nobody holds X. */
template <class Kind>
void expect_refused(const Data& d, const typename Kind::Control& control, const std::string& expected) {
    Copy c(d);
    try {
        const typename Kind::Selector selector(c.X_map, c.y_map, control);
        ADD_FAILURE() << Kind::selector << " accepted a control that must be refused with: " << expected;
    } catch (const std::exception& e) {
        EXPECT_EQ(std::string(e.what()), expected);
        EXPECT_EQ(typeid(e), typeid(std::invalid_argument)) << e.what();
    }
    EXPECT_TRUE(same_bits(c.X, c.X_before)) << "X lost its bits: " << expected;
    EXPECT_TRUE(same_bits(c.y, c.y_before)) << "y lost its bits: " << expected;
    EXPECT_FALSE(bufreg::is_claimed(c.X.data())) << "X is still held: " << expected;
}

/** @brief The same for T-Rex+GVS on both tracks, with and without center. The control of a track gets its wrong
 *  value from @p set. */
void expect_refused_on_both_tracks(const Data& d, const std::function<void(tg::CTRexGVSControl&)>& set,
                                   const std::string& expected) {
    for (const Track& track : tracks()) {
        for (const bool center : {false, true}) {
            SCOPED_TRACE(std::string(track.name) + (center ? ", center" : ", no center"));
            auto control = track_control(track.type);
            control.center = center;
            set(control);
            expect_refused<Grouped>(d, control, expected);
        }
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// The twins inside the selectors
// ------------------------------------------------------------------------------------------------

/** @brief The plain selector gives one result, bit for bit, with CT-ENET and with CT-ENET-Aug. */
TEST(SolverTwins, ThePlainSelectorSelectsAlikeWithBothElasticNets) {
    for (const std::uint64_t seed : {std::uint64_t{2}, std::uint64_t{13}}) {
        const Data d = weakly_correlated_data(seed);
        for (const bool center : {false, true}) {
            SCOPED_TRACE("data set " + std::to_string(seed) + (center ? ", center" : ", no center"));
            auto control = small_control<Plain>();
            control.center = center;
            control.solver_params.lambda2 = 0.5;
            const tc::CTRexResult result = expect_twins_select_alike<Plain>(
                d, control, CTSolverType::CTENET, CTSolverType::CTENET_AUG);
            EXPECT_FALSE(result.selected_indices.empty());
        }
    }
}

/** @brief T-Rex+DA gives one result, bit for bit, with CT-ENET and with CT-ENET-Aug, for every method. BT, AR1
 *  and PRIOR_GROUPS select variables on these data. EQUI and NN deflate the votes so far that nothing is
 *  selected, and their runs compare the votes and the FDP estimates. */
TEST(SolverTwins, TRexDASelectsAlikeWithBothElasticNets) {
    const Data d = weakly_correlated_data(2);
    for (const auto& [method, name, selects] :
         {std::tuple{da::DAMethod::BT, "BT", true}, std::tuple{da::DAMethod::AR1, "AR1", true},
          std::tuple{da::DAMethod::PRIOR_GROUPS, "PRIOR_GROUPS", true},
          std::tuple{da::DAMethod::EQUI, "EQUI", false}, std::tuple{da::DAMethod::NN, "NN", false}}) {
        for (const bool center : {false, true}) {
            SCOPED_TRACE(std::string(name) + (center ? ", center" : ", no center"));
            auto control = small_control<DependencyAware>();
            control.center = center;
            control.solver_params.lambda2 = 0.5;
            control.da_method = method;
            if (method == da::DAMethod::PRIOR_GROUPS) { control.prior_groups = {d.groups}; }
            const da::CTRexDAResult result = expect_twins_select_alike<DependencyAware>(
                d, control, CTSolverType::CTENET, CTSolverType::CTENET_AUG);
            EXPECT_EQ(!result.selected_indices.empty(), selects);
        }
    }
}

/** @brief T-Rex+GVS gives one result, bit for bit, with both solvers of its track: with fewer columns than rows
 *  and the calibrated number of dummies, and with more columns than rows and three layers of dummies. */
TEST(SolverTwins, TRexGVSSelectsAlikeWithBothSolversOfItsTrack) {
    const Data tall = small_grouped_data();
    const Data wide = grouped_data(30, 40, 5, 2);
    for (const Track& track : tracks()) {
        for (const bool center : {false, true}) {
            SCOPED_TRACE(std::string(track.name) + (center ? ", center" : ", no center"));
            auto control = track_control(track.type);
            control.center = center;
            {
                SCOPED_TRACE("p = 24");
                const tg::CTRexGVSResult result =
                    expect_twins_select_alike<Grouped>(tall, control, track.native, track.wrapper);
                EXPECT_FALSE(result.selected_indices.empty());
            }
            SCOPED_TRACE("p = 40");
            control.lloop_strategy = tc::LLoopStrategy::SKIPL;
            control.max_dummy_multiplier = 3;
            const tg::CTRexGVSResult result =
                expect_twins_select_alike<Grouped>(wide, control, track.native, track.wrapper);
            EXPECT_EQ(result.num_dummies, 120u);
            EXPECT_FALSE(result.selected_indices.empty());
        }
    }
}

// ------------------------------------------------------------------------------------------------
// One field names the solver of T-Rex+GVS
// ------------------------------------------------------------------------------------------------

/** @brief A control with a field of its own for the solver of a track. */
template <class Control>
concept NamesTheSolverOfTheENTrack = requires(Control& control) { control.en_solver; };
template <class Control>
concept NamesTheSolverOfTheIENTrack = requires(Control& control) { control.ien_solver; };

/** @brief The control of T-Rex+GVS names CTENET by default, in the field of the base control and in no other
 *  field. The other two selectors keep CTLARS. */
TEST(SolverOfTRexGVS, TheControlNamesCTENETByDefaultInOneField) {
    EXPECT_STREQ(sd::solver_type_name(tg::CTRexGVSControl{}.solver_type), "CTENET");
    EXPECT_FALSE(NamesTheSolverOfTheENTrack<tg::CTRexGVSControl>) << "the control has a field en_solver";
    EXPECT_FALSE(NamesTheSolverOfTheIENTrack<tg::CTRexGVSControl>) << "the control has a field ien_solver";
    EXPECT_STREQ(sd::solver_type_name(tc::CTRexControl{}.solver_type), "CTLARS");
    EXPECT_STREQ(sd::solver_type_name(da::CTRexDAControl{}.solver_type), "CTLARS");
}

/** @brief Every experiment runs the solver that solver_type names, and the control of the built selector holds
 *  it. On the IEN track the default CTENET is resolved to CTIENET at construction. */
TEST(SolverOfTRexGVS, TheNamedSolverRunsAndTheBuiltSelectorHoldsIt) {
    const lg::ScopedWarningsOff quiet(true);
    const Data d = small_grouped_data();
    const auto expect_solver = [&](const tg::CTRexGVSControl& control, CTSolverType expected) {
        SCOPED_TRACE("expected solver: " + reported_name(expected));
        Copy c(d);
        Recorded<tg::CTRexGVSSelector> selector(c.X_map, c.y_map, control);
        EXPECT_EQ(selector.solver_type(), sd::solver_type_name(expected)) << "before select()";
        selector.select();
        EXPECT_EQ(selector.solver_type(), sd::solver_type_name(expected)) << "after select()";
        EXPECT_GE(selector.records().size(), control.K);
        EXPECT_EQ(values_of(selector.records(), &SolverRecord::name), std::set<std::string>{reported_name(expected)});
    };
    for (const Track& track : tracks()) {
        SCOPED_TRACE(track.name);
        auto control = track_control(track.type);
        expect_solver(control, track.native);  // the default
        control.solver_type = CTSolverType::CTENET;
        expect_solver(control, track.native);
        control.solver_type = track.native;
        expect_solver(control, track.native);
        control.solver_type = track.wrapper;
        expect_solver(control, track.wrapper);
    }
}

/** @brief A default run gives the result, bit for bit, of a run that names the native solver of its track. */
TEST(SolverOfTRexGVS, ADefaultRunIsTheRunOfTheNativeSolver) {
    const Data d = small_grouped_data();
    for (const Track& track : tracks()) {
        for (const bool center : {false, true}) {
            SCOPED_TRACE(std::string(track.name) + (center ? ", center" : ", no center"));
            auto control = track_control(track.type);
            control.center = center;
            const FinishedRun<Grouped> by_default = run<Grouped>(d, control);
            control.solver_type = track.native;
            const FinishedRun<Grouped> named = run<Grouped>(d, control);
            expect_same_result(by_default.result, named.result);
            EXPECT_TRUE(same_bits(by_default.dummies, named.dummies));
            EXPECT_EQ(values_of(by_default.solvers, &SolverRecord::name),
                      std::set<std::string>{reported_name(track.native)});
            EXPECT_FALSE(named.result.selected_indices.empty());
        }
    }
}

/** @brief A solver that does not fit the track is refused before X is touched, with the text of its track. */
TEST(SolverOfTRexGVS, ASolverThatDoesNotFitTheTrackIsRefused) {
    const Data d = small_grouped_data();
    for (const Track& track : tracks()) {
        for (const CTSolverType unfit : unfit_solvers(track.type)) {
            for (const bool center : {false, true}) {
                SCOPED_TRACE(std::string(track.name) + ", " + sd::solver_type_name(unfit) +
                             (center ? ", center" : ", no center"));
                auto control = track_control(track.type);
                control.center = center;
                control.solver_type = unfit;
                expect_refused<Grouped>(d, control, unfit_solver_text(track.type, unfit));
            }
        }
    }
}

/** @brief The refusal of a solver comes before the solver decides anything: a greedy one gives no warning about
 *  its stagnation stop. The solvers that run leave the stop off by default, and a value of the caller stays. */
TEST(SolverOfTRexGVS, ASolverThatDoesNotRunCannotMoveTheStagnationStop) {
    const Data d = small_grouped_data();
    for (const Track& track : tracks()) {
        SCOPED_TRACE(track.name);
        auto control = track_control(track.type);
        control.center = true;  // no warning about the means of the columns
        {
            lg::ScopedWarningCollector collector;
            control.solver_type = CTSolverType::CTOMP;
            expect_refused<Grouped>(d, control, unfit_solver_text(track.type, CTSolverType::CTOMP));
            control.tloop_stagnation_stop = false;
            expect_refused<Grouped>(d, control, unfit_solver_text(track.type, CTSolverType::CTOMP));
            EXPECT_EQ(collector.take(), std::vector<std::string>{});
        }
        for (const CTSolverType fit : {CTSolverType::CTENET, track.native, track.wrapper}) {
            control.solver_type = fit;
            for (const auto& [asked, resolved] : {std::pair{std::optional<bool>{}, false},
                                                 std::pair{std::optional<bool>{false}, false},
                                                 std::pair{std::optional<bool>{true}, true}}) {
                control.tloop_stagnation_stop = asked;
                Copy c(d);
                const tg::CTRexGVSSelector selector(c.X_map, c.y_map, control);
                EXPECT_EQ(selector.get_tloop_stagnation_stop(), resolved) << reported_name(fit);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The tolerance of the control
// ------------------------------------------------------------------------------------------------

/** @brief Every solver of T-Rex+GVS gets solver_params.tol, machine epsilon by default. */
TEST(ToleranceOfTRexGVS, TheToleranceOfTheControlReachesEverySolver) {
    const Data d = small_grouped_data();
    for (const Track& track : tracks()) {
        for (const CTSolverType type : {track.native, track.wrapper}) {
            SCOPED_TRACE(reported_name(type));
            auto control = track_control(track.type);
            control.solver_type = type;
            const auto tolerances = [&] {
                return values_of(run<Grouped>(d, control).solvers, &SolverRecord::tolerance);
            };
            EXPECT_EQ(tolerances(), std::set<double>{default_tolerance});
            for (const double tol : {1e-12, 1e-3}) {
                control.solver_params.tol = tol;
                EXPECT_EQ(tolerances(), std::set<double>{tol});
            }
        }
    }
}

/** @brief A tolerance of 1e6 stops every path before a variable enters, for the four solvers of T-Rex+GVS as in
 *  the plain selector: there is no vote at any T and nothing is selected. */
TEST(ToleranceOfTRexGVS, AHugeToleranceStopsEveryPath) {
    const Data d = small_grouped_data();
    const auto expect_no_votes = [&](const tc::CTRexResult& result) {
        EXPECT_TRUE(result.selected_indices.empty()) << result.selected_indices.size() << " variables are selected";
        ASSERT_EQ(result.Phi_mat.cols(), d.X.cols());
        ASSERT_GE(result.Phi_mat.rows(), 1);
        EXPECT_EQ(result.Phi_mat.maxCoeff(), 0.0) << "a path went on";
    };
    for (const Track& track : tracks()) {
        for (const CTSolverType type : {track.native, track.wrapper}) {
            for (const bool center : {false, true}) {
                SCOPED_TRACE(reported_name(type) + (center ? ", center" : ", no center"));
                auto control = track_control(track.type);
                control.solver_type = type;
                control.center = center;
                control.solver_params.tol = 1e6;
                const FinishedRun<Grouped> stopped = run<Grouped>(d, control);
                EXPECT_EQ(values_of(stopped.solvers, &SolverRecord::name), std::set<std::string>{reported_name(type)});
                expect_no_votes(stopped.result);
            }
        }
    }
    auto control = small_control<Plain>();
    control.solver_type = CTSolverType::CTENET;
    control.solver_params.tol = 1e6;
    expect_no_votes(run<Plain>(d, control).result);
}

/** @brief A run at the default tolerance gives the bits of a run that names machine epsilon. */
TEST(ToleranceOfTRexGVS, TheDefaultToleranceIsMachineEpsilon) {
    const Data d = small_grouped_data();
    for (const Track& track : tracks()) {
        for (const CTSolverType type : {track.native, track.wrapper}) {
            SCOPED_TRACE(reported_name(type));
            auto control = track_control(track.type);
            control.solver_type = type;
            const FinishedRun<Grouped> by_default = run<Grouped>(d, control);
            control.solver_params.tol = default_tolerance;
            const FinishedRun<Grouped> named = run<Grouped>(d, control);
            expect_same_result(by_default.result, named.result);
            EXPECT_EQ(values_of(by_default.solvers, &SolverRecord::tolerance), std::set<double>{default_tolerance});
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The fields of the base control that T-Rex+GVS does not read
// ------------------------------------------------------------------------------------------------

namespace {

/** @brief The texts with which T-Rex+GVS refuses a field that it does not read. */
const std::string distribution_text =
    "CTRexGVSSelector: dummy_distribution must be the default (COMPLEX_GAUSSIAN). T-Rex+GVS draws its dummies with "
    "the correlation of the clusters, which this library defines for Gaussian dummies alone.";
std::string lambda2_text(const std::string& number) {
    return "CTRexGVSSelector: solver_params.lambda2 is not read by T-Rex+GVS. Set lambda2 of its own control: a "
           "value >= 0, or a negative one for the rule of lambda2_method. Got: solver_params.lambda2 = " + number + ".";
}
std::string tie_text(const std::string& field, const std::string& number) {
    return "CTRexGVSSelector: solver_params." + field +
           " is not read by T-Rex+GVS, which runs no greedy solver. Got: " + number + ".";
}

}  // namespace

/** @brief T-Rex+GVS refuses matched dummies, the default of the base control. */
TEST(FieldsThatTRexGVSDoesNotRead, AnotherDummyDistributionIsRefused) {
    const auto set = [](tg::CTRexGVSControl& control) {
        control.dummy_distribution = DummyDistribution::matched();
    };
    expect_refused_on_both_tracks(small_grouped_data(), set, distribution_text);
}

/** @brief T-Rex+GVS refuses a lambda2 of the solver parameters that is not the default. A value next to the
 *  default is written in full. A negative, an infinite and a NaN value get this text and not the one of the base
 *  selector, also without a lambda2 of the own control. */
TEST(FieldsThatTRexGVSDoesNotRead, ALambda2OfTheSolverParametersIsRefused) {
    const Data d = small_grouped_data();
    for (const auto& [value, number] : std::vector<std::pair<double, std::string>>{
             {50.0, "50"}, {0.0, "0"}, {0.10000001, "0.10000001"}, {-1.0, "-1"}, {nan_value, "NaN"},
             {inf_value, "Inf"}, {-inf_value, "-Inf"}}) {
        for (const double own_lambda2 : {0.5, -1.0}) {
            const auto set = [&](tg::CTRexGVSControl& control) {
                control.solver_params.lambda2 = value;
                control.lambda2 = own_lambda2;
            };
            expect_refused_on_both_tracks(d, set, lambda2_text(number));
        }
    }
}

/** @brief T-Rex+GVS refuses a tie band, whose two fields only a greedy solver reads. */
TEST(FieldsThatTRexGVSDoesNotRead, ATieBandIsRefused) {
    const Data d = small_grouped_data();
    for (const auto& [value, number] : std::vector<std::pair<double, std::string>>{
             {0.25, "0.25"}, {1.0 / 3.0, "0.3333333333333333"}, {-1.0, "-1"}, {nan_value, "NaN"},
             {inf_value, "Inf"}}) {
        expect_refused_on_both_tracks(
            d, [&](tg::CTRexGVSControl& control) { control.solver_params.exch_tie_alpha = value; },
            tie_text("exch_tie_alpha", number));
        expect_refused_on_both_tracks(
            d, [&](tg::CTRexGVSControl& control) { control.solver_params.exch_tie_floor = value; },
            tie_text("exch_tie_floor", number));
    }
}

/** @brief The checks come in one order: the solver, the distribution, lambda2, exch_tie_alpha, exch_tie_floor.
 *  Each correction of a control that is wrong in all of them brings the text of the next field, and the
 *  corrected control builds. */
TEST(FieldsThatTRexGVSDoesNotRead, TheChecksComeInTheirOrder) {
    const lg::ScopedWarningsOff quiet(true);
    const Data d = small_grouped_data();
    const sd::CTSolverParams defaults;
    for (const Track& track : tracks()) {
        SCOPED_TRACE(track.name);
        auto control = track_control(track.type);
        control.solver_type = CTSolverType::CTOMP;
        control.dummy_distribution = DummyDistribution::matched();
        control.solver_params.lambda2 = nan_value;
        control.solver_params.exch_tie_alpha = nan_value;
        control.solver_params.exch_tie_floor = nan_value;
        // Two fields of the own control that are wrong as well: their refusals come behind the five above
        const double valid_corr_max = control.corr_max;
        const double valid_lambda2 = control.lambda2;
        control.corr_max = 2.0;
        control.lambda2 = nan_value;
        expect_refused<Grouped>(d, control, unfit_solver_text(track.type, CTSolverType::CTOMP));
        control.solver_type = track.wrapper;
        expect_refused<Grouped>(d, control, distribution_text);
        control.dummy_distribution = DummyDistribution::complex_gaussian();
        expect_refused<Grouped>(d, control, lambda2_text("NaN"));
        control.solver_params.lambda2 = defaults.lambda2;
        expect_refused<Grouped>(d, control, tie_text("exch_tie_alpha", "NaN"));
        control.solver_params.exch_tie_alpha = defaults.exch_tie_alpha;
        expect_refused<Grouped>(d, control, tie_text("exch_tie_floor", "NaN"));
        control.solver_params.exch_tie_floor = defaults.exch_tie_floor;
        {
            Copy c(d);
            EXPECT_THROW(tg::CTRexGVSSelector(c.X_map, c.y_map, control), std::invalid_argument) << "corr_max = 2";
        }
        control.corr_max = valid_corr_max;
        {
            Copy c(d);
            EXPECT_THROW(tg::CTRexGVSSelector(c.X_map, c.y_map, control), std::invalid_argument) << "lambda2 = NaN";
        }
        control.lambda2 = valid_lambda2;
        // A negative zero is the default of the tie band as well
        control.solver_params.exch_tie_alpha = -0.0;
        Copy c(d);
        EXPECT_NO_THROW(tg::CTRexGVSSelector(c.X_map, c.y_map, control));
    }
}

/** @brief The tests of the two selectors that read the same fields. */
template <class Kind>
class SelectorsThatReadTheFields : public ::testing::Test {};

/** @brief Names a typed test by its selector. */
struct SelectorNames {
    template <class Kind>
    static std::string GetName(int) { return Kind::name; }
};

using ReadingSelectors = ::testing::Types<Plain, DependencyAware>;
TYPED_TEST_SUITE(SelectorsThatReadTheFields, ReadingSelectors, SelectorNames);

/** @brief The plain selector and T-Rex+DA hand lambda2 and the tie band to their solvers and draw the dummies of
 *  the distribution: a matched dummy holds the circularity quotient of its column of X, a Gaussian one its own. */
TYPED_TEST(SelectorsThatReadTheFields, TheFieldsReachTheSolversAndTheDummies) {
    const Data d = weakly_correlated_data(2);
    {
        auto control = small_control<TypeParam>();
        control.solver_type = CTSolverType::CTENET;
        control.solver_params.lambda2 = 50.0;
        EXPECT_EQ(values_of(run<TypeParam>(d, control).solvers, &SolverRecord::lambda2), std::set<double>{50.0});
    }
    {
        auto control = small_control<TypeParam>();
        control.solver_type = CTSolverType::CTOMP;
        control.solver_params.exch_tie_alpha = 0.25;
        control.solver_params.exch_tie_floor = 0.75;
        const std::vector<SolverRecord> solvers = run<TypeParam>(d, control).solvers;
        EXPECT_EQ(values_of(solvers, &SolverRecord::name), std::set<std::string>{"CTOMP"});
        EXPECT_EQ(values_of(solvers, &SolverRecord::exch_tie_alpha), std::set<double>{0.25});
        EXPECT_EQ(values_of(solvers, &SolverRecord::exch_tie_floor), std::set<double>{0.75});
    }
    auto control = small_control<TypeParam>();
    const ct::VectorXcd quotients = tc::dn::circularity_quotients(d.X);
    for (const auto& [type, equal_quotients] : {std::pair{DummyDistribution::Type::MATCHED, true},
                                                std::pair{DummyDistribution::Type::COMPLEX_GAUSSIAN, false}}) {
        control.dummy_distribution = DummyDistribution(type);
        const std::vector<ct::MatrixXcd> dummies = run<TypeParam>(d, control).dummies;
        ASSERT_EQ(dummies.size(), control.K);
        const ct::VectorXcd held = tc::dn::circularity_quotients(dummies.front().leftCols(d.X.cols()));
        EXPECT_EQ((held - quotients).cwiseAbs().maxCoeff() < 1e-12, equal_quotients);
    }
}

/** @brief The plain selector and T-Rex+DA refuse a lambda2 that is negative or not finite with their own texts,
 *  and take a tie band and another distribution. */
TYPED_TEST(SelectorsThatReadTheFields, TheirRefusalsStay) {
    const Data d = weakly_correlated_data(2);
    const std::string who = std::string(TypeParam::selector) + ": solver_params.lambda2 must be ";
    for (const auto& [value, text] : std::vector<std::pair<double, std::string>>{
             {-1.0, ">= 0. Got: -1"}, {nan_value, ">= 0. Got: NaN"}, {inf_value, "finite. Got: Inf"}}) {
        auto control = small_control<TypeParam>();
        control.solver_params.lambda2 = value;
        expect_refused<TypeParam>(d, control, who + text);
    }
    const auto expect_built = [&](const typename TypeParam::Control& control) {
        const lg::ScopedWarningsOff quiet(true);
        Copy c(d);
        EXPECT_NO_THROW((typename TypeParam::Selector(c.X_map, c.y_map, control)));
    };
    for (const double value : {0.25}) {
        auto control = small_control<TypeParam>();
        control.solver_params.exch_tie_alpha = value;
        expect_built(control);
        control = small_control<TypeParam>();
        control.solver_params.exch_tie_floor = value;
        expect_built(control);
    }
    auto control = small_control<TypeParam>();
    control.dummy_distribution = DummyDistribution::complex_gaussian();
    expect_built(control);
}

// ------------------------------------------------------------------------------------------------
// The groups
// ------------------------------------------------------------------------------------------------

/** @brief Parameters with a field for the groups. */
template <class Params>
concept HoldsGroups = requires(Params& params) { params.groups; };

/** @brief The public solver parameters hold no groups: no selector reads them there. */
TEST(GroupsOfTRexGVS, TheSolverParametersHoldNoGroups) {
    EXPECT_FALSE(HoldsGroups<sd::CTSolverParams>) << "CTSolverParams has a field groups";
}

/** @brief T-Rex+GVS hands its groups to both solvers of the IEN track: the groups of the clustering, and the
 *  prior groups, whose number differs. The solvers of the EN track get none. */
TEST(GroupsOfTRexGVS, TheGroupsReachTheSolversOfTheIENTrack) {
    const Data d = small_grouped_data();
    std::vector<Eigen::Index> pairs;
    for (Eigen::Index j = 0; j < d.X.cols(); ++j) { pairs.push_back(j / 2); }
    for (const Track& track : tracks()) {
        for (const CTSolverType type : {track.native, track.wrapper}) {
            SCOPED_TRACE(reported_name(type));
            auto control = track_control(track.type);
            control.solver_type = type;
            const bool informed = track.type == tg::GVSType::IEN;
            const FinishedRun<Grouped> clustered = run<Grouped>(d, control);
            EXPECT_EQ(clustered.result.num_groups, 6u);
            EXPECT_EQ(values_of(clustered.solvers, &SolverRecord::num_groups),
                      std::set<std::size_t>{informed ? std::size_t{6} : std::size_t{0}});
            control.prior_groups = pairs;
            EXPECT_EQ(values_of(run<Grouped>(d, control).solvers, &SolverRecord::num_groups),
                      std::set<std::size_t>{informed ? std::size_t{12} : std::size_t{0}});
        }
    }
}

}  // namespace ctrex::test::ctrex_selector_methods
