// One exception class per kind of failure: std::invalid_argument for an argument, std::out_of_range for an
// index or a step, std::logic_error for an object in the wrong state, std::runtime_error for a failure of the
// data of a fit and for a file. Each test takes sites of several classes of the library for one kind.

#include <gtest/gtest.h>

#include <exception>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include <Eigen/Dense>

#include <cml_methods/model_selection/enet_cv_ccd.hpp>
#include <cml_methods/model_selection/ienet_cv_ccd.hpp>
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/quiet_control.hpp"

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace er = ctrex::ctrex_selector_methods::ad::ctrex_utils;
namespace ms = ctrex::cml_methods::model_selection;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace dg = ctrex::cutils::datageneration::dummygen;
namespace ct = ctrex::cutils::types;
namespace fx = ctrex::test::support;

namespace ctrex::test::utils {

namespace {

/** @brief A complex design with three active variables and a dummy block of the width of X. */
struct Data {
    ct::MatrixXcd X;
    ct::MatrixXcd D;
    ct::VectorXcd y;
    Eigen::Map<Eigen::MatrixXcd> X_map;
    Eigen::Map<Eigen::MatrixXcd> D_map;
    Eigen::Map<Eigen::VectorXcd> y_map;

    explicit Data(Eigen::Index n = 60, Eigen::Index p = 12)
        : X(draw(n, p, 3)), D(draw(n, p, 7)),
          y(X.col(0) * ct::Scalar(3.0, 1.0) - X.col(1) * 2.0 + X.col(2) + D.col(0) * 0.1),
          X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()), y_map(y.data(), y.size()) {}

    // The maps point into the members
    Data(const Data&) = delete;
    Data& operator=(const Data&) = delete;

    static ct::MatrixXcd draw(Eigen::Index n, Eigen::Index p, int seed) {
        ct::MatrixXcd M(n, p);
        dg::generate_dummies(M, n, p, seed);
        return M;
    }
};

/** @brief True when @p call throws exactly @p Expected, and not a class that derives from it. */
template <class Expected, class Call>
::testing::AssertionResult throws_exactly(Call&& call) {
    try {
        call();
    } catch (const std::exception& e) {
        if (typeid(e) == typeid(Expected)) { return ::testing::AssertionSuccess(); }
        return ::testing::AssertionFailure() << "another class, with the text: " << e.what();
    }
    return ::testing::AssertionFailure() << "no exception";
}

/** @brief A solver that reads X and D and writes nothing into them. */
lars::CTSolverLARS reader(Data& d) {
    return lars::CTSolverLARS(d.X_map, d.D_map, d.y_map, /*normalize=*/false, /*intercept=*/false,
                              /*verbose=*/false);
}

/** @brief A quiet control of a short run. */
tc::CTRexControl short_run() {
    auto control = fx::quiet_control(0.2, 7);
    control.K = 4;
    control.max_dummy_multiplier = 2;
    return control;
}

}  // namespace


/** @brief An argument that the call refuses is a std::invalid_argument: a field of a control, and a
 *  matrix that does not fit the solver it is handed to. */
TEST(ExceptionClasses, AnArgumentIsAnInvalidArgument) {
    Data d;
    auto control = short_run();
    control.K = 1;
    EXPECT_TRUE(throws_exactly<std::invalid_argument>([&] { tc::CTRexSelector selector(d.X_map, d.y_map, control); }));

    auto solver = reader(d);
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    Data fewer_rows(40, 12);
    Data more_columns(60, 13);
    EXPECT_TRUE(throws_exactly<std::invalid_argument>(
        [&] { solver.reconnect(fewer_rows.X_map, fewer_rows.D_map); }));
    EXPECT_TRUE(throws_exactly<std::invalid_argument>(
        [&] { solver.reconnect(more_columns.X_map, more_columns.D_map); }));
    EXPECT_TRUE(throws_exactly<std::invalid_argument>([&] { solver.reconnect(d.X_map, more_columns.D_map); }));

    const std::string file = ::testing::TempDir() + "ctrex_exception_classes_lars.bin";
    solver.save(file);
    EXPECT_TRUE(throws_exactly<std::invalid_argument>(
        [&] { (void)lars::CTSolverLARS::load(file, fewer_rows.X_map, fewer_rows.D_map); }));

    // A solver by row augmentation checks the columns of the call against its saved state
    lars::CTSolverENETAug augmented(d.X_map, d.D_map, d.y_map, 0.5, /*normalize=*/false, /*intercept=*/false,
                                    /*verbose=*/false);
    augmented.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string augmented_file = ::testing::TempDir() + "ctrex_exception_classes_enet_aug.bin";
    augmented.save(augmented_file);
    EXPECT_TRUE(throws_exactly<std::invalid_argument>(
        [&] { (void)lars::CTSolverENETAug::load(augmented_file, more_columns.X_map, more_columns.D_map); }));

    const Eigen::VectorXi groups = Eigen::VectorXi::LinSpaced(12, 0, 11) / 4;
    lars::CTSolverIENETAug grouped(d.X_map, d.D_map, d.y_map, 0.5, groups, /*normalize=*/false);
    grouped.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string grouped_file = ::testing::TempDir() + "ctrex_exception_classes_ienet_aug.bin";
    grouped.save(grouped_file);
    EXPECT_TRUE(throws_exactly<std::invalid_argument>(
        [&] { (void)lars::CTSolverIENETAug::load(grouped_file, more_columns.X_map, more_columns.D_map); }));
}


/** @brief A step that the path does not have is a std::out_of_range. */
TEST(ExceptionClasses, AStepIsAnOutOfRange) {
    Data d;
    auto solver = reader(d);
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_TRUE(throws_exactly<std::out_of_range>([&] { (void)solver.get_beta(999); }));
    EXPECT_TRUE(throws_exactly<std::out_of_range>([&] { (void)solver.get_beta(-2); }));

    lars::CTSolverENET enet(d.X_map, d.D_map, d.y_map, 0.5, /*normalize=*/false, /*intercept=*/false,
                            /*verbose=*/false);
    enet.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_TRUE(throws_exactly<std::out_of_range>([&] { (void)enet.get_beta(999); }));
}


/** @brief An object in the wrong state is a std::logic_error: a getter before fit(), a solver without a
 *  path or without its matrices, a runner without a design, X held by a live selector, a second select(). */
TEST(ExceptionClasses, AWrongStateIsALogicError) {
    ms::ElasticNetCV enet_cv;
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)enet_cv.get_cv_min(); }));
    ms::InformedElasticNetCV ienet_cv;
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)ienet_cv.get_cv_min(); }));

    // A solver without its matrices has no path and cannot step
    lars::CTSolverLARS unbound;
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)unbound.get_beta(); }));
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { unbound.execute_step(/*T_stop=*/1, /*early_stop=*/true); }));
    lars::CTSolverENET unbound_enet;
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)unbound_enet.get_beta(); }));

    Data d;
    er::ExperimentRunner runner(/*K=*/4, d.X.cols(), 1e-12, /*parallel=*/false);
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { (void)runner.run(/*T_stop=*/1); }));

    tc::CTRexSelector selector(d.X_map, d.y_map, short_run());
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { tc::CTRexSelector second(d.X_map, d.y_map, short_run()); }));
    selector.select();
    EXPECT_TRUE(throws_exactly<std::logic_error>([&] { selector.select(); }));
}


/** @brief A fit that fails on its data is a std::runtime_error. */
TEST(ExceptionClasses, AFailureOfTheDataIsARuntimeError) {
    // y is orthogonal to every centered column, so the anchor of the lambda grid is degenerate
    ct::MatrixXcd X(4, 2);
    X.col(0) << 1.0, 1.0, -1.0, -1.0;
    X.col(1) << 1.0, -1.0, -1.0, 1.0;
    X *= ct::Scalar(0.6, 0.8);
    ct::VectorXcd y(4);
    y << 1.0, -1.0, 1.0, -1.0;
    y *= ct::Scalar(0.0, 1.0);

    ms::ElasticNetCV enet_cv;
    EXPECT_TRUE(throws_exactly<std::runtime_error>([&] { enet_cv.fit(X, y, 0.5, /*n_folds=*/2, /*n_lambda=*/3); }));

    Eigen::VectorXi groups(2);
    groups << 0, 1;
    ms::InformedElasticNetCV ienet_cv;
    EXPECT_TRUE(throws_exactly<std::runtime_error>([&] { ienet_cv.fit(X, y, groups, /*n_folds=*/2); }));
}


/** @brief A file that cannot be opened is a std::runtime_error. */
TEST(ExceptionClasses, AFileIsARuntimeError) {
    Data d;
    const std::string missing = ::testing::TempDir() + "ctrex_exception_classes_no_such_folder/solver.bin";
    EXPECT_TRUE(throws_exactly<std::runtime_error>(
        [&] { (void)lars::CTSolverLARS::load(missing, d.X_map, d.D_map); }));
    EXPECT_TRUE(throws_exactly<std::runtime_error>(
        [&] { (void)lars::CTSolverENETAug::load(missing, d.X_map, d.D_map); }));

    auto solver = reader(d);
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    EXPECT_TRUE(throws_exactly<std::runtime_error>([&] { solver.save(missing); }));
}

}  // namespace ctrex::test::utils
