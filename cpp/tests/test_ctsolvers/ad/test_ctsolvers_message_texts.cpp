// The texts of the T-solvers: a solver speaks under its tag, the inner solver of a solver by row augmentation
// under the tag of that solver, also after a load, and a dropped column is counted from 0 and says so.

#include <gtest/gtest.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;

namespace ctrex::test::ctsolvers::ad::message_texts {

namespace {

/** @brief A complex design with three active variables and a dummy block of the width of X. */
struct Data {
    ct::MatrixXcd X;
    ct::MatrixXcd D;
    ct::VectorXcd y;
    Eigen::Map<Eigen::MatrixXcd> X_map;
    Eigen::Map<Eigen::MatrixXcd> D_map;
    Eigen::Map<Eigen::VectorXcd> y_map;

    explicit Data(Eigen::Index n = 40, Eigen::Index p = 8)
        : X(draw(n, p, 3)), D(draw(n, p, 7)),
          y(X.col(0) * ct::Scalar(3.0, 1.0) - X.col(1) * 2.0 + X.col(2) + D.col(0) * 0.1),
          X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()), y_map(y.data(), y.size()) {}

    // The maps point into the members
    Data(const Data&) = delete;
    Data& operator=(const Data&) = delete;

    static ct::MatrixXcd draw(Eigen::Index n, Eigen::Index p, int seed) {
        ct::MatrixXcd M(n, p);
        dummygen::generate_dummies(M, n, p, seed);
        return M;
    }
};

/** @brief Returns the text of the exception that @p call throws, or a note that it threw none. */
template <class Call>
std::string text_of(Call&& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "(no exception)";
}

/** @brief Two groups of four columns each. */
Eigen::VectorXi two_groups() {
    Eigen::VectorXi groups(8);
    groups << 0, 0, 0, 0, 1, 1, 1, 1;
    return groups;
}

}  // namespace


/** @brief A solver names itself by its tag, and the checks that run before the tag is known name "CT-solver". */
TEST(CTSolverMessageTexts, ASolverSpeaksUnderItsTag) {
    Data d;
    lars::CTSolverLARS solver(d.X_map, d.D_map, d.y_map, {.normalize = false, .intercept = false});
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string last = std::to_string(solver.get_num_steps());
    EXPECT_EQ(text_of([&] { (void)solver.get_beta(999); }),
              "CTLARS: get_beta(): step must be in [0, " + last + "], or -1 for the last step. Got: 999");
    EXPECT_EQ(text_of([&] { solver.set_tolerance(-1.0); }), "CTLARS: tol must be positive and finite. Got: -1");
    EXPECT_EQ(text_of([&] { solver.set_tolerance(1e-9 * 0.0); }), "CTLARS: tol must be positive and finite. Got: 0");
    EXPECT_EQ(text_of([&] { solver.set_kahan_refresh_interval(0); }),
              "CTLARS: the Kahan refresh interval must be >= 1. Got: 0");

    const std::string missing = ::testing::TempDir() + "ctrex_solver_texts_no_such_folder/solver.bin";
    EXPECT_EQ(text_of([&] { solver.save(missing); }), "CTLARS: save(): cannot open '" + missing + "' for writing.");
    EXPECT_EQ(text_of([&] { (void)lars::CTSolverLARS::load(missing, d.X_map, d.D_map); }),
              "CTLARS: load(): cannot open '" + missing + "' for reading.");

    // A solver without its matrices has no path and cannot step
    lars::CTSolverLARS unbound;
    EXPECT_EQ(text_of([&] { (void)unbound.get_beta(); }), "CTLARS: get_beta(): no path is available.");
    EXPECT_EQ(text_of([&] { unbound.execute_step(/*T_stop=*/1, /*early_stop=*/true); }),
              "CTLARS: the solver is not connected to a design matrix. Call reconnect().");

    // The shape checks of a constructor run in the base, before the solver knows its tag
    Data shorter(39, 8);
    EXPECT_EQ(text_of([&] { lars::CTSolverLARS wrong(d.X_map, d.D_map, shorter.y_map,
                                                     {.normalize = false, .intercept = false}); }),
              "CT-solver: y must have one entry per row of X. Got: 39 entries and 40 rows.");
    EXPECT_EQ(text_of([&] { lars::CTSolverLARS wrong(d.X_map, shorter.D_map, d.y_map,
                                                     {.normalize = false, .intercept = false}); }),
              "CT-solver: D must have the rows of X. Got: 39 rows of D and 40 rows of X.");
    EXPECT_EQ(text_of([&] { solver.reconnect(shorter.X_map, shorter.D_map); }),
              "CTLARS: reconnect(): X must have one row per entry of the saved response. Got: 39 rows and 40 "
              "entries.");
}


/** @brief The four elastic-net solvers refuse a negative lambda2 in one sentence, each under its tag. */
TEST(CTSolverMessageTexts, TheTwinsRefuseANegativeLambda2InOneSentence) {
    Data d;
    const Eigen::VectorXi groups = two_groups();
    const std::string refusal = ": lambda2 must be >= 0. Got: -0.5";
    EXPECT_EQ(text_of([&] { lars::CTSolverENET s(d.X_map, d.D_map, d.y_map,
                                                 {.normalize = false, .intercept = false, .lambda2 = -0.5}); }),
              "CTENET" + refusal);
    EXPECT_EQ(text_of([&] {
                  lars::CTSolverENETAug s(d.X_map, d.D_map, d.y_map,
                                          {.normalize = false, .intercept = false, .lambda2 = -0.5});
              }),
              "CTENETAug" + refusal);
    EXPECT_EQ(text_of([&] {
                  lars::CTSolverIENET s(d.X_map, d.D_map, d.y_map, groups,
                                        {.normalize = false, .intercept = false, .lambda2 = -0.5});
              }),
              "CTIENET" + refusal);
    EXPECT_EQ(text_of([&] {
                  lars::CTSolverIENETAug s(d.X_map, d.D_map, d.y_map, groups,
                                           {.normalize = false, .intercept = false, .lambda2 = -0.5});
              }),
              "CTIENETAug" + refusal);
}


/** @brief The inner CT-LARS of a solver by row augmentation speaks under the tag of that solver. */
TEST(CTSolverMessageTexts, TheInnerSolverSpeaksUnderTheTagOfItsWrapper) {
    Data d;
    lars::CTSolverENETAug augmented(d.X_map, d.D_map, d.y_map,
                                    {.normalize = false, .intercept = false, .lambda2 = 0.5});
    augmented.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string last = std::to_string(augmented.get_num_steps());
    EXPECT_EQ(text_of([&] { (void)augmented.get_beta(999); }),
              "CTENETAug: get_beta(): step must be in [0, " + last + "], or -1 for the last step. Got: 999");
    EXPECT_EQ(text_of([&] { augmented.set_tolerance(-1.0); }),
              "CTENETAug: tol must be positive and finite. Got: -1");

    lars::CTSolverIENETAug grouped(d.X_map, d.D_map, d.y_map, two_groups(),
                                   {.normalize = false, .intercept = false, .lambda2 = 0.5});
    grouped.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string last_grouped = std::to_string(grouped.get_num_steps());
    EXPECT_EQ(text_of([&] { (void)grouped.get_beta(999); }),
              "CTIENETAug: get_beta(): step must be in [0, " + last_grouped +
              "], or -1 for the last step. Got: 999");
}


/** @brief The tag is no part of a saved state, and a loaded solver hands it to its inner solver again. */
TEST(CTSolverMessageTexts, TheInnerSolverOfALoadSpeaksUnderTheTag) {
    Data d;
    lars::CTSolverENETAug augmented(d.X_map, d.D_map, d.y_map,
                                    {.normalize = false, .intercept = false, .lambda2 = 0.5});
    augmented.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string file = ::testing::TempDir() + "ctrex_solver_texts_enet_aug.bin";
    augmented.save(file);

    auto loaded = lars::CTSolverENETAug::load(file, d.X_map, d.D_map);
    const std::string last = std::to_string(loaded.get_num_steps());
    EXPECT_EQ(text_of([&] { (void)loaded.get_beta(999); }),
              "CTENETAug: get_beta(): step must be in [0, " + last + "], or -1 for the last step. Got: 999");

    Data wider(40, 9);
    EXPECT_EQ(text_of([&] { (void)lars::CTSolverENETAug::load(file, wider.X_map, wider.D_map); }),
              "CTENETAug: load(): X and D must have the 8 and 8 columns of the saved state. Got: 9 and 9");
}


/** @brief A numeric punctuation that groups the digits of an integer and writes a decimal comma. */
struct GroupedDigits : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

/** @brief A text of a solver does not depend on the locale of the program. */
TEST(CTSolverMessageTexts, TheGlobalLocaleDoesNotChangeTheText) {
    Data d;
    lars::CTSolverLARS solver(d.X_map, d.D_map, d.y_map, {.normalize = false, .intercept = false});
    solver.execute_step(/*T_stop=*/2, /*early_stop=*/true);
    const std::string last = std::to_string(solver.get_num_steps());

    const std::locale before = std::locale::global(std::locale(std::locale::classic(), new GroupedDigits));
    std::ostringstream plain;
    plain << 12345 << " " << 0.5;
    const std::string step_text = text_of([&] { (void)solver.get_beta(12345); });
    const std::string tol_text = text_of([&] { solver.set_tolerance(-0.5); });
    std::locale::global(before);

    EXPECT_EQ(plain.str(), "12.345 0,5") << "a stream of the program groups the digits now";
    EXPECT_EQ(step_text, "CTLARS: get_beta(): step must be in [0, " + last + "], or -1 for the last step. Got: 12345");
    EXPECT_EQ(tol_text, "CTLARS: tol must be positive and finite. Got: -0.5");
}


/** @brief A writer refuses an entry that is not finite before it writes, and its text names the reader. */
TEST(CTSolverMessageTexts, AWriterNamesTheReaderAsTheWayAroundAnEntryThatIsNotFinite) {
    Data d;
    d.X(5, 2) = ct::Scalar(1.5, std::numeric_limits<double>::quiet_NaN());
    const ct::MatrixXcd D0 = d.D;
    for (const bool normalize : {true, false}) {
        // intercept alone makes a writer as well
        EXPECT_EQ(text_of([&] { lars::CTSolverLARS writer(d.X_map, d.D_map, d.y_map, {.normalize = normalize}); }),
                  "CTLARS: X(5, 2) is not finite (NaN or Inf in the real or imaginary part; 0-based indices). "
                  "Got: (1.5, NaN). A writer standardizes X in place, which turns that column into NaN: clean or "
                  "impute column 2 before constructing the solver, or construct a reader (normalize = false, "
                  "intercept = false).")
            << "normalize = " << normalize;
    }
    EXPECT_TRUE(d.D == D0) << "nothing is written before the refusal";
    EXPECT_EQ(text_of([&] { lars::CTSolverLARS reader(d.X_map, d.D_map, d.y_map,
                                                      {.normalize = false, .intercept = false}); }),
              "(no exception)");
}


/** @brief A dropped column is counted from 0 and says so. The recorded warning carries no tag. */
TEST(CTSolverMessageTexts, ADroppedColumnIsCountedFromZero) {
    Data d;
    d.X.col(3).setConstant(ct::Scalar(2.0, -1.0));
    lars::CTSolverLARS writer(d.X_map, d.D_map, d.y_map, {.intercept = true});
    const std::vector<std::string>& warnings = writer.get_warnings();
    const std::string expected = "column 3 (0-based) has a variance below the tolerance and was dropped.";
    EXPECT_TRUE(std::find(warnings.begin(), warnings.end(), expected) != warnings.end())
        << "warnings recorded: " << warnings.size() << (warnings.empty() ? "" : ", first: " + warnings.front());
    writer.restore();
}

}  // namespace ctrex::test::ctsolvers::ad::message_texts
