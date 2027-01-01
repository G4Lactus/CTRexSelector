// The end of a path of the informed elastic net, by its native form and by row augmentation. With a ridge the solver
// runs on a system with one more row per group, and a group without an active column has a row of zeros there. So
// the active system is full at n (n - 1 with an intercept) plus the number of groups that hold an active column. The
// step that fills it is the full least-squares step, and the path ends with it.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ctrex::test::ctsolvers::ad::full_system {

namespace {

namespace ct = ctrex::utils::types;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
using ctrex::ctsolvers::ad::CTSolverOptions;

/** @brief The sizes of a data set: n rows, p variables in groups of @p group neighbours, and L dummies. The signal
 *  lies in the groups first, first + 2 and first + 4. */
struct Size {
    const char* name;
    Eigen::Index n, p, L, group, first;
};

/** @brief The data sets of one size. */
struct DataSets {
    Size size;
    std::array<std::uint64_t, 4> seeds;
};

/** @brief With the ridge some groups hold no active column when the system is full, in the first size group 0 among
 *  them. In the third size the columns run out before it is full. In every step, with the ridge and at lambda2 = 0,
 *  the joining column leads the runner-up by more than 5e-7 of the first level, so rounding decides no entry. */
constexpr std::array<DataSets, 3> data_sets{{{{"p > n", 30, 60, 60, 5, 1}, {1007, 2246, 5318, 21790}},
                                             {{"n >= p", 45, 40, 80, 2, 0}, {794, 862, 1257, 1815}},
                                             {{"n >= p, few columns", 100, 40, 40, 5, 0}, {2, 3, 6, 7}}}};

/** @brief The data sets for with_copies(). When the system is full, a group holds no active column, and the column that
 *  filled it has a copy. */
constexpr std::array<DataSets, 2> data_sets_with_copies{{{{"p > n", 30, 60, 60, 4, 0}, {733, 986, 1142, 1409}},
                                                         {{"n >= p", 45, 40, 120, 2, 0}, {6, 213, 307, 739}}}};

/** @brief The ridge of the tests on columns of norm 1. */
constexpr double ridge = 3.0;

/** @brief A design matrix, a dummy matrix, a response and the group of every variable. */
struct GroupedData {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    Eigen::VectorXi groups;
};

/** @brief Seeded complex Gaussian columns of variance 1. */
ct::MatrixXcd drawn(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dummygen::generate_dummies(M, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    return M;
}

/** @brief The variables of a group share one column, each with a phase of its own and a tenth of noise. The first
 *  variables of three groups make the response, with noise of an eighth of its power. All columns have norm 1. */
GroupedData grouped_data(const Size& size, std::uint64_t seed) {
    const Eigen::Index n = size.n, p = size.p;
    const ct::MatrixXcd shared = drawn(n, p / size.group, seed);
    const ct::MatrixXcd phases = drawn(p, 1, seed + 100000);

    GroupedData data{0.1 * drawn(n, p, seed + 200000), drawn(n, size.L, seed + 300000), {}, Eigen::VectorXi(p)};
    for (Eigen::Index j = 0; j < p; ++j) {
        data.groups(j) = static_cast<int>(j / size.group);
        data.X.col(j) += std::polar(1.0, std::arg(phases(j, 0))) * shared.col(j / size.group);
    }
    data.X.colwise().normalize();
    data.D.colwise().normalize();

    ct::VectorXcd signal = ct::VectorXcd::Zero(n);
    for (const Eigen::Index m : {size.first, size.first + 2, size.first + 4}) {
        signal += ct::Scalar(1.0, 1.0) * data.X.col(m * size.group);
    }
    data.y = signal + signal.norm() / std::sqrt(8.0 * static_cast<double>(n)) * drawn(n, 1, seed + 400000).col(0);
    return data;
}

/** @brief Returns whether a column has a copy in with_copies(): the variables of a group make pairs, and with an odd
 *  number of them the last one stays alone. A dummy lies in the group of its variable. */
bool has_a_copy(const Size& size, std::size_t column) {
    return (static_cast<Eigen::Index>(column) % size.p) % size.group < size.group - size.group % 2;
}

/** @brief Makes every second column of a group, variable or dummy, a copy of its neighbour. */
GroupedData with_copies(const Size& size, GroupedData data) {
    for (ct::MatrixXcd* M : {&data.X, &data.D}) {
        for (Eigen::Index j = 0; j < M->cols(); ++j) {
            const Eigen::Index place = (j % size.p) % size.group;
            if (place % 2 == 1) { M->col(j) = M->col(j - 1); }
        }
    }
    return data;
}

/** @brief Returns the groups that hold one of the columns. */
std::set<int> groups_of(const std::vector<std::size_t>& columns, const GroupedData& data) {
    std::set<int> groups;
    for (const std::size_t j : columns) {
        groups.insert(data.groups(static_cast<Eigen::Index>(j) % data.groups.size()));
    }
    return groups;
}

/** @brief A solver of type T on its own copy of a data set. */
template <typename T>
struct OnACopy {
    ct::MatrixXcd X, D;
    ct::VectorXcd y;
    Eigen::Map<Eigen::MatrixXcd> X_map, D_map;
    Eigen::Map<Eigen::VectorXcd> y_map;
    T solver;

    OnACopy(const GroupedData& data, const CTSolverOptions& options)
        : X(data.X), D(data.D), y(data.y), X_map(X.data(), X.rows(), X.cols()), D_map(D.data(), D.rows(), D.cols()),
          y_map(y.data(), y.size()), solver(X_map, D_map, y_map, data.groups, options) {}

    // The maps point into the members
    OnACopy(const OnACopy&) = delete;
    OnACopy& operator=(const OnACopy&) = delete;
};

/** @brief The columns as given: no scaling, no centering. */
CTSolverOptions reader_options(double lambda2) {
    return CTSolverOptions{.normalize = false, .intercept = false, .lambda2 = lambda2};
}

/** @brief The number of rows that the data give to the rank. */
std::size_t data_rows(const GroupedData& data, const CTSolverOptions& options) {
    return static_cast<std::size_t>(data.X.rows()) - (options.intercept ? 1 : 0);
}

/** @brief Returns the step that fills the active system, from the actions of a path: the first one after which the
 *  active columns are as many as the data rows, plus the groups that hold one of them where lambda2 > 0. A dummy
 *  lies in the group of its variable. Without such a step it returns the number of columns: every one can join. */
std::size_t step_of_the_end(const std::vector<std::vector<int>>& actions, const GroupedData& data,
                            const CTSolverOptions& options) {
    const auto p = static_cast<std::size_t>(data.X.cols());
    const std::size_t rows = data_rows(data, options);
    std::size_t active = 0;
    std::set<int> groups_held;
    for (std::size_t step = 0; step < actions.size(); ++step) {
        for (const int action : actions[step]) {
            if (action < 0) { continue; }  // a refused column
            const std::size_t column = static_cast<std::size_t>(action) - 1;
            groups_held.insert(data.groups(static_cast<Eigen::Index>(column % p)));
            ++active;
        }
        if (active == rows + (options.lambda2 > 0.0 ? groups_held.size() : 0)) { return step + 1; }
    }
    return p + static_cast<std::size_t>(data.D.cols());
}

/** @brief Calls @p call with every data set of @p list and the text of a trace. */
template <std::size_t count, typename Call>
void for_each_data_set(const std::array<DataSets, count>& list, Call&& call) {
    const lg::ScopedWarningsOff quiet(true);
    for (const auto& [size, seeds] : list) {
        for (const std::uint64_t seed : seeds) {
            call(size, grouped_data(size, seed), std::string(size.name) + ", seed " + std::to_string(seed));
        }
    }
}

/** @brief The columns as given, or centered and scaled by the solver, which takes one row from the rank. */
std::array<CTSolverOptions, 2> reader_and_writer(double lambda2 = ridge) {
    CTSolverOptions writer = reader_options(lambda2);
    writer.normalize = true;
    writer.intercept = true;
    return {reader_options(lambda2), writer};
}

/** @brief The text of a trace: the data set, lambda2 and who standardizes. */
std::string text_of(const std::string& name, const CTSolverOptions& options) {
    return name + (options.lambda2 > 0.0 ? "" : ", lambda2 = 0") + (options.intercept ? ", writer" : ", reader");
}

/** @brief A file name in the temporary folder of the tests, removed at the end. */
class TemporaryFile {
public:
    TemporaryFile() {
        std::random_device device;
        path_ = ::testing::TempDir() + "ctrex_full_system_" + std::to_string(device()) + "_" +
                std::to_string(device()) + ".bin";
    }
    ~TemporaryFile() { std::remove(path_.c_str()); }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    /** @brief Returns the path of the file. */
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

/** @brief Names a typed test by its solver. */
struct NameOfASolver {
    template <typename T>
    static std::string GetName(int) {
        return std::is_same_v<T, lars::CTSolverIENET> ? "CTIENET" : "CTIENETAug";
    }
};

}  // namespace

/** @brief The tests of CT-IENET and of CT-IENET-Aug. */
template <typename T>
class CTSolverFullSystem : public ::testing::Test {};

using InformedSolvers = ::testing::Types<lars::CTSolverIENET, lars::CTSolverIENETAug>;
TYPED_TEST_SUITE(CTSolverFullSystem, InformedSolvers, NameOfASolver);

/** @brief A full path ends with the step that fills the active system: every step adds one column at a level of its
 *  own, and a later call changes nothing. Without a tie within 2^-32 the RSS there is at most the square of eps times
 *  the condition of the Gram matrix over its start, so below 1e-16 up to a condition of 4e7. One step earlier it is
 *  above 1e-7. With too few columns to fill the system the path ends when every column is active. At lambda2 = 0 no
 *  group has a row, so the system is full at the rank of the data. */
TYPED_TEST(CTSolverFullSystem, AFullPathEndsWithTheStepThatFillsTheActiveSystem) {
    for_each_data_set(data_sets, [](const Size& size, const GroupedData& data, const std::string& name) {
        for (const double lambda2 : {ridge, 0.0}) {
            for (const CTSolverOptions& options : reader_and_writer(lambda2)) {
                SCOPED_TRACE(text_of(name, options));
                OnACopy<TypeParam> run(data, options);
                run.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
                const std::vector<std::vector<int>> actions = run.solver.get_actions();
                const std::vector<double> rss = run.solver.get_rss();
                const ct::VectorXcd beta = run.solver.get_beta();

                const std::size_t end = step_of_the_end(actions, data, options);
                EXPECT_EQ(actions.size(), end) << "the path does not end with the step that fills the system";
                EXPECT_EQ(run.solver.get_num_actives(), end) << "one column per step";
                EXPECT_EQ(run.solver.get_lambda().size(), end) << "one level per column";
                EXPECT_TRUE(run.solver.get_dropped_indices().empty());

                const auto columns = static_cast<std::size_t>(size.p + size.L);
                const std::size_t group_rows = lambda2 > 0.0 ? static_cast<std::size_t>(size.p / size.group) : 0;
                if (columns < data_rows(data, options) + group_rows) {
                    EXPECT_EQ(end, columns);
                } else {
                    EXPECT_LE(rss.back(), 1e-16 * rss.front());
                }
                if (lambda2 > 0.0 && end < columns) {
                    const std::set<int> held = groups_of(run.solver.get_actives(), data);
                    EXPECT_LT(held.size(), group_rows) << "every group holds a column, so this data set tests nothing";
                    EXPECT_EQ(held.contains(0), size.first == 0) << "group 0 holds a column if the signal lies in it";
                }

                // Later calls, for the whole path and for one dummy more
                run.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
                run.solver.execute_step(run.solver.get_num_active_dummies() + 1, /*early_stop=*/true);
                EXPECT_EQ(run.solver.get_actions(), actions);
                EXPECT_EQ(run.solver.get_rss(), rss);
                EXPECT_TRUE(run.solver.get_beta() == beta);
            }
        }
    });
}

/** @brief A copy of an active column in the same group is tied with it, and a tied column gives a step the length 0.
 *  In a full system no column can join, so there the step is the full one also with a tied copy. The path ends with
 *  the fit and not one step in front of it, where the RSS of these data sets is above 1e-3 of its start. */
TYPED_TEST(CTSolverFullSystem, ATiedCopyDoesNotCutTheStepThatFillsTheSystem) {
    for_each_data_set(data_sets_with_copies, [](const Size& size, const GroupedData& drawn_data,
                                                const std::string& name) {
        const GroupedData data = with_copies(size, drawn_data);
        for (const CTSolverOptions& options : reader_and_writer()) {
            SCOPED_TRACE(text_of(name, options));
            OnACopy<TypeParam> run(data, options);
            run.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
            const std::vector<std::vector<int>> actions = run.solver.get_actions();
            const std::vector<std::size_t> actives = run.solver.get_actives();

            EXPECT_EQ(actions.size(), step_of_the_end(actions, data, options));
            EXPECT_LT(groups_of(actives, data).size(), static_cast<std::size_t>(size.p / size.group));
            EXPECT_TRUE(has_a_copy(size, actives.back())) << "no column is tied, so this data set tests nothing";
            const std::vector<double>& rss = run.solver.get_rss();
            EXPECT_LE(rss.back(), 1e-16 * rss.front()) << "the last step stops in front of the fit";
        }
    });
}

/** @brief A solver that is saved on the way and loaded ends its path with the same step as one that was never saved.
 *  Saved at the end and loaded, it adds nothing. */
TYPED_TEST(CTSolverFullSystem, ALoadedSolverEndsItsPathWithTheSameStep) {
    const TemporaryFile file;
    for_each_data_set(data_sets, [&file](const Size&, const GroupedData& data, const std::string& name) {
        for (const CTSolverOptions& options : reader_and_writer()) {
            SCOPED_TRACE(text_of(name, options));
            OnACopy<TypeParam> one(data, options);
            one.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
            const std::vector<std::vector<int>> actions = one.solver.get_actions();
            EXPECT_EQ(actions.size(), step_of_the_end(actions, data, options));

            OnACopy<TypeParam> saved(data, options);
            saved.solver.execute_step(/*T_stop=*/3, /*early_stop=*/true);
            ASSERT_LT(saved.solver.get_num_steps(), actions.size());
            saved.solver.save(file.path());
            TypeParam on_the_way = TypeParam::load(file.path(), saved.X_map, saved.D_map);
            on_the_way.execute_step(/*T_stop=*/0, /*early_stop=*/false);
            EXPECT_EQ(on_the_way.get_actions(), actions);
            EXPECT_EQ(on_the_way.get_rss(), one.solver.get_rss());

            one.solver.save(file.path());
            TypeParam at_the_end = TypeParam::load(file.path(), one.X_map, one.D_map);
            at_the_end.execute_step(/*T_stop=*/0, /*early_stop=*/false);
            EXPECT_EQ(at_the_end.get_actions(), actions);
            EXPECT_EQ(at_the_end.get_rss(), one.solver.get_rss());
        }
    });
}

/** @brief Columns of norm 1 and the same columns times sqrt(n - 1), with lambda2 times n - 1, give systems that
 *  differ by one factor. So the order of entry is the same up to the end of a full path. */
TYPED_TEST(CTSolverFullSystem, TheOrderOfEntryIsFreeOfTheUnitsOfTheColumns) {
    for_each_data_set(data_sets, [](const Size& size, const GroupedData& data, const std::string& name) {
        SCOPED_TRACE(name);
        const double squared_factor = static_cast<double>(size.n - 1);
        GroupedData scaled = data;
        scaled.X *= std::sqrt(squared_factor);
        scaled.D *= std::sqrt(squared_factor);

        OnACopy<TypeParam> at_norm_one(data, reader_options(ridge));
        OnACopy<TypeParam> at_large_norm(scaled, reader_options(ridge * squared_factor));
        at_norm_one.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        at_large_norm.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
        EXPECT_EQ(at_large_norm.solver.get_actives(), at_norm_one.solver.get_actives());
    });
}

/** @brief The native solver and the one by row augmentation run on the same system, so on a full path the same
 *  columns enter in the same order. */
TEST(CTSolverFullSystemTwins, BothSolversEnterTheSameColumnsInTheSameOrder) {
    for_each_data_set(data_sets, [](const Size&, const GroupedData& data, const std::string& name) {
        for (const CTSolverOptions& options : reader_and_writer()) {
            SCOPED_TRACE(text_of(name, options));
            OnACopy<lars::CTSolverIENET> native(data, options);
            OnACopy<lars::CTSolverIENETAug> augmented(data, options);
            native.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
            augmented.solver.execute_step(/*T_stop=*/0, /*early_stop=*/false);
            EXPECT_EQ(augmented.solver.get_actives(), native.solver.get_actives());
        }
    });
}

}  // namespace ctrex::test::ctsolvers::ad::full_system
