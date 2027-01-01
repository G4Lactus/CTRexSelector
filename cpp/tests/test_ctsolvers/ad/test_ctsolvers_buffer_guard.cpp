// The in-place contract of a T-solver: a writer (normalize or intercept on) claims the caller's X and D while
// it holds them standardized, gives them back at restore() or at its destruction, and refuses a step after it
// gave them back. A reader and a loaded solver never claim. Port of the reference's buffer guard tests.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/logging/logger.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../../support/complex_draws.hpp"
#include "../../support/quiet_control.hpp"

namespace bufreg = ctrex::utils::buffer_registry;
namespace ct = ctrex::utils::types;
namespace fx = ctrex::test::support;
namespace lars = ctrex::ctsolvers::ad::linear_model::lars_based;
namespace lg = ctrex::utils::logging;
namespace omp = ctrex::ctsolvers::ad::linear_model::omp_based;
namespace rnd = ctrex::utils::random;
namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
using ctrex::ctsolvers::ad::CTSolverOptions;
using ctrex::ctsolvers::ad::CTSolverScalingMode;

namespace ctrex::test::ctsolvers::ad::buffer_guard {

namespace {

using MatMap = Eigen::Map<Eigen::MatrixXcd>;
using VecMap = Eigen::Map<Eigen::VectorXcd>;

/** @brief A solver whose constructor throws after its base standardized X and D in place. */
struct ThrowsAfterTheBase : lars::CTSolverLARS {
    ThrowsAfterTheBase(MatMap& X, MatMap& D, VecMap& y, const CTSolverOptions& options)
        : lars::CTSolverLARS(X, D, y, options) {
        throw std::runtime_error("the derived constructor throws");
    }
};

/** @brief Returns the number of recorded warnings that hold both texts. */
std::size_t count_warnings(const std::vector<std::string>& warnings, const std::string& first,
                           const std::string& second) {
    return static_cast<std::size_t>(std::count_if(warnings.begin(), warnings.end(), [&](const std::string& w) {
        return w.find(first) != std::string::npos && w.find(second) != std::string::npos;
    }));
}

/** @brief Centers the columns of M and scales them as the mode does: to norm 1 under L2, and to the sample standard
 *  deviation 1 under ZSCORE. */
void standardize(ct::MatrixXcd& M, CTSolverScalingMode mode) {
    const double norm = mode == CTSolverScalingMode::L2 ? 1.0 : std::sqrt(static_cast<double>(M.rows() - 1));
    for (Eigen::Index j = 0; j < M.cols(); ++j) {
        M.col(j).array() -= M.col(j).mean();
        M.col(j) /= M.col(j).norm() / norm;
    }
}

} // namespace

/** @brief Data of the tests: n = 60, p = 20, L = 20, columns with means far from 0 and scales far from 1, and
 *  a response with three active variables. */
class CTSolverBufferGuardTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 60, p_ = 20, L_ = 20;
    ct::MatrixXcd X, D;
    ct::VectorXcd y;

    void SetUp() override {
        std::mt19937_64 rng(20261225u);
        rnd::Normal gauss;
        X.resize(n_, p_);
        D.resize(n_, L_);
        y.resize(n_);
        const ct::Scalar x_mean(3.0, -2.0), d_mean(-1.0, 4.0);
        for (Eigen::Index j = 0; j < p_; ++j) {
            for (Eigen::Index i = 0; i < n_; ++i) { X(i, j) = x_mean + fx::draw_complex(gauss, rng, 2.5); }
        }
        for (Eigen::Index j = 0; j < L_; ++j) {
            for (Eigen::Index i = 0; i < n_; ++i) { D(i, j) = d_mean + fx::draw_complex(gauss, rng, 0.4); }
        }
        y = 3.0 * X.col(2) - 2.0 * X.col(7) + 2.5 * X.col(11);
        for (Eigen::Index i = 0; i < n_; ++i) { y(i) += fx::draw_complex(gauss, rng); }
    }

    MatMap map_X() { return {X.data(), X.rows(), X.cols()}; }
    MatMap map_D() { return {D.data(), D.rows(), D.cols()}; }
    VecMap map_y() { return {y.data(), y.size()}; }

    static CTSolverOptions writer() { return CTSolverOptions{.normalize = true, .intercept = true}; }
    static CTSolverOptions reader() { return CTSolverOptions{.normalize = false, .intercept = false}; }

    bool x_is_claimed() const { return bufreg::is_claimed(X.data()); }
    bool d_is_claimed() const { return bufreg::is_claimed(D.data()); }
};

/** @brief A writer holds X and D while it lives, and a second writer of any family is refused with a text
 *  that says what to do. */
TEST_F(CTSolverBufferGuardTest, ASecondWriterOnAHeldMatrixIsRefused) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();

    lars::CTSolverLARS first(Xm, Dm, ym, writer());
    EXPECT_TRUE(first.holds_preprocessed());
    EXPECT_TRUE(x_is_claimed());
    EXPECT_TRUE(d_is_claimed());

    EXPECT_THROW(lars::CTSolverLARS second(Xm, Dm, ym, writer()), std::logic_error);
    EXPECT_THROW(lars::CTSolverENET third(Xm, Dm, ym, writer()), std::logic_error);
    EXPECT_THROW(omp::CTSolverOMP fourth(Xm, Dm, ym, writer()), std::logic_error);
    try {
        const lars::CTSolverLARS again(Xm, Dm, ym, writer());
        ADD_FAILURE() << "a second writer was built on a held matrix";
    } catch (const std::logic_error& e) {
        const std::string text = e.what();
        EXPECT_EQ(text.rfind("CTLARS: the input matrix X is already held by another live CT-solver or CT-Rex "
                             "selector", 0), 0u) << text;
        EXPECT_NE(text.find("normalize = false"), std::string::npos) << text;
        EXPECT_NE(text.find("restore()"), std::string::npos) << text;
    }

    // The refused constructions left the claims and the data of the first writer alone
    EXPECT_TRUE(first.holds_preprocessed());
    EXPECT_TRUE(x_is_claimed());
    EXPECT_TRUE(d_is_claimed());
    EXPECT_NO_THROW(first.execute_step(3, true));
}

/** @brief A solver that only centers and one that only scales are writers too. */
TEST_F(CTSolverBufferGuardTest, AnInterceptOnlyAndANormalizeOnlySolverClaim) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    {
        const lars::CTSolverLARS solver(Xm, Dm, ym, {.normalize = false, .intercept = true});
        EXPECT_TRUE(x_is_claimed());
        EXPECT_TRUE(d_is_claimed());
        solver.restore();
        EXPECT_FALSE(x_is_claimed());
    }
    {
        const lars::CTSolverLARS solver(Xm, Dm, ym, {.normalize = true, .intercept = false});
        EXPECT_TRUE(x_is_claimed());
        EXPECT_TRUE(d_is_claimed());
    }
    EXPECT_FALSE(x_is_claimed());
    EXPECT_FALSE(d_is_claimed());
}

/** @brief restore() gives the matrices back and releases the claims, once: the next writer may take them, and
 *  a second restore() moves nothing. */
TEST_F(CTSolverBufferGuardTest, RestoreGivesBackOnceAndReleasesTheClaims) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    const ct::MatrixXcd X0 = X, D0 = D;

    lars::CTSolverLARS first(Xm, Dm, ym, writer());
    first.execute_step(5, true);
    first.restore();
    EXPECT_FALSE(first.holds_preprocessed());
    EXPECT_FALSE(x_is_claimed());
    EXPECT_FALSE(d_is_claimed());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));

    const ct::MatrixXcd X_restored = X, D_restored = D;
    first.restore();
    EXPECT_EQ((X - X_restored).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((D - D_restored).cwiseAbs().maxCoeff(), 0.0);

    // The first solver lives on without a claim, so a second writer is built
    {
        const lars::CTSolverLARS second(Xm, Dm, ym, writer());
        EXPECT_TRUE(x_is_claimed());
    }
    EXPECT_FALSE(x_is_claimed());
}

/** @brief A writer that is destroyed without restore() writes X and D back and releases its claims, also when
 *  a derived constructor throws after the base standardized them. */
TEST_F(CTSolverBufferGuardTest, DestructionWritesBackAndReleasesTheClaims) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    const ct::MatrixXcd X0 = X, D0 = D;
    {
        const lars::CTSolverLARS solver(Xm, Dm, ym, writer());
        EXPECT_TRUE(x_is_claimed());
        EXPECT_FALSE(X.isApprox(X0, 1e-6));  // standardized in place
        EXPECT_FALSE(D.isApprox(D0, 1e-6));
    }
    EXPECT_FALSE(x_is_claimed());
    EXPECT_FALSE(d_is_claimed());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));

    // The data are as given again, so the next writer has no warning about standardized data
    {
        const lars::CTSolverLARS again(Xm, Dm, ym, writer());
        EXPECT_TRUE(again.get_warnings().empty());
    }

    EXPECT_THROW(ThrowsAfterTheBase bad(Xm, Dm, ym, writer()), std::runtime_error);
    EXPECT_FALSE(x_is_claimed());
    EXPECT_FALSE(d_is_claimed());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));
}

/** @brief A move hands the claims and the duty to write back to the new object. The object that was moved
 *  from writes nothing at its destruction. */
TEST_F(CTSolverBufferGuardTest, AMoveHandsOverTheClaimsAndTheWriteBack) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    const ct::MatrixXcd X0 = X;
    {
        lars::CTSolverLARS source(Xm, Dm, ym, writer());
        const lars::CTSolverLARS target(std::move(source));
        EXPECT_FALSE(source.holds_preprocessed());
        EXPECT_TRUE(target.holds_preprocessed());
        EXPECT_TRUE(x_is_claimed());
        EXPECT_THROW(lars::CTSolverLARS other(Xm, Dm, ym, writer()), std::logic_error);
    }
    EXPECT_FALSE(x_is_claimed());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));  // written back exactly once
}

/** @brief A reader never claims and never writes, also next to a live writer, and a loaded solver is a
 *  reader: the writer that saved it keeps its claim and its duty. */
TEST_F(CTSolverBufferGuardTest, AReaderAndALoadedSolverNeverClaim) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    const ct::MatrixXcd X0 = X;
    ct::MatrixXcd X_standardized, D_standardized;
    const std::string checkpoint = ::testing::TempDir() + "ctsolver_buffer_guard.bin";
    {
        const lars::CTSolverLARS alone(Xm, Dm, ym, reader());
        EXPECT_FALSE(alone.holds_preprocessed());
        EXPECT_FALSE(x_is_claimed());
        alone.restore();
        EXPECT_EQ((X - X0).cwiseAbs().maxCoeff(), 0.0);
    }
    {
        lars::CTSolverLARS held(Xm, Dm, ym, writer());
        held.execute_step(4, true);
        held.save(checkpoint);

        // Readers on the standardized matrices of the writer are the pattern of a selector
        EXPECT_NO_THROW({
            lars::CTSolverLARS beside(Xm, Dm, ym, reader());
            beside.execute_step(3, true);
        });

        X_standardized = X;
        D_standardized = D;
        {
            const auto resumed = lars::CTSolverLARS::load(checkpoint, Xm, Dm);
            EXPECT_EQ(resumed.get_num_steps(), held.get_num_steps());
            EXPECT_FALSE(resumed.holds_preprocessed());
            resumed.restore();
        }
        EXPECT_EQ((X - X_standardized).cwiseAbs().maxCoeff(), 0.0);  // the loaded solver wrote nothing
        EXPECT_TRUE(held.holds_preprocessed());
        EXPECT_TRUE(x_is_claimed());
    }
    EXPECT_FALSE(x_is_claimed());
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    X = X_standardized;
    D = D_standardized;
    {
        const auto resumed = lars::CTSolverLARS::load(checkpoint, Xm, Dm);
        EXPECT_FALSE(x_is_claimed());
        EXPECT_FALSE(d_is_claimed());
    }
    std::remove(checkpoint.c_str());
}

/** @brief After restore() gave X and D back, the state of the solver fits them standardized: a step refuses,
 *  the path stays readable, and reconnect() to matrices in that state lets the solver go on. */
TEST_F(CTSolverBufferGuardTest, AStepAfterRestoreRefusesUntilReconnect) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();

    lars::CTSolverLARS solver(Xm, Dm, ym, writer());
    solver.execute_step(2, true);
    ct::MatrixXcd X_standardized = X, D_standardized = D;
    const ct::VectorXcd beta = solver.get_beta(-1);
    const auto steps_before = solver.get_num_steps();
    solver.restore();
    try {
        solver.execute_step(4, true);
        ADD_FAILURE() << "a step ran on matrices that were given back";
    } catch (const std::logic_error& e) {
        EXPECT_STREQ(e.what(), "CTLARS: execute_step(): restore() gave X and D back, and the state of the solver "
                               "fits them standardized. Construct a new solver, or reconnect() it to matrices in "
                               "that state.");
    }
    EXPECT_EQ((solver.get_beta(-1) - beta).cwiseAbs().maxCoeff(), 0.0);

    MatMap X_map(X_standardized.data(), n_, p_);
    MatMap D_map(D_standardized.data(), n_, L_);
    solver.reconnect(X_map, D_map);
    EXPECT_NO_THROW(solver.execute_step(4, true));
    EXPECT_GT(solver.get_num_steps(), steps_before);
}

/** @brief A writer that holds its matrices binds only the same ones again, because it writes back through its
 *  views. A reader binds other matrices, and a restored writer does when their columns are standardized. */
TEST_F(CTSolverBufferGuardTest, AWriterThatHoldsItsMatricesBindsNoOthers) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    const ct::MatrixXcd X0 = X, D0 = D;
    ct::MatrixXcd X2 = X, D2 = D;
    MatMap X2m(X2.data(), n_, p_);
    MatMap D2m(D2.data(), n_, L_);
    {
        lars::CTSolverLARS holder(Xm, Dm, ym, writer());
        try {
            holder.reconnect(X2m, D2m);
            ADD_FAILURE() << "a writer that holds its matrices bound other ones";
        } catch (const std::invalid_argument& e) {
            EXPECT_EQ(std::string(e.what()).rfind("CTLARS: reconnect(): the solver holds X and D preprocessed in "
                                                  "place", 0), 0u) << e.what();
        }
        EXPECT_TRUE(holder.holds_preprocessed());

        MatMap same_X(X.data(), n_, p_);
        MatMap same_D(D.data(), n_, L_);
        EXPECT_NO_THROW(holder.reconnect(same_X, same_D));
        EXPECT_TRUE(holder.holds_preprocessed());
    }
    // The writer gave its own matrices back, and the other ones were never written
    EXPECT_TRUE(X.isApprox(X0, 1e-12));
    EXPECT_TRUE(D.isApprox(D0, 1e-12));
    EXPECT_EQ((X2 - X0).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((D2 - D0).cwiseAbs().maxCoeff(), 0.0);

    lars::CTSolverLARS plain(Xm, Dm, ym, reader());
    EXPECT_NO_THROW(plain.reconnect(X2m, D2m));
    lars::CTSolverLARS restored(Xm, Dm, ym, writer());
    const ct::MatrixXcd X_standardized = X, D_standardized = D;
    restored.restore();
    EXPECT_THROW(restored.reconnect(X2m, D2m), std::invalid_argument) << "raw columns";
    X2 = X_standardized;
    D2 = D_standardized;
    EXPECT_NO_THROW(restored.reconnect(X2m, D2m));
}

/** @brief A writer on matrices that were standardized already in its scaling mode, L2 by default, warns for X and
 *  for D and runs. A reader on them is silent, and so is a writer of the other mode, which changes the scale. A mean
 *  counts as zero relative to its column, so the units of the data do not matter. */
TEST_F(CTSolverBufferGuardTest, AWriterOnStandardizedDataWarns) {
    const lg::ScopedWarningsOff quiet(true);  // the warnings are read from the solvers
    {
        auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
        const lars::CTSolverLARS raw(Xm, Dm, ym, writer());
        EXPECT_TRUE(raw.get_warnings().empty());
    }

    ct::MatrixXcd Xs = X, Ds = D;
    standardize(Xs, CTSolverScalingMode::ZSCORE);
    standardize(Ds, CTSolverScalingMode::ZSCORE);
    MatMap Xm(Xs.data(), n_, p_);
    MatMap Dm(Ds.data(), n_, L_);
    auto ym = map_y();
    {
        CTSolverOptions zscore = writer();
        zscore.scaling_mode = CTSolverScalingMode::ZSCORE;
        EXPECT_EQ(lars::CTSolverLARS(Xm, Dm, ym, zscore).get_warnings().size(), 2u) << "for X and for D";
        EXPECT_TRUE(lars::CTSolverLARS(Xm, Dm, ym, writer()).get_warnings().empty());
    }

    Xs = X;
    Ds = D;
    standardize(Xs, CTSolverScalingMode::L2);
    standardize(Ds, CTSolverScalingMode::L2);
    {
        const lars::CTSolverLARS again(Xm, Dm, ym, writer());
        EXPECT_EQ(count_warnings(again.get_warnings(), "the input matrix X was already centered and at unit scale",
                                 "precentered = true"), 1u);
        EXPECT_EQ(count_warnings(again.get_warnings(), "the input matrix D was already centered and at unit scale",
                                 "restore()"), 1u);
    }
    {
        const lars::CTSolverLARS silent(Xm, Dm, ym, reader());
        EXPECT_TRUE(silent.get_warnings().empty());
    }

    // Data in units of 1e-12 with means far from 0 in these units are not centered, and no warning comes.
    // The same data, centered, are: the test is relative to the columns.
    ct::MatrixXcd X_small = 1e-12 * X, D_small = 1e-12 * D;
    MatMap X_small_map(X_small.data(), n_, p_);
    MatMap D_small_map(D_small.data(), n_, L_);
    const CTSolverOptions centering{.normalize = false, .intercept = true};
    {
        const lars::CTSolverLARS off_center(X_small_map, D_small_map, ym, centering);
        EXPECT_TRUE(off_center.get_warnings().empty());
    }
    X_small.rowwise() -= X_small.colwise().mean().eval();
    D_small.rowwise() -= D_small.colwise().mean().eval();
    {
        const lars::CTSolverLARS centered(X_small_map, D_small_map, ym, centering);
        EXPECT_EQ(count_warnings(centered.get_warnings(), "the input matrix X was already centered (every",
                                 "moves the data by rounding"), 1u);
        EXPECT_EQ(count_warnings(centered.get_warnings(), "the input matrix D was already centered (every",
                                 "moves the data by rounding"), 1u);
    }
}

/** @brief A selector and a writer solver share the registry: each is refused on a matrix that the other
 *  holds, and a reader is built next to a live selector. */
TEST_F(CTSolverBufferGuardTest, ASelectorAndAWriterShareTheRegistry) {
    auto Xm = map_X(); auto Dm = map_D(); auto ym = map_y();
    auto control = fx::quiet_control<tc::CTRexControl>(7);
    control.K = 5;
    control.max_dummy_multiplier = 2;
    {
        const tc::CTRexSelector selector(Xm, ym, 0.2, control);
        EXPECT_TRUE(x_is_claimed());
        EXPECT_THROW(lars::CTSolverLARS refused(Xm, Dm, ym, writer()), std::logic_error);
        EXPECT_FALSE(d_is_claimed());  // the refused writer holds nothing
        EXPECT_NO_THROW(lars::CTSolverLARS beside(Xm, Dm, ym, reader()));
    }
    EXPECT_FALSE(x_is_claimed());
    {
        const lars::CTSolverLARS holder(Xm, Dm, ym, writer());
        EXPECT_THROW(tc::CTRexSelector refused(Xm, ym, 0.2, control), std::logic_error);
        holder.restore();
        EXPECT_NO_THROW(tc::CTRexSelector built(Xm, ym, 0.2, control));
    }
    EXPECT_FALSE(x_is_claimed());
}

} /* End of namespace ctrex::test::ctsolvers::ad::buffer_guard */
