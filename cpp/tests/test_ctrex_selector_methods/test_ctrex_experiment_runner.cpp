#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include <ctrex_utils/datageneration/utils_dummygen.hpp>
#include <ctrex_selector_methods/ctrex_utils/ctrex_experiment_runner.hpp>

namespace er = ctrex::ctrex_selector_methods::ctrex_utils;
namespace dg = ctrex::ctrex_utils::datageneration::dummygen;
namespace lars = ctrex::ctsolvers::linear_model::lars_based;
namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::ctrex_selector_methods {

namespace {

/** Column-standardized complex Gaussian test matrix (unit L2 columns). */
ct::MatrixXcd standardizedMatrix(Eigen::Index n, Eigen::Index p,
                                 std::uint64_t seed) {
    ct::MatrixXcd M(n, p);
    dg::generate_dummies(M, static_cast<std::size_t>(n),
                         static_cast<std::size_t>(p), seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        M.col(j).array() -= M.col(j).mean();
        M.col(j) /= M.col(j).norm();
    }
    return M;
}

/** Runner probe whose solver factory throws for one chosen experiment. */
class ThrowingRunner : public er::ExperimentRunner {
public:
    using er::ExperimentRunner::ExperimentRunner;

    int throw_at = 1;

protected:
    std::unique_ptr<ctrex::ctsolvers::CTSolver_Base> makeSolver(int k) override {
        if (k == throw_at) {
            throw std::invalid_argument("probe: injected solver failure");
        }
        return er::ExperimentRunner::makeSolver(k);
    }
};

} /* anonymous namespace */

class ExperimentRunnerTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 30;
    static constexpr Eigen::Index p_ = 5;
    static constexpr Eigen::Index nd_ = 8;
    static constexpr int K_ = 4;

    ct::MatrixXcd X_;
    ct::VectorXcd y_;

    void SetUp() override {
        X_ = standardizedMatrix(n_, p_, 42);
        // Response correlated with the design so paths make progress
        ct::MatrixXcd noise = standardizedMatrix(n_, 1, 43);
        y_ = X_ * ct::VectorXcd::Ones(p_) + 0.5 * noise.col(0);
        y_.array() -= y_.mean();
    }

    std::vector<ct::MatrixXcd> dummyBlocks() const {
        std::vector<ct::MatrixXcd> blocks;
        blocks.reserve(K_);
        for (int k = 0; k < K_; ++k) {
            blocks.push_back(standardizedMatrix(
                n_, nd_, 1000u + static_cast<std::uint64_t>(k)));
        }
        return blocks;
    }

    template <typename Runner>
    void setDesign(Runner& runner) const {
        Eigen::Map<const Eigen::MatrixXcd> Xm(X_.data(), n_, p_);
        Eigen::Map<const Eigen::VectorXcd> ym(y_.data(), n_);
        runner.setDesign(Xm, ym, dummyBlocks());
    }
};

TEST_F(ExperimentRunnerTest, RunsAndAggregates) {
    // Baseline smoke for the makeSolver seam: identical behavior through the
    // virtual factory (the selector-level suites cover the statistics).
    er::ExperimentRunner runner(K_, p_, 1e-12, /*parallel=*/true);
    setDesign(runner);
    const auto results = runner.run(1);
    EXPECT_EQ(results.phi_T_mat.rows(), p_);
    EXPECT_EQ(results.phi_T_mat.cols(), 1);
    EXPECT_EQ(results.Phi.size(), p_);
}

TEST_F(ExperimentRunnerTest, ThrowInLoopPropagatesParallel) {
    // Regression: an exception thrown inside the OpenMP experiment loop used
    // to escape the structured block and std::terminate() the process. It
    // must surface as the original exception at the call site.
    ThrowingRunner runner(K_, p_, 1e-12, /*parallel=*/true);
    setDesign(runner);
    try {
        runner.run(1);
        FAIL() << "run() must propagate the injected exception.";
    } catch (const std::invalid_argument& e) {
        EXPECT_TRUE(std::strstr(e.what(), "injected solver failure") != nullptr)
            << "unexpected message: " << e.what();
    }
}

TEST_F(ExperimentRunnerTest, ThrowInLoopPropagatesSerial) {
    // The serial path still executes inside an (inactive) OpenMP region —
    // if(false) creates the region on a single thread, so an unguarded throw
    // terminates there too. Both paths must behave identically.
    ThrowingRunner runner(K_, p_, 1e-12, /*parallel=*/false);
    setDesign(runner);
    EXPECT_THROW(runner.run(1), std::invalid_argument);
}

TEST_F(ExperimentRunnerTest, UsableErrorFreeExperimentsAfterThrow) {
    // After a propagated failure the error-free experiments remain warm;
    // a probe that stops throwing can finish the remaining one.
    ThrowingRunner runner(K_, p_, 1e-12, /*parallel=*/true);
    setDesign(runner);
    EXPECT_THROW(runner.run(1), std::invalid_argument);
    runner.throw_at = -1;
    const auto results = runner.run(1);
    EXPECT_EQ(results.Phi.size(), p_);
}

} /* End of namespace ctrex::test::ctrex_selector_methods */
