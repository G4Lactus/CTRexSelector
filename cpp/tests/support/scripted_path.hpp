// ===================================================================================
// scripted_path.hpp
// ===================================================================================
#ifndef CTREX_TESTS_SUPPORT_SCRIPTED_PATH_HPP
#define CTREX_TESTS_SUPPORT_SCRIPTED_PATH_HPP
// ===================================================================================
/**
 * @file scripted_path.hpp
 *
 * @brief A selector whose random experiments replay given paths, so that a test knows every vote.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// ctrex_selector_methods includes
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_experiment_runner.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

// ===================================================================================

namespace ctrex::test::support {

/** @brief Solver probe that replays a fixed sparse path and computes nothing. */
class ScriptedSolver : public ctrex::ctsolvers::ad::CTSolverBase {
public:
    explicit ScriptedSolver(ctrex::ctsolvers::ad::SparseBetaPath path)
        : path_(std::move(path)) {}

    void execute_step(std::size_t /*T_stop*/, bool /*early_stop*/) override {}

    std::string solver_type_to_string() const override { return "ScriptedSolver"; }

    ctrex::ctsolvers::ad::SparseBetaPath get_beta_path() const override { return path_; }

private:
    ctrex::ctsolvers::ad::SparseBetaPath path_;
};

/** @brief Runner probe whose experiment k replays path k, or the only path. */
class PathRunner : public ctrex::ctrex_selector_methods::ad::utils::experiment_runner::ExperimentRunner {
public:
    PathRunner(int K, Eigen::Index p, std::vector<ctrex::ctsolvers::ad::SparseBetaPath> paths)
        : ExperimentRunner(K, p), paths_(std::move(paths)) {}

protected:
    std::unique_ptr<ctrex::ctsolvers::ad::CTSolverBase> make_solver(int k) override {
        return std::make_unique<ScriptedSolver>(paths_[static_cast<std::size_t>(k) % paths_.size()]);
    }

private:
    std::vector<ctrex::ctsolvers::ad::SparseBetaPath> paths_;
};

/** @brief Selector probe whose experiments replay scripted paths. prepare_dummies_for_L_step() still draws the dummy
 *  blocks, which the scripted solvers never read. */
class ScriptedPathSelector : public ctrex::ctrex_selector_methods::ad::ctrex_core::CTRexSelector {
public:
    using CTRexSelector::CTRexSelector;

    /** @brief Replaces the runner by a PathRunner: one path per experiment, or one for all of them. */
    void replay(std::vector<ctrex::ctsolvers::ad::SparseBetaPath> paths) {
        experiment_runner_ = std::make_unique<PathRunner>(static_cast<int>(ctrex_control_.K), p_, std::move(paths));
    }
};

/** @brief Returns a path over p predictors on which the t-th step brings the t-th dummy, and the predictors
 *  active[t - 1] are active with it. */
inline ctrex::ctsolvers::ad::SparseBetaPath path_of(std::size_t p,
                                                    const std::vector<std::vector<std::size_t>>& active) {
    ctrex::ctsolvers::ad::SparseBetaPath path;
    path.p_total = p + active.size();
    path.steps.resize(active.size() + 1);  // step 0: the empty start
    for (std::size_t t = 1; t <= active.size(); ++t) {
        auto& step = path.steps[t];
        step.idx = active[t - 1];
        for (std::size_t dummy = 0; dummy < t; ++dummy) { step.idx.push_back(p + dummy); }
        step.val.assign(step.idx.size(), ct::Scalar(1.0, 0.0));
    }
    return path;
}

} /* End of namespace ctrex::test::support */

#endif /* CTREX_TESTS_SUPPORT_SCRIPTED_PATH_HPP */
