// ===================================================================================
// lambda2_cv_diagnostics.hpp
// ===================================================================================
#ifndef CML_METHODS_MODEL_SELECTION_LAMBDA2_CV_DIAGNOSTICS_HPP
#define CML_METHODS_MODEL_SELECTION_LAMBDA2_CV_DIAGNOSTICS_HPP
// ===================================================================================
/**
 * @file lambda2_cv_diagnostics.hpp
 *
 * @brief Health record of one lambda2 CV tuner run, reported alongside the
 * value the tuner returned (port of the real-valued reference's
 * Lambda2CVDiagnostics).
 *
 * @details The selectors resolve lambda2 internally, and the pick alone does
 * not show a boundary solution or a binding path truncation. This struct is
 * filled next to the value; see
 * `CTRexGVSSelector::get_lambda2_cv_diagnostics()`. A pick on a boundary is
 * used as it is, and the selector warns with `boundary_pick_message()`. It
 * warns with `nonconvergence_message()` when fits did not converge.
 */
// ===================================================================================

// std includes
#include <string>

// Eigen includes
#include <Eigen/Core>

// utils includes
#include <cutils/number_text.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::model_selection
namespace ctrex::ml_methods::model_selection {

// ===================================================================================

/**
 * @brief What a lambda2 CV tuner did.
 *
 * @details `ran == false` means that no tuner executed: lambda2 was
 * user-supplied or is a fixed default. Every tuner fills `ran`, `seconds`, the
 * three fields of the grid and `num_nonconverged`. The fields below them are
 * specific to the 2D IEN-geometry tuner (`InformedElasticNetCV`).
 */
struct Lambda2CVDiagnostics {
    /** @brief A CV tuner ran (false: lambda2 came from the caller or is a fixed default). */
    bool ran = false;

    /** @brief Wall-clock seconds spent resolving lambda2. */
    double seconds = 0.0;

    /** @brief 0-based index of the returned lambda2 on the grid of the tuner. The grid of `ElasticNetCV`
     *  descends, and that of `InformedElasticNetCV` ascends. 0 beside a `grid_size` of 0 when no tuner ran. */
    Eigen::Index grid_index = 0;

    /** @brief Number of lambda2 values on the grid of the tuner. 0 when no tuner ran. */
    Eigen::Index grid_size = 0;

    /** @brief The returned lambda2 is the first or the last value of the grid, so it is an edge of the search
     *  and no optimum of the cross-validation. The last value of a grid that the deviance rules of
     *  `ElasticNetCV` cut short does not count: the fit is saturated there. */
    bool at_grid_edge = false;

    /** @brief Number of fits of the cross-validation, on the full data and on every fold, that stopped at the limit
     *  of the sweeps without convergence. Zero is the healthy case. */
    Eigen::Index num_nonconverged = 0;

    /** @brief Number of lambda2 values whose profiled lambda_1 optimum
     *  landed on a truncation edge. Zero is the healthy case: the path
     *  truncation never touched the answer. Nonzero means boundary
     *  solutions, which a larger CTRexGVSControl::cv_dfmax_ratio moves. */
    Eigen::Index num_profile_at_edge = 0;

    /** @brief The profiled lambda_1 optimum of the returned lambda2 is the last fitted point of its lambda_1
     *  path, which the support cap, a deviance rule or the end of the grid sets. */
    bool profile_at_edge = false;

    /** @brief `profile_at_edge`, and the support cap ended that path. A larger `dfmax_ratio` moves this edge. */
    bool profile_at_support_cap = false;

    /** @brief Support cap (glmnet `dfmax`) applied, or -1 when disabled. */
    Eigen::Index support_cap = -1;

    /** @brief The ratio behind `support_cap` as it was passed: its share of the smallest training fold, where a
     *  value <= 0 switches the cap off. 0 when no IEN-geometry tuner ran. */
    double dfmax_ratio = 0.0;

    /** @brief p <= `support_cap`, or no cap: the cap cannot bind, so the run
     *  pays the full cost of the deviance rules alone. Explains an expensive
     *  tuner call on a small-p design. */
    bool low_dimensional = false;
};


/** @brief Writes the place of the returned lambda2 on its grid into the record (reference: record_grid_pick()).
 *  @param record The record to fill: `grid_index`, `grid_size` and `at_grid_edge`.
 *  @param index 0-based index of the returned lambda2. @param grid_size Number of values on the grid.
 *  @param upper_edge_benign The deviance rules cut the grid short, so its last value is no edge. */
inline void record_grid_pick(Lambda2CVDiagnostics& record, Eigen::Index index, Eigen::Index grid_size,
                             bool upper_edge_benign = false) {
    record.grid_index = index;
    record.grid_size = grid_size;
    record.at_grid_edge = index == 0 || (index == grid_size - 1 && !upper_edge_benign);
}


/** @brief Returns the warning for a pick on a boundary, or an empty text when neither `at_grid_edge` nor
 *  `profile_at_edge` is set (reference: boundary_pick_message()).
 *  @param record The record of the run. @param method Name of the lambda2 method that ran.
 *  @param lambda2 The value of the run, as the caller sees it. */
inline std::string boundary_pick_message(const Lambda2CVDiagnostics& record, const std::string& method,
                                         double lambda2) {
    if (!record.at_grid_edge && !record.profile_at_edge) { return {}; }
    std::string text = "the rule " + method + " returned lambda2 = " + ctrex::utils::text::number(lambda2) +
                       " from the edge of its search.";
    if (record.at_grid_edge) {
        text += " It is the " + std::string(record.grid_index == 0 ? "first" : "last") + " of the " +
                std::to_string(record.grid_size) + " values of its grid, so it is no optimum of the "
                "cross-validation, whose curve is flat or still falls there.";
    }
    if (record.profile_at_edge) {
        text += " The lambda_1 that belongs to it is the last point of its path.";
    }
    if (record.profile_at_support_cap) {
        text += " The support cap of " + std::to_string(record.support_cap) + " nonzero coefficients ended the "
                "path (cv_dfmax_ratio = " + ctrex::utils::text::number(record.dfmax_ratio) +
                "), and a larger ratio moves it.";
    }
    return text + " The value is used as it is. Give lambda2 a value, or leave lambda2_method at its default.";
}


/** @brief Returns the warning for a cross-validation that holds fits without convergence, or an empty text when every
 *  fit converged.
 *  @param record The record of the run. @param method Name of the lambda2 method that ran.
 *  @param lambda2 The value of the run, as the caller sees it. */
inline std::string nonconvergence_message(const Lambda2CVDiagnostics& record, const std::string& method,
                                          double lambda2) {
    if (record.num_nonconverged == 0) { return {}; }
    return "the cross-validation of the rule " + method + " holds " + std::to_string(record.num_nonconverged) +
           (record.num_nonconverged == 1 ? " fit" : " fits") + " that stopped at the limit of the sweeps without "
           "convergence. Columns that are almost equal can cause it. The tolerance does not bound the error of "
           "lambda2 = " + ctrex::utils::text::number(lambda2) + " then. The value is used as it is. Give lambda2 a "
           "value, or leave lambda2_method at its default.";
}

// ===================================================================================

} /* End of namespace ctrex::ml_methods::model_selection */

#endif /* CML_METHODS_MODEL_SELECTION_LAMBDA2_CV_DIAGNOSTICS_HPP */
