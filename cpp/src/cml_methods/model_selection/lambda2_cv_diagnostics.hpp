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
 * lambda2_cv_diagnostics).
 *
 * @details The selectors resolve lambda2 internally and used to expose only
 * the pick, so a boundary solution or a binding path truncation was invisible
 * to the caller. This struct is filled next to the value; see
 * `CTRexGVSSelector::get_lambda2_cv_diagnostics()`.
 */
// ===================================================================================

// Eigen includes
#include <Eigen/Core>

// ===================================================================================

// Embedded into namespace ctrex::cml_methods::model_selection
namespace ctrex::cml_methods::model_selection {

// ===================================================================================

/**
 * @brief What a lambda2 CV tuner did.
 *
 * @details `ran == false` means that no tuner executed: lambda2 was
 * user-supplied or is a fixed default. The structural fields are specific to the 2D IEN-geometry tuner
 * (`InformedElasticNetCV`); the other methods fill only `ran` and `seconds`.
 */
struct Lambda2CVDiagnostics {
    /** @brief A CV tuner ran (false: lambda2 came from the caller or is a fixed default). */
    bool ran = false;

    /** @brief Wall-clock seconds spent resolving lambda2. */
    double seconds = 0.0;

    /** @brief Number of lambda2 values whose profiled lambda_1 optimum
     *  landed on a truncation edge. Zero is the healthy case: the path
     *  truncation never touched the answer. Nonzero means boundary
     *  solutions — raise `dfmax_ratio` or lower `lambda1_min_ratio`. */
    Eigen::Index num_profile_at_edge = 0;

    /** @brief Support cap (glmnet `dfmax`) applied, or -1 when disabled. */
    Eigen::Index support_cap = -1;

    /** @brief p <= `support_cap`: the cap cannot bind, so the run pays the
     *  full cost of the deviance rules alone. Explains an expensive tuner
     *  call on a small-p design. */
    bool low_dimensional = false;
};

// ===================================================================================

} /* End of namespace ctrex::cml_methods::model_selection */

#endif /* CML_METHODS_MODEL_SELECTION_LAMBDA2_CV_DIAGNOSTICS_HPP */
