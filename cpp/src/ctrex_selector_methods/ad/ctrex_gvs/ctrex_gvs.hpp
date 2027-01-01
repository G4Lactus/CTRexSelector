// ===================================================================================
// ctrex_gvs.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_GVS_CTREX_GVS_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_GVS_CTREX_GVS_HPP
// ===================================================================================
/**
 * @file ctrex_gvs.hpp
 *
 * @brief Complex T-Rex selector with Grouped Variable Selection (GVS).
 *
 * @details Complex T-Rex GVS on the SOLVER-ENCAPSULATED architecture of
 * the real-valued TRexSelector reference:
 *
 * 1. Grouping: EITHER hierarchical clustering of the columns of the working
 *    design (centered under CTRexControl::center) on the coherence distance 1 - |rho| with a
 *    fixed-height cut at 1 - corr_max (Route 2, default; a dynamic
 *    tree cut is intentionally not supported), OR a user-supplied flat
 *    prior cluster assignment (Route 1, prior_groups — oracle groupings
 *    for benchmarks).
 * 2. Cluster-aware dummies: per replicate block and cluster, a Gaussian draw
 *    D_c of the kind CTRexControl::dummy_distribution.
 *    - MATCHED (default): [Re D_c, Im D_c] = G F with G iid N(0, 1) and F a
 *      real factor of U^T U / (n - 1), U = [Re X_c, Im X_c]. D_c has the
 *      covariance and the pseudo-covariance of its cluster, so D_c^H D_c is
 *      X_c^H X_c and D_c^T D_c is X_c^T X_c on average, and the dummies of a
 *      real cluster are real. F is U / sqrt(n - 1) for a cluster of n / 2
 *      members and more, else the symmetric root for members of norm 1, set
 *      back by their norms (CTRexGVSControl::svd_method). Both follow X
 *      continuously, also where a cluster is singular.
 *    - COMPLEX_GAUSSIAN: the cluster dummy of the published selector,
 *      D_c = W L^H with W iid CN(0, 1) and L the complex Cholesky factor of
 *      the moment matrix sigma = X_c^H X_c / (n - 1), so that D_c^H D_c is
 *      X_c^H X_c on average. It is proper: D_c^T D_c is 0 on average.
 *    Dummy column j of a block is drawn for the cluster of variable j, the
 *    group the IEN solvers give it, also where the variables of a cluster do
 *    not stand side by side.
 * 3. Solver-encapsulated penalties: GVS hands the runner the PLAIN
 *    working X, dummy blocks whose realized column norms are KEPT (the
 *    chi fluctuation is part of the dummy null, reference convention),
 *    and the working response. X and y are centered only under
 *    CTRexControl::center, and a dummy keeps the share of its mean that
 *    the base selector reads from X. The penalty lives in the solver, and
 *    one field names it on both tracks, CTRexControl::solver_type:
 *    - EN:  the native CTENET (Gram modification, default) or CTENET_AUG
 *            (row-augmented wrapper).
 *    - IEN: the native pathwise CTIENET (the default CTENET stands for it)
 *            or CTIENET_AUG (Theorem-1 group-augmented wrapper).
 *    The wrapper is the cross-check of its native twin and gets the same
 *    inputs. Their coefficient paths agree up to rounding at the default
 *    tolerance.
 * 4. lambda2, unless given explicitly, by lambda2_method: by default (AUTO)
 *    the fixed value default_lambda2 on both tracks. The rules are options.
 *    CV_1SE_CCD is made for the EN track, and CV_1SE_IEN_CCD and
 *    CV_MIN_IEN_CCD run on the IEN track alone.
 *
 * @note lambda2 is computed ONCE at select() start with seed-deterministic
 * folds, so every L iteration has the same value. The solvers follow the LARS
 * path of the system augmented by the EN/IEN penalty as defined, and no
 * column of the augmented system is scaled again.
 *
 * @note The runner constructs all solvers with normalize=false and
 * intercept=false, so GVS treats the means of the dummy blocks itself, by
 * the share of the base selector — one site.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// trex includes
#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>

// ml_methods includes
#include <cml_methods/clustering/hierarchical/agglomerative/agglomerative_cluster.hpp>
#include <cml_methods/model_selection/lambda2_cv_diagnostics.hpp>
#include <cml_methods/svd/svd.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_gvs
namespace ctrex::ctrex_selector_methods::ad::ctrex_gvs {

// ===================================================================================

/**
 * @brief GVS penalty flavor. CTRexControl::solver_type names the solver of the track.
 */
enum class GVSType {
    EN,   ///< Complex Elastic Net, ridge penalty in CTENET (default) or in its cross-check CTENET_AUG
    IEN   ///< Complex Informed Elastic Net, group penalty in CTIENET (default) or in its cross-check CTIENET_AUG
};


/**
 * @brief Rule for lambda2 where the control gives no value (lambda2 < 0).
 *
 * @details On the EN track a large lambda2 makes the solver rank the
 * variables by their correlation with the response, so the members of a
 * group enter together. The selector is made for groups whose members are
 * all active, beside single active variables, and for groups that are not
 * correlated with each other. There the default of 3 on columns of norm 1
 * brings the gain of grouping (see the table in
 * docs/pages/02-ctrex-gvs.md). A group that holds null variables is
 * outside that scenario: the penalty draws them into the active set.
 *
 * On the IEN track the power falls with lambda2. The default is the same
 * fixed value on both tracks, CTRexGVSSelector::default_lambda2.
 *
 * A rule fits the model of the selector: with an intercept, so on centered
 * data, exactly when CTRexControl::center is set. It scales a copy of the
 * columns to norm 1 in every scaling mode, also under NONE, and its pick is
 * the lambda2 of columns of that norm, as a value that is given is. So under
 * NONE it fits a run whose columns have the norm 1.
 *
 * CV_1SE_CCD cross-validates a ridge regression of the response on X. The
 * response is divided by its root mean square first, so the rule does not
 * depend on the units of y. It takes the one-standard-error value and is
 * made for the EN track.
 *
 * The CV_*_IEN_CCD rules cross-validate the informed elastic-net criterion
 * by coordinate descent, over a grid of lambda2 and with the best lambda1
 * for each value. They read the groups and need gvs_type = IEN. Their picks
 * follow the units of y: the grid spans four decades and ends at the largest
 * correlation of a column with the response, which carries those units.
 */
enum class GVSLambda2Method {
    CV_1SE_CCD,      ///< One-standard-error value of a ridge regression (made for the EN track).
    CV_1SE_IEN_CCD,  ///< One-standard-error value of the informed elastic net (IEN only).
    CV_MIN_IEN_CCD,  ///< Value of the smallest error of the informed elastic net (IEN only).
    AUTO             ///< No rule: the fixed CTRexGVSSelector::default_lambda2 on both tracks.
};


/** @brief Control of T-Rex+GVS: the fields of CTRexControl and the GVS ones. `solver_type` names the solver:
 *  CTENET (default) or CTENET_AUG with EN, CTIENET (which the default CTENET stands for) or CTIENET_AUG with
 *  IEN, and any other solver is refused. `dummy_distribution` names the kind of the cluster dummies. Not read,
 *  and refused when not at the default: `lambda2`, `exch_tie_alpha` and `exch_tie_floor` of `solver_params`. */
struct CTRexGVSControl : ctrex_core::CTRexControl {
    /** @brief A fresh control names the solver CTENET, where the base control names CTLARS. On the IEN track the
     *  selector reads the default solver as CTIENET. */
    CTRexGVSControl() { solver_type = ctrex_core::disp::CTSolverType::CTENET; }

    /** @brief Penalty flavor (default EN). */
    GVSType gvs_type = GVSType::EN;

    /** @brief Optional prior cluster assignment (length p, ids from 0 to
     *  M - 1 without gaps, M <= p). Empty (default) triggers Route 2
     *  (auto-clustering via HAC); non-empty skips the clustering and uses
     *  the labels directly (Route 1 — oracle groupings for benchmarks).
     *  The moment matrices of the cluster dummies are still those of X. */
    std::vector<Eigen::Index> prior_groups{};

    /** @brief Optional names of the groups of prior_groups, one per group
     *  (M entries, entry m names the group with the id m). Empty (default)
     *  is allowed. Refused without prior_groups: the clustering numbers its
     *  groups itself. */
    std::vector<std::string> group_labels{};

    /** @brief Clustering linkage: SINGLE (the default), COMPLETE, AVERAGE or WPGMA. WARD is refused, also
     *  beside prior_groups: its merge heights are no coherence distances, so the cut at 1 - corr_max has no
     *  meaning on them. */
    ctrex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod hc_linkage =
        ctrex::ml_methods::clustering::hierarchical::agglomerative::LinkageMethod::SINGLE;

    /** @brief Correlation threshold in (0, 1): the tree is cut at height
     *  1 - corr_max (default 0.5). Distances within 2^-32 of each other are tied, in the tree and at the cut.
     *  Single linkage joins all columns when neighbors are coherent by corr_max or more throughout, as on a
     *  steering dictionary with a fine grid. */
    double corr_max = 0.5;

    /** @brief L2 penalty, finite. A negative value leaves the choice to lambda2_method. It is stated for columns of
     *  norm 1, as the default and the pick of a rule are: the diagonal of the Gram matrix becomes 1 + lambda2 (EN)
     *  or 1 + lambda2 / p_m in a group of p_m columns (IEN). The selector applies it times 1 under L2, times n - 1
     *  under ZSCORE, and as it is under NONE. 0 switches the grouping effect of the solver off. */
    double lambda2 = -1.0;

    /** @brief Read when lambda2 < 0. The default AUTO stands for the fixed
     *  CTRexGVSSelector::default_lambda2 on both tracks, and every other value
     *  names a rule (see GVSLambda2Method). CV_*_IEN_CCD with gvs_type == EN
     *  is refused at construction (they consume the group structure). */
    GVSLambda2Method lambda2_method = GVSLambda2Method::AUTO;

    /** @brief Grid ratio of CV_1SE_CCD in (0, 1): its smallest lambda over its largest one (default 1e-3). */
    double cv_lambda_min_ratio = 1e-3;

    /** @brief Grid size of CV_1SE_CCD, at least 2 (default 100). */
    Eigen::Index cv_n_lambda = 100;

    /** @brief Folds of every lambda2 rule, in [2, n] (default 10). The smallest training fold, which has
     *  n - ceil(n / cv_n_folds) rows, needs 2 rows, so 2 folds need n >= 4. */
    int cv_n_folds = 10;

    /** @brief CV_*_IEN_CCD only: number of lambda2 values on the grid, at least 2 (cv_n_lambda belongs to
     *  CV_1SE_CCD). Default 100, as in the real-valued reference. */
    Eigen::Index cv_n_lambda2 = 100;

    /** @brief CV_*_IEN_CCD only: number of lambda_1 values for each lambda2, at least 2, of which the best one
     *  counts. Default 40, as in the real-valued reference. */
    Eigen::Index cv_n_lambda1 = 40;

    /** @brief CV_*_IEN_CCD only: support cap of the lambda_1 paths as a share of the rows of the smallest
     *  training fold. A path ends at its first point with more nonzero coefficients than this share. Finite,
     *  and a value <= 0 switches the cap off. A larger cap allows larger supports and takes longer (default
     *  0.8, as in the real-valued reference). */
    double cv_dfmax_ratio = 0.8;

    /** @brief Seed for the CV fold permutation; negative = derive from the
     *  selector seed (deterministic when the selector seed is >= 0, hardware
     *  entropy otherwise). A rule reads only the low 32 bits of it, and of the
     *  selector seed where it is negative: 5 and 5 + 2^32 give the same folds. */
    std::int64_t cv_seed = -1;

    /** @brief Algorithm of the SVD behind the factor of a MATCHED cluster with fewer than n / 2 members (default
     *  JACOBI, as in the SVD class). DIVIDE_AND_CONQUER is faster from about 20 members on, 4 times at 100 members
     *  and more than 20 times at 400. Both give the dummies the same law, and a seeded run can differ in its last
     *  bits between the two. With Accelerate the last bits of DIVIDE_AND_CONQUER also follow the place of the stack,
     *  so a run that has to repeat in every environment keeps JACOBI. COMPLEX_GAUSSIAN does not read the field. */
    ctrex::ml_methods::svd::SVDMethod svd_method = ctrex::ml_methods::svd::SVDMethod::JACOBI;
};


/** @brief What the setup of T-Rex+GVS computes once before the experiments: the groups of the run and one factor per
 *  group for the draws of its dummies. */
struct GVSSetupResult {
    /** @brief Variables of each group, 0-based (M lists). Column c of the draw of group z belongs to the variable
     *  clusters_list[z][c]. */
    std::vector<std::vector<Eigen::Index>> clusters_list;

    /** @brief Complex Cholesky factors L (sigma = L L^H) of the COMPLEX_GAUSSIAN dummies, one per group. Empty under
     *  MATCHED. */
    std::vector<ct::MatrixXcd> cholesky_lower_list;

    /** @brief Real factors F (min(n, 2m) x 2m) of the MATCHED dummies, one per group of m members: F^T F is
     *  U^T U / (n - 1) with U = [Re X_c, Im X_c]. Columns c and m + c hold the real and the imaginary part of
     *  the variable clusters_list[z][c]. Empty under COMPLEX_GAUSSIAN. */
    std::vector<ct::MatrixXd> matched_cluster_factors;

    /** @brief Number of groups M. */
    std::size_t num_groups = 0;

    /** @brief Names of the groups, as supplied (empty when none were). */
    std::vector<std::string> group_labels;

    /** @brief "prior" for supplied groups, else the linkage of the clustering. */
    std::string hc_linkage_used;

    /** @brief 0-based group of each variable (length p). */
    ct::VectorXi assigned_groups;
};


/**
 * @brief Result of the GVS Complex T-Rex selection: the fields of CTRexResult
 * and the grouping and lambda2 of the run.
 */
struct CTRexGVSResult : ctrex_core::CTRexResult {
    /** @brief lambda2 of the run: the supplied value, the fixed default, or
     *  the pick of the rule lambda2_method, for columns of norm 1 in every
     *  scaling mode. -1 before a run. */
    double lambda2_used = -1.0;

    /** @brief What the lambda2 tuner did to arrive at lambda2_used
     *  (`ran == false`: no rule ran, the value came from the caller or is
     *  the fixed default). */
    ctrex::ml_methods::model_selection::Lambda2CVDiagnostics lambda2_cv_diagnostics{};

    /** @brief Penalty of the grouped selection that was applied. */
    GVSType gvs_type = GVSType::EN;

    /** @brief Number of groups M, supplied or found by the clustering. */
    std::size_t num_groups = 0;

    /** @brief Origin of the groups: "prior" when they were supplied, else the
     *  linkage of the clustering: "single", "complete", "average" or "wpgma". */
    std::string hc_linkage_used;

    /** @brief 0-based group id per variable (length p), in [0, num_groups - 1]. */
    ct::VectorXi assigned_groups;

    /** @brief Names of the groups, as supplied (empty when none were). */
    std::vector<std::string> group_labels;
};


/**
 * @brief Complex T-Rex selector with grouped variable selection.
 */
class CTRexGVSSelector : public ctrex_core::CTRexSelector {
public:
    /** @brief lambda2 where the control gives no value and no rule, on both tracks and for columns of norm 1. For
     *  groups whose variables are all active the EN track holds the target FDR there, with groups of 20 columns
     *  up to the error of the measurement (mean FDP 0.204 at a target of 0.2 over 400 data sets). */
    static constexpr double default_lambda2 = 3.0;

    /**
     * @brief Construct a GVS Complex T-Rex selector.
     *
     * @param X Complex design matrix (n x p); normalized IN PLACE through
     * the Map and restored at the end of select() or on destruction (see
     * CTRexSelector).
     * @param y Complex response vector (n); copied, and the copy is centered
     * only under CTRexControl::center (see CTRexSelector).
     * @param tFDR Target FDR level in [0, 1], without a default; NaN is refused.
     * @param gvs_control The control: the fields of CTRexControl (the `seed`
     * of the dummy generation and the CV folds, the output `verbose`, ...)
     * and the GVS settings. The selector keeps a copy.
     *
     * @throws std::invalid_argument, with X untouched, for an X of one row,
     * a solver_type that does not fit gvs_type, an unknown type of
     * dummy_distribution, a field of the base control that this selector does
     * not read and that is not at its default (see CTRexGVSControl), an
     * unknown svd_method, a corr_max outside (0, 1), Ward linkage, a lambda2
     * that is not finite, a field of the lambda2 cross-validation out of
     * range, p < 2 without prior_groups, malformed prior_groups, and
     * group_labels that do not match the groups.
     */
    CTRexGVSSelector(Eigen::Map<ct::MatrixXcd>& X,
                     const Eigen::Map<ct::VectorXcd>& y,
                     double tFDR,
                     CTRexGVSControl gvs_control = CTRexGVSControl());

    /** @brief Refuses braces in the place of the target FDR level when the program compiles (see
     *  CTRexSelector). */
    CTRexGVSSelector(Eigen::Map<ct::MatrixXcd>& X,
                     const Eigen::Map<ct::VectorXcd>& y,
                     std::initializer_list<double> tFDR,
                     CTRexGVSControl gvs_control = CTRexGVSControl()) = delete;

    /** @brief Returns the result of the run, as select() returned it and
     *  widened by the GVS fields. Before select() it holds the defaults. */
    const CTRexGVSResult& get_result() const noexcept { return gvs_result_; }

    // The getters below read one field of get_result() each

    /** @brief Returns the penalty of the grouped selection that was applied. */
    GVSType get_gvs_type() const noexcept { return gvs_result_.gvs_type; }

    /** @brief Returns the lambda2 of the run, for columns of norm 1 (-1 before a run). */
    double get_lambda2_used() const noexcept { return gvs_result_.lambda2_used; }

    /** @brief Returns the number of groups M. */
    std::size_t get_num_groups() const noexcept { return gvs_result_.num_groups; }

    /** @brief Returns the origin of the groups: "prior" or the name of the linkage. */
    const std::string& get_hc_linkage_used() const noexcept { return gvs_result_.hc_linkage_used; }

    /** @brief Returns the 0-based group id per variable. */
    const ct::VectorXi& get_assigned_groups() const noexcept {
        return gvs_result_.assigned_groups;
    }

    /** @brief Returns the names of the groups, as supplied. */
    const std::vector<std::string>& get_group_labels() const noexcept { return gvs_result_.group_labels; }

    /** @brief Health record of the lambda2 CV tuner run (valid after
     *  select(); `ran == false` when no rule ran: lambda2 was supplied or
     *  is the fixed default). select() warns once when the rule returned a
     *  value from the edge of its search, and once when fits of its
     *  cross-validation stopped without convergence. */
    const ctrex::ml_methods::model_selection::Lambda2CVDiagnostics&
    get_lambda2_cv_diagnostics() const noexcept { return gvs_result_.lambda2_cv_diagnostics; }

protected:
    /** @brief setup_gvs(), which finds the groups and forms the factors of their dummies, then lambda2. */
    void on_select_begin() override;

    /** @brief Cluster-MVN dummies (with the mean share of the base, realized norms kept) +
     *  per-L-iteration solver spec (penalty lives in the solver). */
    void prepare_dummies_for_L_step(Eigen::Index num_dummies, std::size_t L_iter) override;

    /** @brief Widens the base result into the GVS result. */
    void finalize_selection_result(ctrex_core::CTRexResult& result) override;

    /** @brief The groups by one of the two routes, their copy in the result, then finalize_setup(). */
    void setup_gvs();

    /** @brief Route 1: the groups of CTRexGVSControl::prior_groups. */
    void setup_gvs_prior_groups();

    /** @brief Route 2: the clustering of the working design, cut at 1 - corr_max. */
    void setup_gvs_cluster();

    /** @brief One factor per group for the draws of its dummies, under one Eigen thread. */
    void finalize_setup();

    /** @brief The groups of the run and the factors of their dummies, filled by setup_gvs(). */
    GVSSetupResult gvs_setup_;

private:
    /** @brief Resolves solver_type and checks the GVS control against n and p, as the hook of the base
     *  constructor, before X is touched. Throws std::invalid_argument with the selector's name: one row first,
     *  then solver_type, dummy_distribution, a field of the base control that is not read, svd_method, corr_max,
     *  hc_linkage, lambda2, a rule of the IEN track on the EN track, a cross-validation field of the rule that
     *  will run, fewer than two columns to cluster, prior_groups and group_labels. */
    static void resolve_and_validate_gvs_control(CTRexGVSControl& gvs_control, Eigen::Index n, Eigen::Index p);

    /** @brief Checks the solver against the track, then that dummy_distribution holds a known type, and that the
     *  fields of the base control that this selector does not read hold their defaults (lambda2, then
     *  exch_tie_alpha and exch_tie_floor of solver_params). Throws std::invalid_argument for the first one that
     *  fails. */
    static void validate_base_fields(const CTRexGVSControl& gvs_control);

    /** @brief Returns the solver of the control, where the default CTENET stands for CTIENET on the IEN track. */
    static ctrex_core::disp::CTSolverType resolved_solver_type(const CTRexGVSControl& gvs_control);

    /** @brief Returns the base part of the control with the resolved solver and with the default lambda2 in
     *  its solver parameters: this selector refuses another value there with a text of its own. */
    static ctrex_core::CTRexControl prepare_base_control(const CTRexGVSControl& gvs_control);

    /** @brief Draw one n x p cluster-MVN dummy replicate block of the kind
     *  CTRexControl::dummy_distribution from an already-seeded engine (blocks
     *  of one experiment share one stream); column j is drawn for the cluster
     *  of variable j. */
    ct::MatrixXcd draw_cluster_dummy_layer(
        std::mt19937& rng) const;

    CTRexGVSControl gvs_control_;

    /** @brief The result of the run: the GVS fields from on_select_begin(),
     *  the base part from finalize_selection_result(). */
    CTRexGVSResult gvs_result_{};

    /** @brief Resolved CV fold-permutation seed (low 32 bits of an explicit
     *  cv_seed, else derived from those of the selector seed, else hardware
     *  entropy). */
    unsigned int resolved_cv_seed_{};

    /** @brief Retained RAW (n-row) dummy draws for HCONCAT expansion. */
    std::vector<ct::MatrixXcd> stored_raw_dummies_;
};

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_gvs */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_GVS_CTREX_GVS_HPP */
