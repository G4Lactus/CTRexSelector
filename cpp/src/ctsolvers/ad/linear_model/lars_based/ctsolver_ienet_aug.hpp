// ============================================================================
// ctsolver_ienet_aug.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_AUG_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_AUG_HPP
// ============================================================================
/**
 * @file ctsolver_ienet_aug.hpp
 *
 * @brief Complex Terminating Informed Elastic Net via group-informed row
 * augmentation (CT-IENET-AUG): thin wrapper around an inner CT-LASSO (or
 * CT-LARS) on the Theorem-1 augmented system.
 *
 * @details The Informed Elastic Net (Machkour et al., CAMSAP 2023)
 * penalizes within-group coefficient sums:
 *   (lambda2 / 2) * sum_m |1_m^H beta|^2 / p_m.
 * Theorem 1 realizes it by appending M group rows to the design:
 *   B(m, j) = sqrt(lambda2) / sqrt(p_m) on group-m columns,
 *   X_aug = [X ; B]           ((n+M) x p, NO global 1/sqrt(1+lambda2)),
 *   D_aug = [D ; B tiled per dummy layer]  (contract: L % p == 0),
 *   y_aug = [y ; 0_M].
 * The B rows are REAL constants embedded in the complex system and are
 * never centered or normalized; the DATA blocks are centered/scaled FIRST
 * (per the caller's flags), then augmented — the pre-augmentation
 * convention that makes this wrapper exactly equivalent to the native
 * pathwise CT-IENET (deliberate deviation from R lm_dummy.R, which
 * rescales the augmented system and thereby solves a perturbed problem).
 *
 * lambda2 == 0 collapses to CT-LASSO / CT-LARS on the original data.
 */
// ============================================================================

// std includes
#include <memory>
#include <string>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/memory.hpp>
#include <cereal/types/base_class.hpp>

// ctsolvers includes
#include <ctsolvers/ad/linear_model/lars_based/ctsolver_lasso.hpp>

// ============================================================================

namespace ctrex::ctsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Complex T-Informed-ElasticNet solver via group-informed data
 * augmentation (inner CT-LASSO on the Theorem-1 augmented system).
 */
class CTSolverIENETAug : public CTSolverBase {

    // ========================================================================
    // Owned augmented data
    // ========================================================================
    double lambda2_{0.0};      ///< Group-penalty parameter
    Eigen::VectorXi groups_;   ///< 0-based contiguous group id per predictor
    std::size_t M_{0};         ///< Number of groups

    Eigen::MatrixXcd X_aug_owned_;  ///< Augmented X  ((n+M) x p)
    Eigen::MatrixXcd D_aug_owned_;  ///< Augmented D  ((n+M) x L)
    Eigen::VectorXcd y_aug_owned_;  ///< Augmented y  (n+M)

    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> X_aug_map_;
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> D_aug_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXcd>> y_aug_map_;

    // ========================================================================
    // Inner forward-selection solver
    // ========================================================================
    /** @brief Inner solver on the augmented system (CTLASSO default,
     *  CTLARS via use_lars_inner). */
    std::unique_ptr<CTSolverLARS> inner_;

    /** @brief If true, the inner solver is a pure CTSolverLARS. */
    bool use_lars_inner_{false};

    // ========================================================================
    // Static helpers
    // ========================================================================

    /**
     * @brief Build the group-ridge block B (M x p, real values):
     * B(m, j) = sqrt(lambda2) / sqrt(p_m) for j in group m.
     */
    static Eigen::MatrixXcd build_group_block(const Eigen::VectorXi& groups,
                                            std::size_t M,
                                            double lambda2);

    /**
     * @brief Center (complex column means) and/or scale (real norms;
     * ZSCORE divides by ||x_c|| / sqrt(rows-1)) the columns of a complex
     * data block in place. Degenerate columns keep scale 1.0.
     */
    static void center_and_scale_columns(Eigen::MatrixXcd& A,
                                      double eps,
                                      CTSolverScalingMode scaling_mode,
                                      bool center,
                                      bool scale);

    /** @brief Construct Eigen::Maps from the three owned buffers. */
    void build_maps();

    /** @brief Copy the inner solver's diagnostic state into the inherited
     *  CTSolverBase members. */
    void sync_diagnostics_from_inner();

    /** @brief Create the inner solver, forwarding preprocessing flags. */
    void build_inner_solver(bool normalize, bool intercept, bool verbose,
                          CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE);

public:
    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /**
     * @brief Construct a CTSolverIENETAug.
     *
     * @param X          Complex predictor matrix (n x p).
     * @param D          Complex dummy matrix (n x L); when lambda2 > 0 the
     *                   layer contract L % p == 0 must hold (dummy column
     *                   li*p + j inherits variable j's group).
     * @param y          Complex response vector (n).
     * @param lambda2    Group-penalty parameter (>= 0).
     * @param groups     0-based contiguous group ids, length p.
     * @param normalize  Data-block scaling before augmentation (and the
     *                   full preprocessing on the lambda2 == 0 path).
     * @param intercept  Data-block centering before augmentation.
     * @param verbose    Forwarded to the inner solver.
     * @param scaling_mode Column-scaling convention. Default ZSCORE.
     * @param use_lars_inner If true, pure CT-LARS inner (never drops).
     */
    CTSolverIENETAug(Eigen::Map<Eigen::MatrixXcd>& X,
                      Eigen::Map<Eigen::MatrixXcd>& D,
                      Eigen::Map<Eigen::VectorXcd>& y,
                      double lambda2,
                      const Eigen::VectorXi& groups,
                      bool normalize = true,
                      bool intercept = false,
                      bool verbose = false,
                      CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE,
                      bool use_lars_inner = false);

    /** @brief Default constructor for Cereal deserialization. */
    CTSolverIENETAug() = default;

    /** @brief Deleted copy constructor. */
    CTSolverIENETAug(const CTSolverIENETAug&) = delete;

    /** @brief Deleted copy assignment. */
    CTSolverIENETAug& operator=(const CTSolverIENETAug&) = delete;

    /** @brief Default move constructor. */
    CTSolverIENETAug(CTSolverIENETAug&&) = default;

    /** @brief Deleted move assignment. */
    CTSolverIENETAug& operator=(CTSolverIENETAug&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverIENETAug() override = default;

    // ========================================================================
    // Core solver interface
    // ========================================================================

    /** @brief Execute the inner path on the augmented system (warm-start
     *  supported). */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return the solver type as a string. */
    std::string solver_type_to_string() const override { return "CTIENETAug"; }

    // ========================================================================
    // Solution extraction overrides
    // ========================================================================

    /**
     * @brief Sparse coefficient path on the normalized augmented-column
     * scale (no global rescaling factor exists for the IEN — pass-through).
     */
    SparseBetaPath get_beta_path() const override;

    /** @brief Coefficients at a given step (pass-through). */
    Eigen::VectorXcd get_beta(int step = -1) const override;

    /** @brief Intercept at a given step (forwards to the inner solver). */
    Scalar get_intercept(int step = -1) const override;

    /** @brief Sets the tolerance on the wrapper and on the inner solver; refused (nothing changes) unless
     *  positive and finite. */
    void set_tolerance(double tol) override;

    /** @brief Seeds the tie-breaking engine of the wrapper and of the inner solver (the inner one breaks
     *  the ties). */
    void set_tie_seed(uint32_t seed) override;

    /** @brief Sets the exchangeable tie band on the wrapper and on the inner solver (inert for the inner
     *  CT-LASSO / CT-LARS, which never read it). */
    void set_exchangeable_tie(double alpha, double floor = 0.5) override;

    /** @brief Get the group-penalty parameter. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief Get the group assignment (0-based, length p). */
    const Eigen::VectorXi& get_groups() const noexcept { return groups_; }

    // ========================================================================
    // Cereal serialization
    // ========================================================================

    friend class cereal::access;

    /**
     * @brief Serialize owned buffers, wrapper metadata, and inner solver
     * state; on load, rebuild maps and reconnect the inner solver.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(CEREAL_NVP(lambda2_),
                CEREAL_NVP(groups_),
                CEREAL_NVP(M_),
                CEREAL_NVP(eps_),
                CEREAL_NVP(use_lars_inner_),
                CEREAL_NVP(p_original_), CEREAL_NVP(num_dummies_),
                CEREAL_NVP(dummy_start_index_), CEREAL_NVP(effective_n_),
                CEREAL_NVP(normalize_), CEREAL_NVP(intercept_),
                CEREAL_NVP(verbose_),
                CEREAL_NVP(X_aug_owned_),
                CEREAL_NVP(D_aug_owned_),
                CEREAL_NVP(y_aug_owned_));
        archive(CEREAL_NVP(inner_));

        if constexpr (Archive::is_loading::value) {
            // The tag is no part of the file: the inner solver speaks under the tag of this solver again
            if (inner_) { hand_over_message_tag(*inner_, solver_type_to_string()); }
            if (X_aug_owned_.size() > 0) {
                build_maps();
                if (inner_) {
                    inner_->reconnect(*X_aug_map_, *D_aug_map_);
                    sync_diagnostics_from_inner();
                }
            }
        }
    }

    /** @brief Save the current solver state to file. */
    void save(const std::string& filename) const;

    /** @brief Load a solver state from file (dimension check only — the
     *  wrapper owns its augmented buffers). */
    static CTSolverIENETAug load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXcd>& X,
                                  Eigen::Map<Eigen::MatrixXcd>& D);
};

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
#include <cereal/types/polymorphic.hpp>
CEREAL_REGISTER_TYPE(ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverIENETAug)
CEREAL_REGISTER_POLYMORPHIC_RELATION(
    ctrex::ctsolvers::ad::CTSolverBase,
    ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverIENETAug)

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_IENET_AUG_HPP */
