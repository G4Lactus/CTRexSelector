// ============================================================================
// ctsolver_enet_aug.hpp
// ============================================================================
#ifndef CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_AUG_HPP
#define CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_AUG_HPP
// ============================================================================
/**
 * @file ctsolver_enet_aug.hpp
 *
 * @brief Complex Terminating Elastic Net via data augmentation
 * (CT-ENET-AUG): thin wrapper around an inner CT-LASSO solver on the
 * row-augmented system encoding the ridge penalty.
 *
 * @details Delegates all LARS logic to an inner CTSolverLASSO (or a pure
 * CTSolverLARS via use_lars_inner) running on the augmented
 * (n+p+L)-row system
 *   X_aug = d2 * [X ; d1*I_p ; 0_L],
 *   D_aug = d2 * [D ; 0_p ; d1*I_L],
 *   y_aug = [y ; 0_{p+L}],
 * with d1 = sqrt(lambda2), d2 = 1/sqrt(1+lambda2). The ridge rows are
 * REAL constants embedded in the complex matrices. Machine-precision
 * equivalent to the native CTSolverENET (Gram modification) — the same
 * equivalence the real-valued reference validates between TENET and
 * TENETAug.
 *
 * lambda2 == 0 collapses to CT-LASSO on the original data (no
 * augmentation rows — the augmented system would inflate effective_n_
 * from n to n+p+L and corrupt the active-set caps).
 *
 * Public interface: pass X, D, y, lambda2 and call execute_step() /
 * get_beta_path(). In-memory warm-starting is supported via the inner
 * solver.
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
 * @brief Complex T-ElasticNet solver via data augmentation (inner
 * CT-LASSO on the ridge-augmented system).
 */
class CTSolverENETAug : public CTSolverBase {

    // ========================================================================
    // Owned augmented data
    // ========================================================================
    double lambda2_{0.0};  ///< Ridge parameter
    double d2_{1.0};       ///< 1 / sqrt(1 + lambda2) — beta-recovery scale

    Eigen::MatrixXcd X_aug_owned_;  ///< Augmented X  ((n+p+L) x p)
    Eigen::MatrixXcd D_aug_owned_;  ///< Augmented D  ((n+p+L) x L)
    Eigen::VectorXcd y_aug_owned_;  ///< Augmented y  (n+p+L)

    // Maps pointing into the above buffers (heap-allocated so their
    // addresses are stable after the constructor runs)
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> X_aug_map_;
    std::unique_ptr<Eigen::Map<Eigen::MatrixXcd>> D_aug_map_;
    std::unique_ptr<Eigen::Map<Eigen::VectorXcd>> y_aug_map_;

    // ========================================================================
    // Inner forward-selection solver
    // ========================================================================
    /** @brief Inner solver run on the augmented system. Held by CTLARS base
     *  pointer so it can be either a CTSolverLASSO (LARS-LASSO with drops —
     *  the default, matching the augmented-lasso EN recipe) or a plain
     *  CTSolverLARS (pure LARS; never drops). */
    std::unique_ptr<CTSolverLARS> inner_;

    /** @brief If true, the inner solver is a pure CTSolverLARS instead of
     *  the default CTSolverLASSO. Diagnostic / parity option. */
    bool use_lars_inner_{false};

    // ========================================================================
    // Static helpers
    // ========================================================================

    /** @brief Build the raw augmented X: d2 * [X ; d1*I_p ; 0_L]. */
    static Eigen::MatrixXcd build_X_aug(
        const Eigen::Map<Eigen::MatrixXcd>& X,
        std::size_t p, std::size_t L, double d1, double d2);

    /** @brief Build the raw augmented D: d2 * [D ; 0_p ; d1*I_L]. */
    static Eigen::MatrixXcd build_D_aug(
        const Eigen::Map<Eigen::MatrixXcd>& D,
        std::size_t p, std::size_t L, double d1, double d2);

    /** @brief Build the augmented response: y_aug = [y ; 0_{p_L}]. */
    static Eigen::VectorXcd build_y_aug(
        const Eigen::Map<Eigen::VectorXcd>& y, std::size_t p_L);

    /** @brief Construct Eigen::Maps from the three owned buffers. */
    void build_maps();

    /**
     * @brief Copy the inner solver's diagnostic state into the inherited
     * CTSolverBase members so all base getters (get_rss, get_actives,
     * get_num_steps, ...) report the inner solver's progress.
     *
     * Called after construction, after every execute_step(), and after
     * deserialization.
     */
    void sync_diagnostics_from_inner();

    /** @brief Create the inner solver, forwarding preprocessing flags. */
    void build_inner_solver(bool normalize, bool intercept, bool verbose,
                          CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE);

public:
    // ========================================================================
    // Constructors / destructor
    // ========================================================================

    /**
     * @brief Construct a CTSolverENETAug.
     *
     * Builds the augmented system (d1/d2 formula), then creates the inner
     * CT-LASSO. For lambda2 > 0 the inner solver is forced to
     * normalize=false, intercept=false — the augmented columns must be fed
     * to the LASSO exactly as constructed (the machine-precision
     * equivalence with the native CTENET requires it); the caller is
     * responsible for any external scaling of X/D and centering of y.
     *
     * @param X          Complex predictor matrix (n x p).
     * @param D          Complex dummy matrix (n x L).
     * @param y          Complex response vector (n).
     * @param lambda2    Ridge (L2) regularization parameter (>= 0).
     * @param normalize  Used only on the non-augmented lambda2 == 0 path.
     * @param intercept  Used only on the non-augmented lambda2 == 0 path.
     * @param verbose    Forwarded to the inner solver.
     * @param scaling_mode Forwarded to the inner solver. Default ZSCORE.
     * @param use_lars_inner If true, the inner solver is a pure
     *                   CTSolverLARS (never drops) instead of CTLASSO.
     */
    CTSolverENETAug(Eigen::Map<Eigen::MatrixXcd>& X,
                     Eigen::Map<Eigen::MatrixXcd>& D,
                     Eigen::Map<Eigen::VectorXcd>& y,
                     double lambda2,
                     bool normalize = true,
                     bool intercept = false,
                     bool verbose = false,
                     CTSolverScalingMode scaling_mode = CTSolverScalingMode::ZSCORE,
                     bool use_lars_inner = false);

    /**
     * @brief Default constructor for Cereal deserialization.
     * @note After deserialization the Maps and inner solver are rebuilt
     * automatically by the serialize() template.
     */
    CTSolverENETAug() = default;

    /** @brief Deleted copy constructor. */
    CTSolverENETAug(const CTSolverENETAug&) = delete;

    /** @brief Deleted copy assignment. */
    CTSolverENETAug& operator=(const CTSolverENETAug&) = delete;

    /** @brief Default move constructor. */
    CTSolverENETAug(CTSolverENETAug&&) = default;

    /** @brief Deleted move assignment. */
    CTSolverENETAug& operator=(CTSolverENETAug&&) = delete;

    /** @brief Virtual destructor. */
    ~CTSolverENETAug() override = default;

    // ========================================================================
    // Core solver interface (CTSolverBase pure virtuals)
    // ========================================================================

    /**
     * @brief Execute the CT-LASSO solution path on the augmented system.
     *
     * Delegates to the inner solver; warm-starting is supported (calling
     * again with a larger T_stop continues the path).
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return the solver type as a string. */
    std::string solver_type_to_string() const override { return "CTENETAug"; }

    // ========================================================================
    // Solution extraction overrides
    // ========================================================================

    /**
     * @brief Return the sparse coefficient path scaled back to original
     * units (inner betas live in the augmented space scaled by d2;
     * dividing by d2 recovers the naive-EN coefficients).
     */
    SparseBetaPath get_beta_path() const override;

    /**
     * @brief Return coefficients at a given step in original units.
     */
    Eigen::VectorXcd get_beta(int step = -1) const override;

    /**
     * @brief Return the intercept at a given step (forwards to the inner
     * solver).
     */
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

    /** @brief Get the ridge parameter. */
    double get_lambda2() const noexcept { return lambda2_; }

    // ========================================================================
    // Cereal serialization
    // ========================================================================

    friend class cereal::access;

    /**
     * @brief Serialize owned buffers, wrapper metadata, and inner solver
     * state.
     *
     * @note X_ and D_ (non-owned CTSolverBase pointers) are NOT
     * serialized. On load, the Maps are rebuilt from the owned buffers,
     * the inner solver is reconnected to them, and the wrapper's
     * diagnostic mirror is refreshed.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(CEREAL_NVP(lambda2_),
                CEREAL_NVP(d2_),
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

        // Rebuild maps and reconnect the inner solver ONLY on load
        // (rebuilding during save would destroy the Map objects the inner
        // solver points into). The rebuild must be unconditional on load:
        // stale maps may point into buffers cereal reallocated, and the
        // freshly deserialized inner solver is always disconnected.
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

    /**
     * @brief Save the current solver state to file (binary serialization).
     */
    void save(const std::string& filename) const;

    /**
     * @brief Load a solver state from file (binary serialization).
     *
     * @details The wrapper owns its (augmented) data buffers, so unlike
     * the sibling solvers no reconnection to the passed maps happens; X
     * and D are only validated against the serialized dimensions (API
     * parity with the siblings).
     */
    static CTSolverENETAug load(const std::string& filename,
                                 Eigen::Map<Eigen::MatrixXcd>& X,
                                 Eigen::Map<Eigen::MatrixXcd>& D);
};

// ============================================================================
} /* End of namespace ctrex::ctsolvers::ad::linear_model::lars_based */

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
#include <cereal/types/polymorphic.hpp>
CEREAL_REGISTER_TYPE(ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverENETAug)
CEREAL_REGISTER_POLYMORPHIC_RELATION(
    ctrex::ctsolvers::ad::CTSolverBase,
    ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverENETAug)

#endif /* CTSOLVERS_AD_LINEAR_MODEL_LARS_BASED_CTSOLVER_ENET_AUG_HPP */
