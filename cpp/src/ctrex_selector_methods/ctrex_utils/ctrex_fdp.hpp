// ===================================================================================
// ctrex_fdp.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_FDP_HPP
#define CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_FDP_HPP
// ===================================================================================
/**
 * @file ctrex_fdp.hpp
 *
 * @brief FDP estimation and final variable selection math of the Complex
 * T-Rex selector (ports of CTrex Phi_prime_fun.R / fdp_hat.R /
 * select_var_fun.R; each function states where it deviates from R).
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ctrex_utils::fdp
namespace ctrex::ctrex_selector_methods::ctrex_utils::fdp {

// ===================================================================================

/**
 * @brief Deflated relative occurrences Phi_prime (port of Phi_prime_fun.R).
 *
 * @details Estimates for each variable the probability mass of being a
 * genuine (non-null) selection by deflating the relative occurrences with the
 * per-T-step expected null inclusion:
 *   phi_scale[t] = 1 - ((p - av_sel[t]) / (num_dummies - t + 1)) / delta_sel[t]
 * where av_sel is the cumulative expected number of selections and delta_sel
 * the per-step increment of the high-occurrence (Phi > 0.5) mass.
 *
 * @param p Number of original variables.
 * @param T_stop Current number of allowed dummies (columns of phi_T_mat).
 * @param num_dummies Number of dummy variables.
 * @param phi_T_mat Cumulative relative occurrence matrix (p x T_stop).
 * @param Phi Relative occurrences at T_stop (p).
 * @param eps Numerical zero threshold.
 *
 * @return Deflated occurrence vector Phi_prime (p), capped at 1 from above
 * (deviation from Phi_prime_fun.R); negative values are kept.
 */
inline ctrex::ctrex_utils::types::VectorXd phiPrime(
    Eigen::Index p,
    Eigen::Index T_stop,
    Eigen::Index num_dummies,
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXd>& phi_T_mat,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXd>& Phi,
    double eps = ctrex::ctrex_utils::types::kEps
) {
    using ctrex::ctrex_utils::types::MatrixXd;
    using ctrex::ctrex_utils::types::VectorXd;

    if (phi_T_mat.rows() != p || phi_T_mat.cols() != T_stop || Phi.size() != p) {
        throw std::invalid_argument("phiPrime: dimension mismatch.");
    }

    // Cumulative expected number of selections per T (computed BEFORE differencing)
    const VectorXd av_num_var_sel = phi_T_mat.colwise().sum();

    // High-occurrence (Phi > 0.5) mass per T
    VectorXd delta_av_num_var_sel = VectorXd::Zero(T_stop);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (Phi(j) > 0.5) {
            delta_av_num_var_sel += phi_T_mat.row(j).transpose();
        }
    }

    // Difference across T (incremental per-step occurrences)
    MatrixXd phi_diff = phi_T_mat;
    if (T_stop > 1) {
        for (Eigen::Index t = T_stop - 1; t >= 1; --t) {
            delta_av_num_var_sel(t) -= delta_av_num_var_sel(t - 1);
            phi_diff.col(t) -= phi_T_mat.col(t - 1);
        }
    }

    // Per-step deflation scale
    VectorXd phi_scale(T_stop);
    for (Eigen::Index t = 0; t < T_stop; ++t) {
        if (delta_av_num_var_sel(t) > eps) {
            phi_scale(t) = 1.0 -
                ((static_cast<double>(p) - av_num_var_sel(t)) /
                 static_cast<double>(num_dummies - t)) /   // R: num_dummies - t + 1 with 1-based t
                delta_av_num_var_sel(t);
        } else {
            phi_scale(t) = 0.0;
        }
    }

    // Upper clamp only (Phi' > 1 -> 1), a deviation from R and the T-Rex
    // paper: a negative increment times a negative scale can exceed 1, and
    // 1 - Phi' < 0 would book negative false-discovery mass. The clamp can only
    // raise FDP_hat (conservative). Phi' < 0 stays, as in the paper and R.
    return (phi_diff * phi_scale).cwiseMin(1.0);
}


/**
 * @brief Estimated FDP over the voting grid (port of fdp_hat.R).
 *
 * @details The estimate is clamped to [0, 1]. R clamps only from above; the
 * lower bound guards a caller whose Phi_prime exceeds 1 (phiPrime() caps it,
 * so there the lower bound is inert).
 *
 * @param V Voting grid.
 * @param Phi Relative occurrences (p).
 * @param Phi_prime Deflated occurrences (p).
 *
 * @return FDP_hat(v) = max(0, min(1, sum((1 - Phi_prime)[Phi > v]) / #sel)),
 * or 0 when nothing is selected at level v.
 */
inline ctrex::ctrex_utils::types::VectorXd fdpHat(
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXd>& V,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXd>& Phi,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXd>& Phi_prime
) {
    using ctrex::ctrex_utils::types::VectorXd;

    if (Phi.size() != Phi_prime.size()) {
        throw std::invalid_argument("fdpHat: Phi/Phi_prime size mismatch.");
    }

    VectorXd fdp_h(V.size());
    for (Eigen::Index i = 0; i < V.size(); ++i) {
        Eigen::Index num_sel_var = 0;
        double null_mass = 0.0;
        for (Eigen::Index j = 0; j < Phi.size(); ++j) {
            if (Phi(j) > V(i)) {
                ++num_sel_var;
                null_mass += 1.0 - Phi_prime(j);
            }
        }
        fdp_h(i) = (num_sel_var == 0)
            ? 0.0
            : std::max(0.0, std::min(1.0, null_mass / static_cast<double>(num_sel_var)));
    }
    return fdp_h;
}


/**
 * @brief Result of the final variable selection rule.
 */
struct SelectVarResult {
    /** @brief 0/1 selection indicator over the p original variables. */
    ctrex::ctrex_utils::types::VectorXi selected_var;

    /** @brief Voting threshold of the chosen (T, V) cell. */
    double v_thresh{};

    /** @brief Number of selected variables per (T, V) cell. */
    ctrex::ctrex_utils::types::MatrixXd R_mat;
};


/**
 * @brief Final FDP-controlled variable selection (port of select_var_fun.R).
 *
 * @details Drops the last T row (when T_stop > 1), marks cells with estimated
 * FDP above the target as infeasible, and picks the cell maximizing the
 * number of selected variables; among maxima, the LAST cell in column-major
 * order wins (largest voting level, replicating R's which(..., arr.ind)
 * tail selection). Selected variables are those with Phi above the winning
 * threshold at the winning T.
 *
 * @param p Number of original variables.
 * @param tFDR Target FDR level.
 * @param T_stop Final T (rows of the stacked matrices).
 * @param FDP_hat_mat Estimated FDP per (T, V) cell (T_stop x V_len).
 * @param Phi_mat Relative occurrences per T (T_stop x p).
 * @param V Voting grid (V_len).
 *
 * @return SelectVarResult with the selection indicator, threshold, and R_mat.
 */
inline SelectVarResult selectVarFun(
    Eigen::Index p,
    double tFDR,
    Eigen::Index T_stop,
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXd>& FDP_hat_mat,
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXd>& Phi_mat,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXd>& V
) {
    using ctrex::ctrex_utils::types::MatrixXd;
    using ctrex::ctrex_utils::types::VectorXi;

    if (FDP_hat_mat.rows() != T_stop || Phi_mat.rows() != T_stop ||
        FDP_hat_mat.cols() != V.size() || Phi_mat.cols() != p) {
        throw std::invalid_argument("selectVarFun: dimension mismatch.");
    }

    // Remove the last T row when T_stop > 1 (its FDP exceeded the target)
    const Eigen::Index T_rows = (T_stop > 1) ? T_stop - 1 : T_stop;
    const auto fdp = FDP_hat_mat.topRows(T_rows);
    const auto phi = Phi_mat.topRows(T_rows);

    // R_mat[T, V] = number of variables with Phi > V at each cell
    SelectVarResult result;
    result.R_mat.resize(T_rows, V.size());
    for (Eigen::Index tt = 0; tt < T_rows; ++tt) {
        for (Eigen::Index vv = 0; vv < V.size(); ++vv) {
            result.R_mat(tt, vv) =
                static_cast<double>((phi.row(tt).array() > V(vv)).count());
        }
    }

    // Maximum selection count over FEASIBLE cells (estimated FDP <= tFDR).
    // NOTE: finite sentinel + flag instead of -infinity — infinity
    // comparisons are UB under the Release -ffast-math flags.
    double val_max = -1.0;
    bool any_feasible = false;
    for (Eigen::Index vv = 0; vv < V.size(); ++vv) {
        for (Eigen::Index tt = 0; tt < T_rows; ++tt) {
            if (fdp(tt, vv) <= tFDR) {
                val_max = std::max(val_max, result.R_mat(tt, vv));
                any_feasible = true;
            }
        }
    }
    if (!any_feasible) {
        // No feasible cell: nothing selectable at the target FDR
        result.selected_var = VectorXi::Zero(p);
        result.v_thresh = V(V.size() - 1);
        return result;
    }

    // Last matching cell in column-major order (R which(..., arr.ind) tail;
    // NOTE: R matches on R_mat == val_max WITHOUT re-checking feasibility —
    // replicated deliberately)
    Eigen::Index sel_t = 0, sel_v = 0;
    for (Eigen::Index vv = 0; vv < V.size(); ++vv) {
        for (Eigen::Index tt = 0; tt < T_rows; ++tt) {
            if (result.R_mat(tt, vv) == val_max) {
                sel_t = tt;
                sel_v = vv;
            }
        }
    }

    result.v_thresh = V(sel_v);
    result.selected_var = VectorXi::Zero(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (phi(sel_t, j) > result.v_thresh) {
            result.selected_var(j) = 1;
        }
    }
    return result;
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ctrex_utils::fdp */

#endif /* CTREX_SELECTOR_METHODS_CTREX_UTILS_CTREX_FDP_HPP */
