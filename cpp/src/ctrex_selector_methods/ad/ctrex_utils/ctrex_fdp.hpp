// ===================================================================================
// ctrex_fdp.hpp
// ===================================================================================
#ifndef CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_FDP_HPP
#define CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_FDP_HPP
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
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp
namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp {

// ===================================================================================

/**
 * @brief Deflated relative occurrences Phi_prime (port of Phi_prime_fun.R).
 *
 * @details Estimates for each variable the probability mass of being a
 * genuine (non-null) selection by deflating the relative occurrences with the
 * per-T-step expected null inclusion:
 *   phi_scale[t] = 1 - ((p - av_sel[t]) / (num_dummies - t + 1)) / delta_sel[t]
 * where av_sel is the cumulative expected number of selections and delta_sel
 * the per-step increment of the high-occurrence (Phi > 0.5) mass. A step has
 * a scale where its increment is above the rounding bound of its two sums,
 * and the scale zero elsewhere (deviation from Phi_prime_fun.R, which tests
 * the increment against machine epsilon).
 * A path that ended has no vote, so a variable can lose votes from one step to
 * the next. The term of a lost vote never raises Phi_prime: under a negative
 * scale it counts as zero.
 *
 * @param p Number of original variables.
 * @param T_stop Current number of allowed dummies (columns of phi_T_mat).
 * @param num_dummies Number of dummy variables.
 * @param phi_T_mat Cumulative relative occurrence matrix (p x T_stop).
 * @param Phi Relative occurrences at T_stop (p).
 *
 * @return Deflated occurrence vector Phi_prime (p), capped at 1 from above
 * (deviation from Phi_prime_fun.R); negative values are kept.
 */
inline ctrex::cutils::types::VectorXd compute_Phi_prime(
    Eigen::Index p,
    Eigen::Index T_stop,
    Eigen::Index num_dummies,
    const Eigen::Ref<const ctrex::cutils::types::MatrixXd>& phi_T_mat,
    const Eigen::Ref<const ctrex::cutils::types::VectorXd>& Phi
) {
    using ctrex::cutils::types::MatrixXd;
    using ctrex::cutils::types::VectorXd;

    if (phi_T_mat.rows() != p || phi_T_mat.cols() != T_stop || Phi.size() != p) {
        throw std::invalid_argument(
            "compute_Phi_prime: phi_T_mat must be p x T_stop and Phi must have p entries. Got: " +
            std::to_string(phi_T_mat.rows()) + " x " + std::to_string(phi_T_mat.cols()) + ", " +
            std::to_string(Phi.size()) + " entries, p = " + std::to_string(p) + ", T_stop = " +
            std::to_string(T_stop));
    }

    // Cumulative expected number of selections per T (computed BEFORE differencing)
    const VectorXd av_num_var_sel = phi_T_mat.colwise().sum();

    // High-occurrence (Phi > 0.5) mass per T
    VectorXd delta_av_num_var_sel = VectorXd::Zero(T_stop);
    Eigen::Index num_high = 0;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (Phi(j) > 0.5) {
            delta_av_num_var_sel += phi_T_mat.row(j).transpose();
            ++num_high;
        }
    }

    // Rounding bound of an increment, from its two sums of num_high terms. A vote that moves from one
    // variable to another leaves a residue below it, where the true increment is zero.
    VectorXd increment_bound(T_stop);
    for (Eigen::Index t = 0; t < T_stop; ++t) {
        const double sums = delta_av_num_var_sel(t) + (t > 0 ? delta_av_num_var_sel(t - 1) : 0.0);
        increment_bound(t) = static_cast<double>(num_high) * ctrex::cutils::types::epsilon * sums;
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
        if (delta_av_num_var_sel(t) > increment_bound(t)) {
            phi_scale(t) = 1.0 -
                ((static_cast<double>(p) - av_num_var_sel(t)) /
                 static_cast<double>(num_dummies - t)) /   // R: num_dummies - t + 1 with 1-based t
                delta_av_num_var_sel(t);
        } else {
            phi_scale(t) = 0.0;
        }
    }

    // A lost vote times a negative scale would count as evidence for the variable, up to an estimated FDP of
    // 0. It counts as zero, which can only raise FDP_hat. A history without a lost vote is not changed.
    for (Eigen::Index t = 0; t < T_stop; ++t) {
        if (phi_scale(t) < 0.0) { phi_diff.col(t) = phi_diff.col(t).cwiseMax(0.0); }
    }

    // Upper clamp only (Phi' > 1 -> 1), a deviation from R and the T-Rex
    // paper: a share that falls and rises again can be counted twice, and
    // 1 - Phi' < 0 would book negative false-discovery mass. The clamp can only
    // raise FDP_hat (conservative). Phi' < 0 stays, as in the paper and R.
    return (phi_diff * phi_scale).cwiseMin(1.0);
}


/**
 * @brief Estimated FDP over the voting grid (port of fdp_hat.R).
 *
 * @details The estimate is clamped to [0, 1]. R clamps only from above; the
 * lower bound guards a caller whose Phi_prime exceeds 1 (compute_Phi_prime() caps it,
 * so there the lower bound is inert).
 *
 * @param V Voting grid.
 * @param Phi Relative occurrences (p).
 * @param Phi_prime Deflated occurrences (p).
 *
 * @return FDP_hat(v) = max(0, min(1, sum((1 - Phi_prime)[Phi > v]) / #sel)),
 * or 0 when nothing is selected at level v.
 */
inline ctrex::cutils::types::VectorXd compute_FDP_hat(
    const Eigen::Ref<const ctrex::cutils::types::VectorXd>& V,
    const Eigen::Ref<const ctrex::cutils::types::VectorXd>& Phi,
    const Eigen::Ref<const ctrex::cutils::types::VectorXd>& Phi_prime
) {
    using ctrex::cutils::types::VectorXd;

    if (Phi.size() != Phi_prime.size()) {
        throw std::invalid_argument(
            "compute_FDP_hat: Phi and Phi_prime must have the same size. Got: " + std::to_string(Phi.size()) +
            " and " + std::to_string(Phi_prime.size()) + ".");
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
    ctrex::cutils::types::VectorXi selected_var;

    /** @brief Voting threshold of the chosen (T, V) cell; exactly 1 when no
     *  cell is feasible. */
    double v_thresh{};

    /** @brief Index of v_thresh in the voting grid, and -1 when no cell is feasible. */
    Eigen::Index v_index{-1};

    /** @brief Number of selected variables per (T, V) cell. */
    ctrex::cutils::types::MatrixXd R_mat;

    /** @brief Stopping time of the chosen (T, V) cell, 1-based; 0 when no
     *  cell is feasible. */
    std::size_t T_star{};
};


/**
 * @brief Final FDP-controlled variable selection (port of select_var_fun.R).
 *
 * @details Drops the last T row (when T_stop > 1); among the feasible cells
 * (FDP_hat <= tFDR) takes the largest count (Algorithm 2 of the T-Rex paper),
 * a tie to the last such cell in column-major order (highest level, then
 * latest T); selects Phi > v_thresh at that T, which is T_star. No feasible
 * cell: empty, v_thresh = 1 and T_star = 0. Unlike R, an infeasible cell with
 * the same count never wins.
 *
 * @param p Number of original variables.
 * @param tFDR Target FDR level.
 * @param T_stop Final T (rows of the stacked matrices).
 * @param FDP_hat_mat Estimated FDP per (T, V) cell (T_stop x V_len).
 * @param Phi_mat Relative occurrences per T (T_stop x p).
 * @param V Voting grid (V_len).
 *
 * @return SelectVarResult with the selection indicator, threshold and its index, R_mat and T_star.
 */
inline SelectVarResult select_var_fun(
    Eigen::Index p,
    double tFDR,
    Eigen::Index T_stop,
    const Eigen::Ref<const ctrex::cutils::types::MatrixXd>& FDP_hat_mat,
    const Eigen::Ref<const ctrex::cutils::types::MatrixXd>& Phi_mat,
    const Eigen::Ref<const ctrex::cutils::types::VectorXd>& V
) {
    using ctrex::cutils::types::MatrixXd;
    using ctrex::cutils::types::VectorXi;

    if (FDP_hat_mat.rows() != T_stop || Phi_mat.rows() != T_stop ||
        FDP_hat_mat.cols() != V.size() || Phi_mat.cols() != p) {
        throw std::invalid_argument(
            "select_var_fun: FDP_hat_mat must be T_stop x the length of V, and Phi_mat T_stop x p. Got: " +
            std::to_string(FDP_hat_mat.rows()) + " x " + std::to_string(FDP_hat_mat.cols()) + " and " +
            std::to_string(Phi_mat.rows()) + " x " + std::to_string(Phi_mat.cols()) + ", T_stop = " +
            std::to_string(T_stop) + ", length of V = " + std::to_string(V.size()) + ", p = " +
            std::to_string(p));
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

    // The largest count among the FEASIBLE cells (estimated FDP <= tFDR);
    // `>=` in column-major order hands a tie to the last such cell: the
    // highest voting level, then the latest stopping time. A finite sentinel
    // and a flag instead of -infinity (no infinities as sentinels).
    double val_max = -1.0;
    bool any_feasible = false;
    Eigen::Index sel_t = 0;
    Eigen::Index sel_v = 0;
    for (Eigen::Index vv = 0; vv < V.size(); ++vv) {
        for (Eigen::Index tt = 0; tt < T_rows; ++tt) {
            if (fdp(tt, vv) <= tFDR && result.R_mat(tt, vv) >= val_max) {
                val_max = result.R_mat(tt, vv);
                sel_t = tt;
                sel_v = vv;
                any_feasible = true;
            }
        }
    }
    if (!any_feasible) {
        // No feasible cell: nothing selectable at the target FDR
        result.selected_var = VectorXi::Zero(p);
        result.v_thresh = 1.0;
        return result;
    }

    result.v_thresh = V(sel_v);
    result.v_index = sel_v;
    result.T_star = static_cast<std::size_t>(sel_t) + 1;
    result.selected_var = VectorXi::Zero(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (phi(sel_t, j) > result.v_thresh) {
            result.selected_var(j) = 1;
        }
    }
    return result;
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_selector_methods::ad::ctrex_utils::fdp */

#endif /* CTREX_SELECTOR_METHODS_AD_CTREX_UTILS_CTREX_FDP_HPP */
