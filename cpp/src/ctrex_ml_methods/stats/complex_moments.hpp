// ===================================================================================
// complex_moments.hpp
// ===================================================================================
#ifndef CTREX_ML_METHODS_STATS_COMPLEX_MOMENTS_HPP
#define CTREX_ML_METHODS_STATS_COMPLEX_MOMENTS_HPP
// ===================================================================================
/**
 * @file complex_moments.hpp
 *
 * @brief Hermitian second moments, complex correlation, and the coherence-based
 * distance matrix (ports of CTrex complex_cov.R / complex_corr_dist.R).
 *
 * @details All second-moment matrices use the Hermitian product X^H X and
 * Bessel's correction (n - 1). Two variants exist:
 *
 * - hermitianSecondMoment: UNCENTERED X^H X / (n - 1). This deliberately
 *   replicates the R reference (complex_cov.R computes a centered copy but
 *   multiplies the uncentered X; complex_corr_dist.R explicitly comments that
 *   centering "causes trouble with clustering a steering matrix"). This is
 *   the moment matrix used for GVS clustering and GVS dummy covariances.
 * - complexCovariance: properly CENTERED covariance, provided for general use.
 *
 * The clustering distance is d_ij = 1 - |rho_ij| (coherence magnitude; the
 * complex correlation phase is deliberately discarded).
 */
// ===================================================================================

// std includes
#include <cmath>
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <ctrex_utils/fp_classify/fp_classify.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ctrex_ml_methods::stats
namespace ctrex::ctrex_ml_methods::stats {

// ===================================================================================

/**
 * @brief Uncentered Hermitian second moment matrix X^H X / (n - 1).
 *
 * @details R-faithful port of complex_cov.R / complex_corr_dist.R: the input
 * is NOT mean-centered before forming the product.
 *
 * @param X Complex predictor matrix (n x p), n >= 2.
 *
 * @return Hermitian (p x p) complex matrix.
 */
inline ctrex::ctrex_utils::types::MatrixXcd hermitianSecondMoment(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X
) {
    const Eigen::Index n = X.rows();
    if (n < 2) {
        throw std::invalid_argument("hermitianSecondMoment requires n >= 2.");
    }
    return (X.adjoint() * X) / static_cast<double>(n - 1);
}


/**
 * @brief Centered complex covariance matrix Xc^H Xc / (n - 1).
 *
 * @param X Complex predictor matrix (n x p), n >= 2.
 *
 * @return Hermitian (p x p) complex covariance matrix.
 */
inline ctrex::ctrex_utils::types::MatrixXcd complexCovariance(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X
) {
    using ctrex::ctrex_utils::types::MatrixXcd;
    const Eigen::Index n = X.rows();
    if (n < 2) {
        throw std::invalid_argument("complexCovariance requires n >= 2.");
    }
    MatrixXcd Xc = X;
    for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
        Xc.col(j).array() -= Xc.col(j).mean();
    }
    return (Xc.adjoint() * Xc) / static_cast<double>(n - 1);
}


/**
 * @brief Complex correlation matrix from a Hermitian moment/covariance matrix.
 *
 * @details corr_ij = cov_ij / sqrt(var_i * var_j) with var = real diagonal.
 *
 * @param cov Hermitian (p x p) moment or covariance matrix. Every diagonal
 * entry must be finite and meaningfully positive: a (near-)zero variance
 * makes the correlation 0/0, and the resulting NaNs would silently poison
 * every downstream consumer (clustering in particular). The guard is
 * relative (vs. the largest variance) and bit-based (fp_classify), so it
 * holds even when a consumer compiles this header with -ffast-math.
 *
 * @return Complex correlation matrix with unit real diagonal.
 *
 * @throws std::invalid_argument for non-square input or a column with
 * non-finite or (near-)zero variance.
 */
inline ctrex::ctrex_utils::types::MatrixXcd complexCorrelation(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& cov
) {
    using ctrex::ctrex_utils::types::MatrixXcd;
    using ctrex::ctrex_utils::types::VectorXd;
    namespace fpc = ctrex::ctrex_utils::fp_classify;

    const Eigen::Index p = cov.rows();
    if (cov.cols() != p) {
        throw std::invalid_argument("Correlation input must be square.");
    }

    const VectorXd vars = cov.diagonal().real();

    // Loud degeneracy guard (relative floor; 0 for an all-zero matrix so the
    // vars <= 0 test still fires).
    constexpr double kVarFloorRel = 1e-12;
    double max_var = 0.0;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (fpc::isfinite(vars(j)) && vars(j) > max_var) { max_var = vars(j); }
    }
    const double var_floor = kVarFloorRel * max_var;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (!fpc::isfinite(vars(j)) || vars(j) <= var_floor) {
            throw std::invalid_argument(
                "complexCorrelation: column " + std::to_string(j) +
                " has non-finite or (near-)zero variance — the correlation "
                "is undefined (0/0). A constant column becomes zero under "
                "centering; disable centering (ctrl.center) or drop the "
                "column.");
        }
    }

    MatrixXcd corr(p, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < p; ++i) {
            corr(i, j) = cov(i, j) / std::sqrt(vars(i) * vars(j));
        }
    }
    return corr;
}


/**
 * @brief Uncentered Hermitian second moment of the RAW design, computed from
 * the NORMALIZED working design plus the per-column affine normalization
 * parameters — without materializing the raw matrix.
 *
 * @details With x_raw_j = s_j * x_j + m_j * 1 the raw Gram is a rank-2
 * correction of the working Gram:
 *
 *   <x_raw_i, x_raw_j> = s_i s_j G_ij + s_i conj(c_i) m_j
 *                        + s_j conj(m_i) c_j + n conj(m_i) m_j,
 *
 * with G = X^H X and c_j = sum of the entries of x_j. Extra memory is two
 * length-p vectors — the raw n x p matrix is never formed, so coherence
 * clustering on the raw column directions stays feasible for huge designs.
 * When the means are all zero (no centering) the correction vanishes and
 * this reduces to a diagonal rescaling of hermitianSecondMoment(X), which
 * the correlation normalization cancels entirely.
 *
 * @param X Normalized working matrix (n x p), n >= 2.
 * @param means Complex column means removed by the normalization (zero when
 * centering was off).
 * @param scales Real per-column scale divisors applied by the normalization.
 *
 * @return Hermitian (p x p) raw second moment X_raw^H X_raw / (n - 1).
 */
inline ctrex::ctrex_utils::types::MatrixXcd hermitianSecondMomentDenormalized(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXcd>& means,
    const Eigen::Ref<const ctrex::ctrex_utils::types::VectorXd>& scales
) {
    using ctrex::ctrex_utils::types::MatrixXcd;
    using ctrex::ctrex_utils::types::VectorXcd;

    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    if (n < 2) {
        throw std::invalid_argument(
            "hermitianSecondMomentDenormalized requires n >= 2.");
    }
    if (means.size() != p || scales.size() != p) {
        throw std::invalid_argument(
            "hermitianSecondMomentDenormalized: means/scales length must "
            "equal the column count.");
    }

    const MatrixXcd G = X.adjoint() * X;
    const VectorXcd c = X.colwise().sum();  // 1^H x_j per column

    const VectorXcd sc_conj =
        (scales.array() * c.conjugate().array()).matrix();  // s_i conj(c_i)
    const VectorXcd sc = (scales.array() * c.array()).matrix();  // s_j c_j

    MatrixXcd raw =
        scales.asDiagonal() * G * scales.asDiagonal();
    raw.noalias() += sc_conj * means.transpose();
    raw.noalias() += means.conjugate() * sc.transpose();
    raw.noalias() += static_cast<double>(n) *
                     (means.conjugate() * means.transpose());
    return raw / static_cast<double>(n - 1);
}


/**
 * @brief Coherence distance d_ij = 1 - |rho_ij| from a Hermitian moment or
 * covariance matrix.
 *
 * @details The result is a symmetric real (p x p) matrix with zero diagonal,
 * suitable for hierarchical clustering. Degenerate (zero-variance) columns
 * are rejected loudly by the complexCorrelation guard.
 *
 * @param cov Hermitian (p x p) moment or covariance matrix.
 *
 * @return Symmetric real distance matrix (p x p).
 */
inline ctrex::ctrex_utils::types::MatrixXd coherenceDistanceFromMoment(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& cov
) {
    using ctrex::ctrex_utils::types::MatrixXd;

    const auto corr = complexCorrelation(cov);
    const Eigen::Index p = corr.rows();

    MatrixXd dist(p, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < p; ++i) {
            dist(i, j) = 1.0 - std::abs(corr(i, j));
        }
        dist(j, j) = 0.0;
    }
    // Enforce exact symmetry against rounding
    dist = 0.5 * (dist + dist.transpose()).eval();
    return dist;
}


/**
 * @brief Coherence distance matrix d_ij = 1 - |rho_ij| (complex_corr_dist.R).
 *
 * @details Uses the UNCENTERED Hermitian second moment (R-faithful). The
 * result is a symmetric real (p x p) matrix with zero diagonal, suitable for
 * hierarchical clustering.
 *
 * @param X Complex predictor matrix (n x p), n >= 2.
 *
 * @return Symmetric real distance matrix (p x p).
 */
inline ctrex::ctrex_utils::types::MatrixXd correlationDistanceMatrix(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& X
) {
    return coherenceDistanceFromMoment(hermitianSecondMoment(X));
}

// ===================================================================================

} /* End of namespace ctrex::ctrex_ml_methods::stats */

#endif /* CTREX_ML_METHODS_STATS_COMPLEX_MOMENTS_HPP */
