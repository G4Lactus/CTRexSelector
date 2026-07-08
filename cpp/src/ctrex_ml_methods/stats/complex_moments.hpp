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

// Eigen includes
#include <Eigen/Dense>

// utils includes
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
 * @param cov Hermitian (p x p) moment or covariance matrix.
 *
 * @return Complex correlation matrix with unit real diagonal.
 */
inline ctrex::ctrex_utils::types::MatrixXcd complexCorrelation(
    const Eigen::Ref<const ctrex::ctrex_utils::types::MatrixXcd>& cov
) {
    using ctrex::ctrex_utils::types::MatrixXcd;
    using ctrex::ctrex_utils::types::VectorXd;

    const Eigen::Index p = cov.rows();
    if (cov.cols() != p) {
        throw std::invalid_argument("Correlation input must be square.");
    }

    const VectorXd vars = cov.diagonal().real();
    MatrixXcd corr(p, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < p; ++i) {
            corr(i, j) = cov(i, j) / std::sqrt(vars(i) * vars(j));
        }
    }
    return corr;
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
    using ctrex::ctrex_utils::types::MatrixXd;

    const auto corr = complexCorrelation(hermitianSecondMoment(X));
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

// ===================================================================================

} /* End of namespace ctrex::ctrex_ml_methods::stats */

#endif /* CTREX_ML_METHODS_STATS_COMPLEX_MOMENTS_HPP */
