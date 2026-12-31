// ===================================================================================
// complex_moments.hpp
// ===================================================================================
#ifndef CML_METHODS_STATS_COMPLEX_MOMENTS_HPP
#define CML_METHODS_STATS_COMPLEX_MOMENTS_HPP
// ===================================================================================
/**
 * @file complex_moments.hpp
 *
 * @brief Hermitian second moments, complex correlation, and the coherence-based
 * distance matrix.
 *
 * @details All second-moment matrices use the Hermitian product X^H X and
 * Bessel's correction (n - 1). Two variants exist:
 *
 * - hermitian_second_moment: UNCENTERED X^H X / (n - 1) of the matrix as
 *   given. The selectors hand in their working design, which they
 *   center themselves under CTRexControl::center, for the clustering of
 *   T-Rex+GVS and T-Rex+DA and for the covariances of the
 *   COMPLEX_GAUSSIAN cluster dummies of T-Rex+GVS.
 * - complex_covariance: properly CENTERED covariance, provided for general use.
 *
 * The clustering distance is d_ij = 1 - |rho_ij| (coherence magnitude; the
 * complex correlation phase is deliberately discarded).
 */
// ===================================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::cml_methods::stats
namespace ctrex::cml_methods::stats {

// ===================================================================================

/**
 * @brief Uncentered Hermitian second moment matrix X^H X / (n - 1).
 *
 * @details The input is NOT mean-centered before forming the product.
 *
 * @param X Complex predictor matrix (n x p), n >= 2.
 *
 * @return Hermitian (p x p) complex matrix.
 */
inline ctrex::cutils::types::MatrixXcd hermitian_second_moment(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X
) {
    const Eigen::Index n = X.rows();
    if (n < 2) {
        throw std::invalid_argument(
            "hermitian_second_moment: the number of rows of X must be >= 2. Got: " + std::to_string(n));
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
inline ctrex::cutils::types::MatrixXcd complex_covariance(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X
) {
    using ctrex::cutils::types::MatrixXcd;
    const Eigen::Index n = X.rows();
    if (n < 2) {
        throw std::invalid_argument(
            "complex_covariance: the number of rows of X must be >= 2. Got: " + std::to_string(n));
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
 * @details corr_ij = cov_ij / sqrt(var_i * var_j) with var = real diagonal. Where the product leaves the range
 * of a double, as for columns that all have a norm near 1e-80, the roots are multiplied instead.
 *
 * @param cov Hermitian (p x p) moment or covariance matrix. Every diagonal
 * entry must be finite and meaningfully positive: a (near-)zero variance
 * makes the correlation 0/0, and the resulting NaNs would silently poison
 * every downstream consumer (clustering in particular). The guard is
 * relative (vs. the largest variance) and bit-based (fp_classify), so it
 * holds even when a consumer compiles this header with -ffast-math. It
 * refuses a variance at or below 1e-12 times the largest one: the residue
 * that centering leaves of a constant column, and with it a column in units
 * a million times smaller than the others, which it cannot tell apart.
 * @param column_numbers Number under which a refusal names each column, for a cov of some columns of a design.
 * Empty (the default): the position in cov.
 *
 * @return Complex correlation matrix with unit real diagonal.
 *
 * @throws std::invalid_argument for non-square input, a list of numbers of another length, or a column with
 * non-finite or (near-)zero variance.
 */
inline ctrex::cutils::types::MatrixXcd complex_corr(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& cov,
    const std::vector<Eigen::Index>& column_numbers = {}
) {
    using ctrex::cutils::types::MatrixXcd;
    using ctrex::cutils::types::VectorXd;
    namespace fpc = ctrex::cutils::fp_classify;

    const Eigen::Index p = cov.rows();
    if (cov.cols() != p) {
        throw std::invalid_argument(
            "complex_corr: cov must be square. Got: " + std::to_string(cov.rows()) + " x " +
            std::to_string(cov.cols()) + ".");
    }
    if (!column_numbers.empty() && column_numbers.size() != static_cast<std::size_t>(p)) {
        throw std::invalid_argument(
            "complex_corr: column_numbers must be empty or have one entry per column of cov. Got: " +
            std::to_string(column_numbers.size()) + " entries and " + std::to_string(p) + " columns.");
    }

    const VectorXd vars = cov.diagonal().real();

    // Loud degeneracy guard (relative floor; 0 for an all-zero matrix so the
    // vars <= 0 test still fires).
    constexpr double relative_var_floor = 1e-12;
    double max_var = 0.0;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (fpc::isfinite(vars(j)) && vars(j) > max_var) { max_var = vars(j); }
    }
    const double var_floor = relative_var_floor * max_var;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (!fpc::isfinite(vars(j)) || vars(j) <= var_floor) {
            const Eigen::Index number =
                column_numbers.empty() ? j : column_numbers[static_cast<std::size_t>(j)];
            throw std::invalid_argument(
                "complex_corr: column " + std::to_string(number) +
                " (0-based) has a variance that is not finite or at most 1e-12 times the largest one, so its "
                "correlation is not reliable. A constant column leaves such a variance after centering, and so "
                "does a column in units a million times smaller than the others. Drop the column or bring it "
                "to the scale of the others.");
        }
    }

    MatrixXcd corr(p, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < p; ++i) {
            const double product = vars(i) * vars(j);
            const bool in_range = product >= std::numeric_limits<double>::min() && fpc::isfinite(product);
            corr(i, j) = cov(i, j) / (in_range ? std::sqrt(product) : std::sqrt(vars(i)) * std::sqrt(vars(j)));
        }
    }
    return corr;
}


/**
 * @brief Coherence distance d_ij = 1 - |rho_ij| from a Hermitian moment or
 * covariance matrix.
 *
 * @details The result is a symmetric real (p x p) matrix with zero diagonal,
 * suitable for hierarchical clustering. Degenerate (zero-variance) columns
 * are rejected loudly by the complex_corr guard.
 *
 * @param cov Hermitian (p x p) moment or covariance matrix.
 * @param column_numbers Numbers of the columns in the text of a refusal (see complex_corr()).
 *
 * @return Symmetric real distance matrix (p x p).
 */
inline ctrex::cutils::types::MatrixXd coherence_distance_from_moment(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& cov,
    const std::vector<Eigen::Index>& column_numbers = {}
) {
    using ctrex::cutils::types::MatrixXd;

    const auto corr = complex_corr(cov, column_numbers);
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
 * @brief Coherence distance matrix d_ij = 1 - |rho_ij|.
 *
 * @details Uses the UNCENTERED Hermitian second moment. The
 * result is a symmetric real (p x p) matrix with zero diagonal, suitable for
 * hierarchical clustering.
 *
 * @param X Complex predictor matrix (n x p), n >= 2.
 * @param column_numbers Numbers of the columns in the text of a refusal (see complex_corr()).
 *
 * @return Symmetric real distance matrix (p x p).
 */
inline ctrex::cutils::types::MatrixXd corr_distance_matrix(
    const Eigen::Ref<const ctrex::cutils::types::MatrixXcd>& X,
    const std::vector<Eigen::Index>& column_numbers = {}
) {
    return coherence_distance_from_moment(hermitian_second_moment(X), column_numbers);
}

// ===================================================================================

} /* End of namespace ctrex::cml_methods::stats */

#endif /* CML_METHODS_STATS_COMPLEX_MOMENTS_HPP */
