// ===================================================================================
// svd.hpp
// ===================================================================================
#ifndef CML_METHODS_SVD_SVD_HPP
#define CML_METHODS_SVD_SVD_HPP
// ===================================================================================
/**
 * @file svd.hpp
 *
 * @brief Complex singular value decomposition wrapper.
 *
 * @details Thin SVD X = U diag(S) V^H for complex matrices by one of two
 * algorithms of Eigen (SVDMethod). The default is the Jacobi SVD, as
 * compute_direct_svd of the real-valued reference: it keeps its accuracy when
 * a consumer compiles this header with fast-math. The divide-and-conquer
 * BDCSVD is faster on large matrices and loses about six digits there.
 */
// ===================================================================================

// std includes
#include <stdexcept>
#include <string>

// Eigen includes
#include <Eigen/Dense>
#include <Eigen/SVD>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::svd
namespace ctrex::ml_methods::svd {

// ===================================================================================

/**
 * @brief Thin SVD factors of a complex matrix: X = U diag(S) V^H.
 */
struct SVDResult {
    /** @brief Left singular vectors (n x r), complex, unitary columns. */
    ct::MatrixXcd U;

    /** @brief Singular values (r), real, non-negative, descending. */
    ct::VectorXd S;

    /** @brief Right singular vectors (p x r), complex, unitary columns. */
    ct::MatrixXcd V;
};


/**
 * @brief Algorithm of the SVD.
 */
enum class SVDMethod {
    /** @brief Jacobi SVD. Accurate also under a consumer's fast-math, slow on large matrices. */
    JACOBI,

    /** @brief Eigen's BDCSVD. About 30 times faster on large matrices, about six digits lost under fast-math. */
    DIVIDE_AND_CONQUER
};

/** @brief Refuses a matrix with a value that is not finite. Eigen's solvers return unwritten factors for one.
 *  @param owner Name in front of the error text.
 *  @throws std::invalid_argument with the 0-based place of the first such value, by columns. */
inline void refuse_non_finite(const char* owner, const Eigen::Ref<const ct::MatrixXcd>& X) {
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        for (Eigen::Index i = 0; i < X.rows(); ++i) {
            if (!ctrex::utils::fp_classify::isfinite(X(i, j))) {
                throw std::invalid_argument(
                    std::string(owner) + ": X(" + std::to_string(i) + ", " + std::to_string(j) +
                    ") is not finite (NaN or Inf in the real or imaginary part; 0-based index).");
            }
        }
    }
}


/**
 * @brief Complex SVD solver.
 */
class SVD {
public:
    /**
     * @brief Compute the thin SVD of a complex matrix.
     *
     * @param X Complex matrix (n x p).
     * @param method Algorithm of the SVD (default: JACOBI).
     * @param n_threads Thread budget of the Eigen products of the SVD, at least 1 (default: the library's).
     *                  DIVIDE_AND_CONQUER uses it, and JACOBI runs on one thread.
     *
     * @return SVDResult with thin U, S, V.
     * @throws std::invalid_argument if n_threads < 1, X is empty, or a value of X is not finite.
     */
    static SVDResult compute(
        const Eigen::Ref<const ct::MatrixXcd>& X,
        SVDMethod method = SVDMethod::JACOBI,
        int n_threads = ctrex::utils::openmp::get_num_threads()
    ) {

        if (n_threads < 1) {
            throw std::invalid_argument("SVD: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        // Eigen's products run on the budget for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads);

        if (X.size() == 0) {
            throw std::invalid_argument(
                "SVD: X must have at least one row and one column. Got: " + std::to_string(X.rows()) + " x " +
                std::to_string(X.cols()) + ".");
        }
        refuse_non_finite("SVD", X);

        switch (method) {
            case SVDMethod::JACOBI:
                return factors(Eigen::JacobiSVD<ct::MatrixXcd, thin_factors>(X));
            case SVDMethod::DIVIDE_AND_CONQUER:
                return factors(Eigen::BDCSVD<ct::MatrixXcd, thin_factors>(X));
        }
        throw std::invalid_argument("SVD: unknown method.");
    }

private:
    /** @brief Options of Eigen's solvers for the thin factors U and V. */
    static constexpr int thin_factors = Eigen::ComputeThinU | Eigen::ComputeThinV;

    /** @brief Thin factors of a computed Eigen SVD. */
    template <typename Solver>
    static SVDResult factors(const Solver& svd) {
        if (svd.info() != Eigen::Success) {
            throw std::runtime_error("SVD: the decomposition did not succeed, so it has no factors.");
        }
        SVDResult result;
        result.U = svd.matrixU();
        result.S = svd.singularValues();
        result.V = svd.matrixV();
        return result;
    }
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::svd */

#endif /* CML_METHODS_SVD_SVD_HPP */
