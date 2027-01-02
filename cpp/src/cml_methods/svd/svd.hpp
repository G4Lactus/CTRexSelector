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
#include <algorithm>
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


/** @brief Refuses a matrix whose norm exceeds the range of a double. The largest singular value is at most that
 *  norm, so the factors of a matrix that passes are finite.
 *  @param owner Name in front of the error text.
 *  @throws std::invalid_argument if the norm of X is not finite. */
inline void refuse_norm_above_range(const char* owner, const Eigen::Ref<const ct::MatrixXcd>& X) {
    if (!ctrex::utils::fp_classify::isfinite(X.stableNorm())) {
        throw std::invalid_argument(std::string(owner) +
                                    ": the norm of X exceeds the range of a double. Scale X down.");
    }
}


/** @brief Refuses a number of components that an n x p matrix does not have: -1 (all) and [1, min(n, p)] pass.
 *  @param owner Name in front of the error text.
 *  @throws std::invalid_argument with the number that was given. */
inline void check_n_components(const char* owner, Eigen::Index n_components, Eigen::Index n, Eigen::Index p) {
    if (n_components < 1 && n_components != -1) {
        throw std::invalid_argument(
            std::string(owner) + ": n_components must be >= 1, or -1 for all components. Got: " +
            std::to_string(n_components));
    }
    if (n_components > std::min(n, p)) {
        throw std::invalid_argument(
            std::string(owner) + ": n_components must be <= min(n, p). Got: n_components = " +
            std::to_string(n_components) + ", n = " + std::to_string(n) + ", p = " + std::to_string(p));
    }
}


/** @brief Complex SVD solver. The object holds the algorithm and the thread budget, and compute() takes the matrix
 *  and returns the factors. Shaped after the class SVD of the reference (svd.hpp). */
class SVD {
public:
    /** @brief Constructs the solver with its algorithm and a thread budget (default: the budget of the library).
     *  @throws std::invalid_argument if @p method is unknown or @p n_threads is below 1. */
    explicit SVD(SVDMethod method = SVDMethod::JACOBI, int n_threads = ctrex::utils::openmp::get_num_threads())
        : method_(method) {
        set_num_threads(n_threads);
        if (method != SVDMethod::JACOBI && method != SVDMethod::DIVIDE_AND_CONQUER) {
            throw std::invalid_argument("SVD: unknown method.");
        }
    }

    /** @brief Sets the thread budget of the Eigen products of compute(). DIVIDE_AND_CONQUER uses it, and JACOBI
     *  runs on one thread.
     *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument("SVD: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief Returns the thread budget of the Eigen products of compute(). */
    [[nodiscard]] int get_num_threads() const noexcept { return n_threads_; }

    /** @brief Returns the thin SVD of X (n x p), which is only read, with its @p n_components leading triplets: a
     *  number in [1, min(n, p)], or -1 for all. Every triplet is computed in any case.
     *  @throws std::invalid_argument if X is empty or holds a value that is not finite, if the norm of X exceeds the
     *          range of a double, or for another number.
     *  @throws std::runtime_error if the decomposition does not succeed. */
    [[nodiscard]] SVDResult compute(const Eigen::Ref<const ct::MatrixXcd>& X, Eigen::Index n_components = -1) const {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);

        if (X.size() == 0) {
            throw std::invalid_argument(
                "SVD: X must have at least one row and one column. Got: " + std::to_string(X.rows()) + " x " +
                std::to_string(X.cols()) + ".");
        }
        check_n_components("SVD", n_components, X.rows(), X.cols());
        refuse_non_finite("SVD", X);
        refuse_norm_above_range("SVD", X);

        const Eigen::Index r = n_components == -1 ? std::min(X.rows(), X.cols()) : n_components;
        if (method_ == SVDMethod::DIVIDE_AND_CONQUER) {
            return factors(Eigen::BDCSVD<ct::MatrixXcd, thin_factors>(X), r);
        }
        return factors(Eigen::JacobiSVD<ct::MatrixXcd, thin_factors>(X), r);
    }

private:
    /** @brief Options of Eigen's solvers for the thin factors U and V. */
    static constexpr int thin_factors = Eigen::ComputeThinU | Eigen::ComputeThinV;

    /** @brief The @p r leading triplets of a computed Eigen SVD. */
    template <typename Solver>
    static SVDResult factors(const Solver& svd, Eigen::Index r) {
        if (svd.info() != Eigen::Success) {
            throw std::runtime_error("SVD: the decomposition did not succeed, so it has no factors.");
        }
        SVDResult result;
        result.U = svd.matrixU().leftCols(r);
        result.S = svd.singularValues().head(r);
        result.V = svd.matrixV().leftCols(r);
        return result;
    }

    /** @brief Algorithm of the SVD. */
    SVDMethod method_;

    /** @brief Thread budget of the Eigen products of compute(), at least 1. */
    int n_threads_ = 1;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::svd */

#endif /* CML_METHODS_SVD_SVD_HPP */
