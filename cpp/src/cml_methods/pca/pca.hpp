// ===================================================================================
// pca.hpp
// ===================================================================================
#ifndef CML_METHODS_PCA_PCA_HPP
#define CML_METHODS_PCA_PCA_HPP
// ===================================================================================
/**
 * @file pca.hpp
 *
 * @brief Complex principal component analysis via SVD.
 *
 * @details Columns of the input are complex-mean-centered, then the thin SVD
 * Xc = U diag(S) V^H yields:
 * - scores Z = U diag(S) (n x r, complex),
 * - loadings V (p x r, complex, unitary columns),
 * - explained variance S_k^2 / (n - 1) (real, descending).
 *
 * The variances are the eigenvalues of complex_covariance(X). Without centering
 * they are those of hermitian_second_moment(X). With centering and normalization
 * they are those of the correlation matrix (complex_corr) divided by n - 1.
 */
// ===================================================================================

// std includes
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

// Eigen includes
#include <Eigen/Dense>

// ml_methods includes
#include <cml_methods/svd/svd.hpp>

// utils includes
#include <cutils/fp_classify/fp_classify.hpp>
#include <cutils/openmp/utils_eigen_threads.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::pca
namespace ctrex::ml_methods::pca {

// ===================================================================================

/**
 * @brief Result of a complex PCA.
 */
struct PCAResult {
    /** @brief Principal component scores Z = U diag(S) (n x r). */
    ct::MatrixXcd Z;

    /** @brief Principal directions / loadings V (p x r). */
    ct::MatrixXcd V;

    /** @brief Explained variance per component: S_k^2 / (n - 1). */
    ct::VectorXd explained_variance;
};


/** @brief Complex PCA over the SVD of the centered data matrix. The object holds the settings, fit() takes the data,
 *  and the accessors and transform() read the last fit. It holds no reference to X and never writes it. A reference
 *  from an accessor belongs to the object and shows the next fit.
 *  Shaped after the class PCA of the reference (pca.hpp), which preprocesses X in place. */
class PCA {
public:
    /** @brief Constructs the PCA with its settings.
     *  @param center Subtract the complex mean of each column. @param normalize Then divide each column by its norm.
     *  @param svd_method Algorithm of the SVD. @param n_threads Thread budget (default: that of the library).
     *  @throws std::invalid_argument if @p svd_method is unknown or @p n_threads is below 1. */
    explicit PCA(bool center = true,
                 bool normalize = false,
                 svd::SVDMethod svd_method = svd::SVDMethod::JACOBI,
                 int n_threads = ctrex::utils::openmp::get_num_threads())
        : center_(center), normalize_(normalize), svd_method_(svd_method) {
        set_num_threads(n_threads);
        (void)svd::SVD(svd_method_, n_threads_);  // refuses an unknown method
    }

    PCA(const PCA&) = default;
    PCA& operator=(const PCA&) = default;
    ~PCA() = default;

    /** @brief Takes over the settings and the fit of @p other, which then holds no fit. */
    PCA(PCA&& other) = default;

    /** @brief Takes over the settings and the fit of @p other, which then holds no fit. Eigen swaps the matrices of a
     *  move assignment, so the default would leave the earlier fit of this object in @p other. */
    PCA& operator=(PCA&& other) noexcept {
        if (this == &other) { return *this; }
        const PCA dropped(std::move(*this));
        center_ = other.center_;
        normalize_ = other.normalize_;
        svd_method_ = other.svd_method_;
        n_threads_ = other.n_threads_;
        means_ = std::move(other.means_);
        norms_ = std::move(other.norms_);
        result_ = std::move(other.result_);
        return *this;
    }

    /** @brief Sets the thread budget of transform() and of the SVD in fit(), where only DIVIDE_AND_CONQUER uses it.
     *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
    void set_num_threads(int n_threads) {
        if (n_threads < 1) {
            throw std::invalid_argument("PCA: n_threads must be >= 1. Got: " + std::to_string(n_threads));
        }
        n_threads_ = n_threads;
    }

    /** @brief Returns the thread budget of transform() and of the SVD in fit(). */
    [[nodiscard]] int get_num_threads() const noexcept { return n_threads_; }

    /** @brief Fits X (n x p, n >= 2), which is only read, and returns the result that the accessors also hold.
     *  @param n_components Number of components to keep, in [1, min(n, p)] (-1 = all).
     *  @throws std::invalid_argument if n < 2, for another number of components, if a value of X is not finite, if
     *          the norm of a centered column or of X exceeds the range of a double, or if the largest variance
     *          leaves that range on either side. An earlier fit stays then. */
    PCAResult fit(const Eigen::Ref<const ct::MatrixXcd>& X, Eigen::Index n_components = -1) {
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);

        const Eigen::Index n = X.rows();
        const Eigen::Index p = X.cols();
        if (n < 2) {
            throw std::invalid_argument(
                "PCA: the number of rows of X must be >= 2, because the variance needs two samples. Got: " +
                std::to_string(n));
        }
        svd::check_n_components("PCA", n_components, n, p);

        // The check reads the caller's values: a centered column with one NaN is NaN in every row
        svd::refuse_non_finite("PCA", X);

        ct::VectorXcd means = ct::VectorXcd::Zero(p);
        ct::VectorXd norms = ct::VectorXd::Ones(p);
        const svd::SVD solver(svd_method_, n_threads_);
        svd::SVDResult factors;
        if (center_ || normalize_) {
            ct::MatrixXcd Xc = X;
            preprocess(Xc, means, norms);
            svd::refuse_norm_above_range("PCA", Xc);
            factors = solver.compute(Xc, n_components);
        } else {
            svd::refuse_norm_above_range("PCA", X);
            factors = solver.compute(X, n_components);
        }

        PCAResult result;
        result.explained_variance = factors.S.array().square() / static_cast<double>(n - 1);
        check_largest_variance(factors.S(0), result.explained_variance(0));
        result.Z = factors.U * factors.S.asDiagonal();
        result.V = std::move(factors.V);

        // The copy comes first, so an earlier fit also stays when it runs out of memory
        PCAResult returned = result;
        means_ = std::move(means);
        norms_ = std::move(norms);
        result_ = std::move(result);
        return returned;
    }

    /** @brief Projects new rows on the fitted components: ((X_new - means) / norms) V, without a conjugate, because
     *  X = U diag(S) V^H gives X V = U diag(S). X_new (n_new x p) is only read. A column that the fit found constant
     *  keeps the rounding of its mean here.
     *  @throws std::logic_error before a fit.
     *  @throws std::invalid_argument if X_new has another number of columns than the fit. */
    [[nodiscard]] ct::MatrixXcd transform(const Eigen::Ref<const ct::MatrixXcd>& X_new) const {
        check_fitted("transform");
        // a release build has no size assertion of Eigen, so a product of other sizes reads outside the loadings
        if (X_new.cols() != means_.size()) {
            throw std::invalid_argument(
                "PCA: transform(): X_new must have one column per column of the fit. Got: " +
                std::to_string(X_new.cols()) + " columns and " + std::to_string(means_.size()) + " in the fit.");
        }
        // Eigen's products run on the budget of this object for the scope of the call
        const ctrex::utils::openmp::EigenThreadBudgetGuard eigen_threads(n_threads_);
        if (!center_ && !normalize_) { return X_new * result_.V; }
        ct::MatrixXcd Xc = X_new;
        for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
            if (center_) { Xc.col(j).array() -= means_(j); }
            if (normalize_) { Xc.col(j) = Xc.col(j) / norms_(j); }
        }
        return Xc * result_.V;
    }

    /** @brief Returns the column means of the fitted X (p), zeros without centering. Throws std::logic_error before
     *  a fit, as every accessor below. */
    const ct::VectorXcd& get_means() const { check_fitted("get_means"); return means_; }

    /** @brief Returns the column norms of the fitted X after the centering (p), ones without normalization. A zero
     *  column, and under centering a column that is constant about its mean, is divided by 1 and reported as 1.
     *  Without centering a constant column that is not zero has its own norm. */
    const ct::VectorXd& get_norms() const { check_fitted("get_norms"); return norms_; }

    /** @brief Returns the loadings (p x r), the V of the result. */
    const ct::MatrixXcd& get_loadings() const { check_fitted("get_loadings"); return result_.V; }

    /** @brief Returns the explained variance per component (r). */
    const ct::VectorXd& get_explained_variance() const {
        check_fitted("get_explained_variance");
        return result_.explained_variance;
    }

    /** @brief Returns the scores of the fitted X (n x r), the Z of the result. */
    const ct::MatrixXcd& get_scores() const { check_fitted("get_scores"); return result_.Z; }

private:
    /** @brief Bound of the constant-column test, sqrt(machine epsilon), as in the scaler and the selectors. */
    static constexpr double constant_column_ratio = 0x1p-26;

    /** @brief Refuses a fit whose largest variance is no normal number of a double: infinity for data in large units,
     *  and zero or a number without its digits for data in small units. A zero matrix keeps its variance 0.
     *  @throws std::invalid_argument that names the side of the range. Normalized columns never reach it. */
    static void check_largest_variance(double largest_singular_value, double largest_variance) {
        if (!ctrex::utils::fp_classify::isfinite(largest_variance)) {
            throw std::invalid_argument(
                "PCA: the explained variance exceeds the range of a double. Scale X down, or set normalize.");
        }
        if (largest_singular_value > 0.0 && largest_variance < std::numeric_limits<double>::min()) {
            throw std::invalid_argument(
                "PCA: the explained variance falls below the range of a double. Scale X up, or set normalize.");
        }
    }

    /** @brief Centers and normalizes the columns of @p Xc as the settings say and stores the means and the norms.
     *  A zero column, and under centering a constant one, becomes zero and keeps the norm 1. The stable norm holds
     *  for every unit of X.
     *  @throws std::invalid_argument if the norm of a centered column exceeds the range of a double. */
    void preprocess(ct::MatrixXcd& Xc, ct::VectorXcd& means, ct::VectorXd& norms) const {
        namespace fpc = ctrex::utils::fp_classify;
        for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
            const double raw_norm = normalize_ ? Xc.col(j).stableNorm() : 0.0;
            if (center_) {
                means(j) = Xc.col(j).mean();
                // The sum of finite entries can leave the range although their mean lies within it
                if (!fpc::isfinite(means(j))) { means(j) = (Xc.col(j) / static_cast<double>(Xc.rows())).sum(); }
                Xc.col(j).array() -= means(j);
            }
            // Asked without normalization as well: an entry minus the mean can leave the range
            const double norm = Xc.col(j).stableNorm();
            // The mean is asked as well: under a consumer's fast-math a column of NaN can have a finite norm
            if (!fpc::isfinite(means(j)) || !fpc::isfinite(norm)) {
                throw std::invalid_argument(
                    "PCA: the sum or the norm of column " + std::to_string(j) +
                    " of X exceeds the range of a double. Scale X down.");
            }
            if (!normalize_) { continue; }
            // Centering leaves the rounding of the mean. A raw norm that overflows measures nothing.
            if (fpc::isfinite(raw_norm) && norm <= constant_column_ratio * raw_norm) {
                Xc.col(j).setZero();
            } else {
                norms(j) = norm;
                Xc.col(j) = Xc.col(j) / norm;
            }
        }
    }

    /** @brief Throws std::logic_error that names @p member when the object holds no fit. The means of a fit have at
     *  least one entry. */
    void check_fitted(const char* member) const {
        if (means_.size() == 0) { throw std::logic_error(std::string("PCA: ") + member + "() called before fit()."); }
    }

    /** @brief Whether fit() subtracts the column means. */
    bool center_;

    /** @brief Whether fit() divides the columns by their norms. */
    bool normalize_;

    /** @brief Algorithm of the SVD. */
    svd::SVDMethod svd_method_;

    /** @brief Thread budget of transform() and of the SVD in fit(), at least 1. */
    int n_threads_ = 1;

    /** @brief Column means of the last fit (p), zeros without centering. Empty without a fit. */
    ct::VectorXcd means_;

    /** @brief Column norms of the last fit (p), ones without normalization. */
    ct::VectorXd norms_;

    /** @brief Scores, loadings and explained variance of the last fit. */
    PCAResult result_;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::pca */

#endif /* CML_METHODS_PCA_PCA_HPP */
