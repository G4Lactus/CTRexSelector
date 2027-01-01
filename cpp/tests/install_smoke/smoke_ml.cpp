// ===================================================================================
// smoke_ml.cpp
// ===================================================================================
/** @file smoke_ml.cpp
 *  @brief A consumer of the target CTRexSelector::ctrex_ml_methods alone.
 *  @details The matrix product runs through the BLAS of the build, which that one target has to bring. */
// ===================================================================================

// std includes
#include <complex>
#include <cstdio>
#include <random>

// Eigen includes
#include <Eigen/Dense>

// CTRexSelector includes
#include <cml_methods/pca/pca.hpp>
#include <cutils/random/portable_distributions.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

// ===================================================================================

int main() {
    // Portable draws, so the printed number is the same on every platform
    std::mt19937 engine(42U);
    ct::MatrixXcd X(60, 12);
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        for (Eigen::Index i = 0; i < X.rows(); ++i) {
            const auto [re, im] = ctrex::utils::random::normal_pair(engine);
            X(i, j) = std::complex<double>(re, im);
        }
    }
    const ct::MatrixXcd gram = X.adjoint() * X;
    const auto result = ctrex::ml_methods::pca::PCA().fit(X, 3);

    const bool ok = gram.trace().real() > 0.0 && result.explained_variance.size() == 3;
    std::printf("smoke_ml: first explained variance %.6f, %s\n", result.explained_variance(0),
                ok ? "ok" : "WRONG SHAPE");
    return ok ? 0 : 1;
}
