#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <Eigen/Eigenvalues>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/pca/pca.hpp>
#include <cml_methods/svd/svd.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace svd = ctrex::ml_methods::svd;
namespace pca = ctrex::ml_methods::pca;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace ct = ctrex::utils::types;

namespace ctrex::test::ml_methods {

class ComplexSVDTest : public ::testing::Test {
protected:
    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(40, 12);
        dummygen::generate_dummies(X_, 40, 12, 21);
    }
};

TEST_F(ComplexSVDTest, ReconstructionAndUnitarity) {
    const auto result = svd::SVD::compute(X_);

    ASSERT_EQ(result.S.size(), 12);
    // Reconstruction X = U S V^H
    const ct::MatrixXcd reconstruction =
        result.U * result.S.asDiagonal() * result.V.adjoint();
    EXPECT_TRUE(reconstruction.isApprox(X_, 1e-9));

    // Thin factors have unitary columns
    EXPECT_TRUE((result.U.adjoint() * result.U)
                    .isApprox(ct::MatrixXcd::Identity(12, 12), 1e-9));
    EXPECT_TRUE((result.V.adjoint() * result.V)
                    .isApprox(ct::MatrixXcd::Identity(12, 12), 1e-9));

    // Singular values non-negative descending
    for (Eigen::Index i = 1; i < result.S.size(); ++i) {
        EXPECT_LE(result.S(i), result.S(i - 1));
    }
    EXPECT_GE(result.S(result.S.size() - 1), 0.0);
}

TEST_F(ComplexSVDTest, BothMethodsReconstructTallAndWideMatrices) {
    for (const auto method : {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER}) {
        for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{60, 40}, {25, 45}}) {
            ct::MatrixXcd X(n, p);
            dummygen::generate_dummies(X, n, p, 5);
            const auto result = svd::SVD::compute(X, method);
            const std::string what = std::to_string(n) + " x " + std::to_string(p) + ", method " +
                                     std::to_string(static_cast<int>(method));

            const Eigen::Index r = std::min(n, p);
            ASSERT_EQ(result.S.size(), r) << what;
            ASSERT_EQ(result.U.cols(), r) << what;
            ASSERT_EQ(result.V.cols(), r) << what;
            const ct::MatrixXcd reconstruction = result.U * result.S.asDiagonal() * result.V.adjoint();
            EXPECT_LE((X - reconstruction).norm(), 1e-12 * X.norm()) << what;

            // The squared singular values are the leading eigenvalues of the Gram matrix.
            const Eigen::SelfAdjointEigenSolver<ct::MatrixXcd> gram(X.adjoint() * X);
            const ct::VectorXd leading = gram.eigenvalues().reverse().head(r);
            EXPECT_TRUE(result.S.array().square().matrix().isApprox(leading, 1e-10)) << what;
        }
    }
}

TEST_F(ComplexSVDTest, JacobiIsTheDefaultMethod) {
    ct::MatrixXcd X(60, 40);
    dummygen::generate_dummies(X, 60, 40, 5);
    const auto by_default = svd::SVD::compute(X);
    const auto jacobi = svd::SVD::compute(X, svd::SVDMethod::JACOBI);
    const auto divide = svd::SVD::compute(X, svd::SVDMethod::DIVIDE_AND_CONQUER);

    // The default is the Jacobi SVD bit for bit. The two algorithms agree to working precision.
    EXPECT_TRUE((by_default.S.array() == jacobi.S.array()).all());
    EXPECT_TRUE((by_default.U.array() == jacobi.U.array()).all());
    EXPECT_TRUE((by_default.V.array() == jacobi.V.array()).all());
    EXPECT_TRUE(jacobi.S.isApprox(divide.S, 1e-12));
}

/** @brief The SVD and the PCA refuse a value that is not finite and name its place. Eigen's solvers return
 *  factors that nobody wrote for such a matrix. */
TEST_F(ComplexSVDTest, AValueThatIsNotFiniteIsRefusedWithItsPlace) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::string place = "X(3, 2) is not finite (NaN or Inf in the real or imaginary part; 0-based index).";
    for (const ct::Scalar bad :
         {ct::Scalar(nan, 0.0), ct::Scalar(0.0, nan), ct::Scalar(inf, 0.0), ct::Scalar(0.0, -inf)}) {
        ct::MatrixXcd X = X_;
        X(3, 2) = bad;
        for (const auto method : {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER}) {
            try {
                (void)svd::SVD::compute(X, method);
                ADD_FAILURE() << "the SVD took a value that is not finite";
            } catch (const std::invalid_argument& e) {
                EXPECT_EQ(std::string(e.what()), "SVD: " + place);
            }
            try {
                (void)pca::PCA::fit(X, -1, method);
                ADD_FAILURE() << "the PCA took a value that is not finite";
            } catch (const std::invalid_argument& e) {
                EXPECT_EQ(std::string(e.what()), "PCA: " + place);
            }
        }
    }
}

TEST_F(ComplexSVDTest, PCAPassesTheMethodToTheSVD) {
    const auto by_default = pca::PCA::fit(X_);
    const auto jacobi = pca::PCA::fit(X_, -1, svd::SVDMethod::JACOBI);
    const auto divide = pca::PCA::fit(X_, -1, svd::SVDMethod::DIVIDE_AND_CONQUER);

    EXPECT_TRUE((by_default.Z.array() == jacobi.Z.array()).all());
    EXPECT_TRUE(jacobi.explained_variance.isApprox(divide.explained_variance, 1e-12));
}

TEST_F(ComplexSVDTest, PCADecorrelatesAndExplainsVariance) {
    const auto result = pca::PCA::fit(X_);

    // Scores are column-centered
    for (Eigen::Index j = 0; j < result.Z.cols(); ++j) {
        EXPECT_NEAR(std::abs(result.Z.col(j).mean()), 0.0, 1e-10);
    }

    // Total explained variance equals total (complex) variance of Xc
    ct::MatrixXcd Xc = X_;
    for (Eigen::Index j = 0; j < Xc.cols(); ++j) {
        Xc.col(j).array() -= Xc.col(j).mean();
    }
    const double total_variance = Xc.squaredNorm() / double(X_.rows() - 1);
    EXPECT_NEAR(result.explained_variance.sum(), total_variance, 1e-8);

    // Component truncation keeps the leading components
    const auto reduced = pca::PCA::fit(X_, 3);
    EXPECT_EQ(reduced.Z.cols(), 3);
    EXPECT_EQ(reduced.V.cols(), 3);
    EXPECT_TRUE(reduced.explained_variance.isApprox(
        result.explained_variance.head(3), 1e-9));
}

/** @brief The PCA takes -1 or a number of components in [1, min(n, p)] and refuses every other one, for a tall
 *  and for a wide matrix. */
TEST_F(ComplexSVDTest, PCARefusesANumberOfComponentsThatXDoesNotHave) {
    const auto text_of = [](const ct::MatrixXcd& X, Eigen::Index n_components) -> std::string {
        try {
            (void)pca::PCA::fit(X, n_components);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "(no std::invalid_argument)";
    };
    const ct::MatrixXcd wide = X_.topRows(5);
    for (const Eigen::Index n_components : {0, -2, -7}) {
        EXPECT_EQ(text_of(X_, n_components),
                  "PCA: n_components must be >= 1, or -1 for all components. Got: " + std::to_string(n_components));
    }
    EXPECT_EQ(text_of(X_, 13), "PCA: n_components must be <= min(n, p). Got: n_components = 13, n = 40, p = 12");
    EXPECT_EQ(text_of(wide, 6), "PCA: n_components must be <= min(n, p). Got: n_components = 6, n = 5, p = 12");

    // The bounds themselves
    EXPECT_EQ(pca::PCA::fit(X_, 1).V.cols(), 1);
    EXPECT_EQ(pca::PCA::fit(X_, 12).V.cols(), 12);
    EXPECT_EQ(pca::PCA::fit(wide, 5).V.cols(), 5);
    EXPECT_EQ(pca::PCA::fit(wide, -1).V.cols(), 5);
}

} /* End of namespace ctrex::test::ml_methods */
