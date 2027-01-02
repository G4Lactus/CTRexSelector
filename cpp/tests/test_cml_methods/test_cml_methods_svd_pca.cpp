#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/pca/pca.hpp>
#include <cml_methods/stats/complex_moments.hpp>
#include <cml_methods/svd/svd.hpp>
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

#include "../support/eigen_threads.hpp"

namespace svd = ctrex::ml_methods::svd;
namespace pca = ctrex::ml_methods::pca;
namespace stats = ctrex::ml_methods::stats;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace fx = ctrex::test::support;
namespace omp_utils = ctrex::utils::openmp;
namespace ct = ctrex::utils::types;

namespace ctrex::test::ml_methods {

namespace {

/** @brief Returns the text of the exception that @p action throws. It has to be of the class Error itself: a
 *  std::invalid_argument is a std::logic_error as well. */
template <typename Error, typename Action>
std::string refusal_of(Action&& action) {
    try {
        action();
    } catch (const std::exception& e) {
        return std::string(typeid(e) == typeid(Error) ? "" : "(another class of exception) ") + e.what();
    }
    return "(no exception)";
}

/** @brief True when two matrices or vectors hold the same bits. */
template <typename Derived>
bool same_bits(const Eigen::PlainObjectBase<Derived>& A, const Eigen::PlainObjectBase<Derived>& B) {
    using Entry = typename Derived::Scalar;
    return A.rows() == B.rows() && A.cols() == B.cols() &&
           std::memcmp(A.data(), B.data(), static_cast<std::size_t>(A.size()) * sizeof(Entry)) == 0;
}

/** @brief A seeded n x p matrix whose columns have a mean and a scale of their own, so that the centering and the
 *  normalization both change the result. */
ct::MatrixXcd shifted_matrix(Eigen::Index n, Eigen::Index p, std::uint64_t seed) {
    ct::MatrixXcd X(n, p);
    dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), seed);
    for (Eigen::Index j = 0; j < p; ++j) {
        X.col(j) *= 0.5 + static_cast<double>(j % 4);
        X.col(j).array() += ct::Scalar(1.0 - 0.25 * static_cast<double>(j % 7), 0.5 * static_cast<double>(j % 3));
    }
    return X;
}

/** @brief The settings of a PCA and a matrix, for a loop over the cases of a test. */
struct PCACase {
    bool center;
    bool normalize;
    svd::SVDMethod method;
    ct::MatrixXcd X;

    [[nodiscard]] pca::PCA model() const { return pca::PCA(center, normalize, method); }
    [[nodiscard]] std::string text() const {
        return std::string(center ? "center, " : "no center, ") + (normalize ? "normalize, " : "no normalize, ") +
               std::to_string(X.rows()) + " x " + std::to_string(X.cols()) + ", method " +
               std::to_string(static_cast<int>(method));
    }
};

/** @brief Calls @p check with every pair of the two settings, both methods, and a tall and a wide matrix. Both have
 *  16 columns or more, because Eigen's divide-and-conquer SVD runs the Jacobi SVD below that. */
template <typename Check>
void for_each_pca_case(Check&& check) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{45, 20}, {18, 28}}) {
        const ct::MatrixXcd X = shifted_matrix(n, p, 31);
        for (const auto method : {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER}) {
            for (const bool center : {true, false}) {
                for (const bool normalize : {true, false}) { check(PCACase{center, normalize, method, X}); }
            }
        }
    }
}

/** @brief Expects that two fitted PCAs hold the same bits in every accessor. */
void expect_same_fit(const pca::PCA& a, const pca::PCA& b, const std::string& what) {
    EXPECT_TRUE(same_bits(a.get_means(), b.get_means())) << what;
    EXPECT_TRUE(same_bits(a.get_norms(), b.get_norms())) << what;
    EXPECT_TRUE(same_bits(a.get_loadings(), b.get_loadings())) << what;
    EXPECT_TRUE(same_bits(a.get_explained_variance(), b.get_explained_variance())) << what;
    EXPECT_TRUE(same_bits(a.get_scores(), b.get_scores())) << what;
}

/** @brief Expects that every accessor and transform() of a PCA without a fit throw std::logic_error and name
 *  themselves. */
void expect_unfitted(const pca::PCA& model, const std::string& what) {
    const auto refusal = [](const auto& action) { return refusal_of<std::logic_error>(action); };
    EXPECT_EQ(refusal([&] { (void)model.get_means(); }), "PCA: get_means() called before fit().") << what;
    EXPECT_EQ(refusal([&] { (void)model.get_norms(); }), "PCA: get_norms() called before fit().") << what;
    EXPECT_EQ(refusal([&] { (void)model.get_loadings(); }), "PCA: get_loadings() called before fit().") << what;
    EXPECT_EQ(refusal([&] { (void)model.get_explained_variance(); }),
              "PCA: get_explained_variance() called before fit().") << what;
    EXPECT_EQ(refusal([&] { (void)model.get_scores(); }), "PCA: get_scores() called before fit().") << what;
    EXPECT_EQ(refusal([&] { (void)model.transform(ct::MatrixXcd::Ones(4, 12)); }),
              "PCA: transform() called before fit().") << what;
    EXPECT_EQ(refusal([&] { (void)model.transform(ct::MatrixXcd(4, 0)); }),
              "PCA: transform() called before fit().") << what << ", no column";
}

} // namespace

class ComplexSVDTest : public ::testing::Test {
protected:
    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(40, 12);
        dummygen::generate_dummies(X_, 40, 12, 21);
    }
};

TEST_F(ComplexSVDTest, ReconstructionAndUnitarity) {
    const auto result = svd::SVD().compute(X_);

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
            const auto result = svd::SVD(method).compute(X);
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
    const auto by_default = svd::SVD().compute(X);
    const auto jacobi = svd::SVD(svd::SVDMethod::JACOBI).compute(X);
    const auto divide = svd::SVD(svd::SVDMethod::DIVIDE_AND_CONQUER).compute(X);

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
                (void)svd::SVD(method).compute(X);
                ADD_FAILURE() << "the SVD took a value that is not finite";
            } catch (const std::invalid_argument& e) {
                EXPECT_EQ(std::string(e.what()), "SVD: " + place);
            }
            try {
                (void)pca::PCA(true, false, method).fit(X);
                ADD_FAILURE() << "the PCA took a value that is not finite";
            } catch (const std::invalid_argument& e) {
                EXPECT_EQ(std::string(e.what()), "PCA: " + place);
            }
        }
    }
}

TEST_F(ComplexSVDTest, PCAPassesTheMethodToTheSVD) {
    const auto by_default = pca::PCA().fit(X_);
    const auto jacobi = pca::PCA(true, false, svd::SVDMethod::JACOBI).fit(X_);
    const auto divide = pca::PCA(true, false, svd::SVDMethod::DIVIDE_AND_CONQUER).fit(X_);

    EXPECT_TRUE((by_default.Z.array() == jacobi.Z.array()).all());
    EXPECT_TRUE(jacobi.explained_variance.isApprox(divide.explained_variance, 1e-12));
}

TEST_F(ComplexSVDTest, PCADecorrelatesAndExplainsVariance) {
    const auto result = pca::PCA().fit(X_);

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
    const auto reduced = pca::PCA().fit(X_, 3);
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
            (void)pca::PCA().fit(X, n_components);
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
    EXPECT_EQ(pca::PCA().fit(X_, 1).V.cols(), 1);
    EXPECT_EQ(pca::PCA().fit(X_, 12).V.cols(), 12);
    EXPECT_EQ(pca::PCA().fit(wide, 5).V.cols(), 5);
    EXPECT_EQ(pca::PCA().fit(wide, -1).V.cols(), 5);
}

/** @brief The SVD takes the same numbers of components as the PCA and refuses the others under its own name. */
TEST_F(ComplexSVDTest, TheSVDRefusesANumberOfComponentsThatXDoesNotHave) {
    const auto refusal = [](const ct::MatrixXcd& X, Eigen::Index n_components) {
        return refusal_of<std::invalid_argument>([&] { (void)svd::SVD().compute(X, n_components); });
    };
    const ct::MatrixXcd wide = X_.topRows(5);
    for (const Eigen::Index n_components : {0, -2, -7}) {
        EXPECT_EQ(refusal(X_, n_components),
                  "SVD: n_components must be >= 1, or -1 for all components. Got: " + std::to_string(n_components));
    }
    EXPECT_EQ(refusal(X_, 13), "SVD: n_components must be <= min(n, p). Got: n_components = 13, n = 40, p = 12");
    EXPECT_EQ(refusal(wide, 6), "SVD: n_components must be <= min(n, p). Got: n_components = 6, n = 5, p = 12");
    EXPECT_EQ(svd::SVD().compute(X_, 12).S.size(), 12);
    EXPECT_EQ(svd::SVD().compute(wide, -1).S.size(), 5);
}

/** @brief A number of components only shortens the factors: the leading triplets hold the bits of the full
 *  decomposition, and so do the leading components of a PCA. */
TEST_F(ComplexSVDTest, AReducedResultIsTheLeadingPartOfTheFullOneBitForBit) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        const svd::SVDResult full = svd::SVD(c.method).compute(c.X);
        const svd::SVDResult leading = svd::SVD(c.method).compute(c.X, 3);
        EXPECT_TRUE(same_bits(leading.U, ct::MatrixXcd(full.U.leftCols(3))));
        EXPECT_TRUE(same_bits(leading.S, ct::VectorXd(full.S.head(3))));
        EXPECT_TRUE(same_bits(leading.V, ct::MatrixXcd(full.V.leftCols(3))));

        const pca::PCAResult all = c.model().fit(c.X);
        const pca::PCAResult three = c.model().fit(c.X, 3);
        EXPECT_TRUE(same_bits(three.Z, ct::MatrixXcd(all.Z.leftCols(3))));
        EXPECT_TRUE(same_bits(three.V, ct::MatrixXcd(all.V.leftCols(3))));
        EXPECT_TRUE(same_bits(three.explained_variance, ct::VectorXd(all.explained_variance.head(3))));
    });
}

/** @brief The constructors refuse a method outside the enumeration. */
TEST_F(ComplexSVDTest, AMethodOutsideTheEnumerationIsRefusedByTheConstructor) {
    const auto unknown = static_cast<svd::SVDMethod>(7);
    EXPECT_EQ(refusal_of<std::invalid_argument>([&] { svd::SVD refused(unknown); }), "SVD: unknown method.");
    EXPECT_THROW(pca::PCA(true, false, unknown), std::invalid_argument);
}

/** @brief The PCA without arguments centers, does not normalize and runs the Jacobi SVD, bit for bit. */
TEST_F(ComplexSVDTest, ThePCACentersAndDoesNotNormalizeByDefault) {
    const ct::MatrixXcd X = shifted_matrix(60, 40, 31);
    pca::PCA by_default;
    pca::PCA named(/*center=*/true, /*normalize=*/false, svd::SVDMethod::JACOBI);
    (void)by_default.fit(X);
    (void)named.fit(X);
    expect_same_fit(by_default, named, "the defaults");

    // Every other pair of settings gives other scores on this matrix
    for (const auto& [center, normalize] : {std::pair{true, true}, {false, false}, {false, true}}) {
        EXPECT_FALSE(pca::PCA(center, normalize).fit(X).Z.isApprox(by_default.get_scores(), 1e-3))
            << "center " << center << ", normalize " << normalize;
    }
}

/** @brief The PCA runs the SVD of its method: without the two settings it holds the factors of that SVD bit for bit.
 *  The two algorithms round differently at these sizes, so a PCA that drops its method fails here. */
TEST_F(ComplexSVDTest, ThePCAHoldsTheFactorsOfTheSVDOfItsMethod) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{60, 40}, {25, 45}}) {
        SCOPED_TRACE(std::to_string(n) + " x " + std::to_string(p));
        const ct::MatrixXcd X = shifted_matrix(n, p, 31);
        const svd::SVDResult jacobi = svd::SVD(svd::SVDMethod::JACOBI).compute(X);
        const svd::SVDResult divide = svd::SVD(svd::SVDMethod::DIVIDE_AND_CONQUER).compute(X);
        ASSERT_FALSE(same_bits(jacobi.V, divide.V));

        const pca::PCAResult of_jacobi = pca::PCA(false, false, svd::SVDMethod::JACOBI).fit(X);
        const pca::PCAResult of_divide = pca::PCA(false, false, svd::SVDMethod::DIVIDE_AND_CONQUER).fit(X);
        EXPECT_TRUE(same_bits(of_jacobi.V, jacobi.V));
        EXPECT_TRUE(same_bits(of_jacobi.Z, ct::MatrixXcd(jacobi.U * jacobi.S.asDiagonal())));
        EXPECT_TRUE(same_bits(of_divide.V, divide.V));
        EXPECT_TRUE(same_bits(of_divide.Z, ct::MatrixXcd(divide.U * divide.S.asDiagonal())));
    }
}

/** @brief fit() returns a result and keeps the same values: every accessor holds the bits of the returned one,
 *  for all components and for three. */
TEST_F(ComplexSVDTest, TheAccessorsOfThePCAHoldTheBitsOfTheReturnedResult) {
    for_each_pca_case([](const PCACase& c) {
        pca::PCA model = c.model();
        for (const Eigen::Index n_components : {-1, 3}) {
            SCOPED_TRACE(c.text() + ", n_components " + std::to_string(n_components));
            const pca::PCAResult result = model.fit(c.X, n_components);
            const Eigen::Index r = n_components == -1 ? std::min(c.X.rows(), c.X.cols()) : n_components;
            ASSERT_EQ(result.Z.rows(), c.X.rows());
            ASSERT_EQ(result.Z.cols(), r);
            ASSERT_EQ(result.V.rows(), c.X.cols());
            ASSERT_EQ(result.V.cols(), r);
            ASSERT_EQ(result.explained_variance.size(), r);
            EXPECT_TRUE(same_bits(model.get_scores(), result.Z));
            EXPECT_TRUE(same_bits(model.get_loadings(), result.V));
            EXPECT_TRUE(same_bits(model.get_explained_variance(), result.explained_variance));
        }
    });
}

/** @brief The means are those of the columns, or zeros without centering. The norms are those of the columns after
 *  the centering, or ones without normalization. */
TEST_F(ComplexSVDTest, TheMeansAndTheNormsAreThoseOfTheColumnsOrZerosAndOnes) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        pca::PCA model = c.model();
        (void)model.fit(c.X, 3);
        ASSERT_EQ(model.get_means().size(), c.X.cols());
        ASSERT_EQ(model.get_norms().size(), c.X.cols());
        // Worst case over 2,000 seeds: 5.8e-16
        for (Eigen::Index j = 0; j < c.X.cols(); ++j) {
            const ct::Scalar mean = c.center ? c.X.col(j).sum() / static_cast<double>(c.X.rows()) : ct::Scalar(0.0);
            const double norm = c.normalize ? (c.X.col(j).array() - mean).matrix().norm() : 1.0;
            if (c.center) {
                EXPECT_LE(std::abs(model.get_means()(j) - mean), 1e-13 * norm) << "column " << j;
            } else {
                EXPECT_EQ(model.get_means()(j), mean) << "column " << j;
            }
            if (c.normalize) {
                EXPECT_NEAR(model.get_norms()(j), norm, 1e-13 * norm) << "column " << j;
            } else {
                EXPECT_EQ(model.get_norms()(j), 1.0) << "column " << j;
            }
        }
    });
}

/** @brief Every accessor and transform() throw std::logic_error before a fit and name themselves, also after a
 *  first fit that was refused. */
TEST_F(ComplexSVDTest, EveryAccessorAndTransformNameThemselvesBeforeAFit) {
    pca::PCA model;
    expect_unfitted(model, "no fit");
    EXPECT_THROW((void)model.fit(X_, 13), std::invalid_argument);
    expect_unfitted(model, "a refused first fit");
}

/** @brief A move takes the fit along: the target holds its bits, and the source is as unfitted as a new object and
 *  can be fitted again. It holds for the construction and for the assignment, also onto an object with a fit. */
TEST_F(ComplexSVDTest, AMovedFromPCAIsNotFittedAndCanBeFittedAgain) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        const ct::MatrixXcd other = shifted_matrix(20, 17, 37);
        pca::PCA reference = c.model();
        (void)reference.fit(c.X, 3);
        pca::PCA refitted = c.model();
        (void)refitted.fit(other);

        const auto check = [&](pca::PCA& source, const pca::PCA& target, const std::string& what) {
            expect_same_fit(target, reference, what);
            EXPECT_TRUE(same_bits(target.transform(c.X), reference.transform(c.X))) << what;
            expect_unfitted(source, what);
            (void)source.fit(other);
            expect_same_fit(source, refitted, what + ", the source fitted again");
            expect_same_fit(target, reference, what + ", the target after that fit");
        };
        pca::PCA source = reference;
        pca::PCA constructed(std::move(source));
        check(source, constructed, "move construction");

        source = reference;
        pca::PCA unfitted;
        unfitted = std::move(source);
        check(source, unfitted, "move assignment onto an object without a fit");

        source = reference;
        pca::PCA fitted(!c.center, !c.normalize);
        (void)fitted.fit(other);
        fitted = std::move(source);
        check(source, fitted, "move assignment onto an object with a fit");
    });
}

/** @brief transform() of the fitted matrix gives the scores, and of other rows ((X_new - means) / norms) V, without
 *  a conjugate. */
TEST_F(ComplexSVDTest, TransformGivesTheScoresAndProjectsNewRows) {
    for_each_pca_case([](const PCACase& c) {
        const ct::MatrixXcd X_new = shifted_matrix(7, c.X.cols(), 32);
        pca::PCA model = c.model();
        for (const Eigen::Index n_components : {-1, 3}) {
            SCOPED_TRACE(c.text() + ", n_components " + std::to_string(n_components));
            const pca::PCAResult result = model.fit(c.X, n_components);
            // Worst case over 2,000 seeds: 1.2e-14 for the scores, 4.8e-16 for the new rows
            EXPECT_LE((model.transform(c.X) - result.Z).norm(), 1e-12 * result.Z.norm());

            ct::MatrixXcd expected = ct::MatrixXcd::Zero(X_new.rows(), result.V.cols());
            for (Eigen::Index j = 0; j < X_new.cols(); ++j) {
                const ct::VectorXcd column =
                    (X_new.col(j).array() - model.get_means()(j)).matrix() / model.get_norms()(j);
                expected += column * result.V.row(j);
            }
            EXPECT_LE((model.transform(X_new) - expected).norm(), 1e-12 * expected.norm());
        }
    });
}

/** @brief transform() refuses another number of columns than the fit, for every setting. */
TEST_F(ComplexSVDTest, TransformRefusesAnotherNumberOfColumnsThanTheFit) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        const Eigen::Index p = c.X.cols();
        pca::PCA model = c.model();
        (void)model.fit(c.X, 3);
        for (const Eigen::Index other : {p - 1, p + 1, Eigen::Index{0}}) {
            const ct::MatrixXcd X_new = ct::MatrixXcd::Ones(4, other);
            EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)model.transform(X_new); }),
                      "PCA: transform(): X_new must have one column per column of the fit. Got: " +
                          std::to_string(other) + " columns and " + std::to_string(p) + " in the fit.");
        }
        EXPECT_EQ(model.transform(c.X.topRows(1)).rows(), 1);
    });
}

/** @brief fit() and transform() leave the matrix of the caller bit for bit, for every setting. */
TEST_F(ComplexSVDTest, FitAndTransformLeaveTheMatrixOfTheCallerBitForBit) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        ct::MatrixXcd X = c.X;
        pca::PCA model = c.model();
        (void)model.fit(X);
        EXPECT_TRUE(same_bits(X, c.X)) << "fit()";
        (void)model.transform(X);
        EXPECT_TRUE(same_bits(X, c.X)) << "transform()";
    });
}

/** @brief A refit that is refused leaves the earlier fit, and one that succeeds replaces all of it. */
TEST_F(ComplexSVDTest, ARefusedRefitLeavesTheEarlierFit) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        pca::PCA model = c.model();
        (void)model.fit(c.X, 3);
        const pca::PCA before = model;

        ct::MatrixXcd other = shifted_matrix(20, 9, 33);
        EXPECT_THROW((void)model.fit(other, 0), std::invalid_argument);
        expect_same_fit(model, before, "no component");
        EXPECT_THROW((void)model.fit(other, 10), std::invalid_argument);
        expect_same_fit(model, before, "more components than X has");
        EXPECT_THROW((void)model.fit(other.topRows(1)), std::invalid_argument);
        expect_same_fit(model, before, "one row");
        ct::MatrixXcd not_finite = other;
        not_finite(19, 8) = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW((void)model.fit(not_finite), std::invalid_argument);
        expect_same_fit(model, before, "a value that is not finite");
        EXPECT_TRUE(same_bits(model.transform(c.X), before.transform(c.X)));

        (void)model.fit(other);
        pca::PCA fresh = c.model();
        (void)fresh.fit(other);
        expect_same_fit(model, fresh, "a refit that succeeds");
    });
}

/** @brief The variances are the eigenvalues of complex_covariance(X) with centering and of
 *  hermitian_second_moment(X) without it. With normalization they are those of the complex_corr of that matrix,
 *  divided by n - 1. */
TEST_F(ComplexSVDTest, TheVariancesAreTheEigenvaluesOfTheMomentMatrixOfTheSettings) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        ct::MatrixXcd moment = c.center ? stats::complex_covariance(c.X) : stats::hermitian_second_moment(c.X);
        if (c.normalize) { moment = stats::complex_corr(moment) / static_cast<double>(c.X.rows() - 1); }

        const ct::VectorXd variances = c.model().fit(c.X).explained_variance;
        const Eigen::SelfAdjointEigenSolver<ct::MatrixXcd> solver(moment);
        const ct::VectorXd expected = solver.eigenvalues().reverse().head(variances.size());
        // Worst case over 2,000 seeds: 2.2e-14
        EXPECT_LE((variances - expected).cwiseAbs().maxCoeff(), 1e-12 * expected(0));
    });
}

/** @brief Under normalization a constant column becomes zero and its norm is reported as 1, in every unit. */
TEST_F(ComplexSVDTest, AConstantColumnBecomesZeroAndHasTheNormOne) {
    // The mean of the first two values is rounded, so the centering leaves a residue in all three units
    for (const double unit : {1.0, 1e-13, 1e13}) {
        for (const ct::Scalar value : {ct::Scalar(1.0 / 3.0, 0.7), ct::Scalar(-2.0 / 7.0, 1.3), ct::Scalar(0.0)}) {
            for (const auto method : {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER}) {
                SCOPED_TRACE(::testing::Message() << "unit " << unit << ", value " << value.real() << ", method "
                                                  << static_cast<int>(method));
                ct::MatrixXcd X = unit * shifted_matrix(40, 20, 34);
                X.col(4).setConstant(unit * value);
                pca::PCA model(true, true, method);
                const pca::PCAResult result = model.fit(X);

                EXPECT_EQ(model.get_norms()(4), 1.0);
                EXPECT_LE(std::abs(model.get_means()(4) - unit * value), 1e-13 * unit);
                // Scores and loadings give back the matrix of the SVD: zero in column 4, else columns of norm 1.
                // Worst case over 2,000 seeds: 1.4e-14, and 5.2e-15 for the sum below
                const ct::MatrixXcd preprocessed = result.Z * result.V.adjoint();
                for (Eigen::Index j = 0; j < X.cols(); ++j) {
                    EXPECT_NEAR(preprocessed.col(j).norm(), j == 4 ? 0.0 : 1.0, 1e-12) << "column " << j;
                }
                // The correlation matrix without that column has the trace 19
                EXPECT_NEAR(result.explained_variance.sum(), 19.0 / 39.0, 1e-12);
            }
        }
    }

    // Without centering only a zero column has nothing to divide by
    ct::MatrixXcd X = shifted_matrix(40, 20, 34);
    X.col(4).setZero();
    pca::PCA uncentered(false, true);
    const pca::PCAResult result = uncentered.fit(X);
    EXPECT_EQ(uncentered.get_norms()(4), 1.0);
    EXPECT_NEAR(result.explained_variance.sum(), 19.0 / 39.0, 1e-12);
}

/** @brief Without centering a constant column that is not zero is a column as any other: it has its own norm and is
 *  divided by it. */
TEST_F(ComplexSVDTest, WithoutCenteringAConstantColumnHasItsOwnNorm) {
    for (const double unit : {1.0, 1e-13, 1e13}) {
        for (const auto method : {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER}) {
            SCOPED_TRACE(::testing::Message() << "unit " << unit << ", method " << static_cast<int>(method));
            const ct::Scalar value = unit * ct::Scalar(1.0 / 3.0, 0.7);
            const double own_norm = std::abs(value) * std::sqrt(40.0);
            ct::MatrixXcd X = unit * shifted_matrix(40, 20, 34);
            X.col(4).setConstant(value);
            pca::PCA model(false, true, method);
            const pca::PCAResult result = model.fit(X);

            // Worst case over 2,000 seeds: 5.5e-16 for the norm, 2.5e-14 for the column
            EXPECT_EQ(model.get_means()(4), ct::Scalar(0.0));
            EXPECT_NEAR(model.get_norms()(4), own_norm, 1e-13 * own_norm);
            const ct::VectorXcd preprocessed = (result.Z * result.V.adjoint()).col(4);
            EXPECT_LE((preprocessed.array() - value / own_norm).matrix().norm(), 1e-12);
            EXPECT_NEAR(result.explained_variance.sum(), 20.0 / 39.0, 1e-12);
        }
    }
}

/** @brief A finite column whose norm exceeds the range of a double is refused with its number, and the refusal
 *  leaves the earlier fit and the matrix of the caller. A sum beyond the range is no reason: the mean fits. */
TEST_F(ComplexSVDTest, AColumnBeyondTheRangeOfADoubleIsRefusedWithItsNumber) {
    const auto expect_refused = [](const ct::MatrixXcd& large, bool center, bool normalize, const std::string& what) {
        SCOPED_TRACE(what + (center ? ", center" : ", no center") + (normalize ? ", normalize" : ", no normalize"));
        const std::string text =
            "PCA: the sum or the norm of column 3 of X exceeds the range of a double. Scale X down.";
        ct::MatrixXcd X = large;
        pca::PCA model(center, normalize);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)model.fit(X); }), text);
        expect_unfitted(model, "a refused first fit");

        (void)model.fit(shifted_matrix(30, 8, 38), 4);
        const pca::PCA before = model;
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)model.fit(X); }), text);
        expect_same_fit(model, before, "the earlier fit");
        EXPECT_TRUE(same_bits(X, large));
    };

    // The norm is 20 * 1e307 = 2e308
    ct::MatrixXcd large_norm = shifted_matrix(400, 5, 36);
    for (Eigen::Index i = 0; i < 400; ++i) { large_norm(i, 3) = i % 2 == 0 ? 1e307 : -1e307; }
    expect_refused(large_norm, true, true, "norm");
    expect_refused(large_norm, false, true, "norm");

    // The sum is 5.7e308 and the norm 1.6e308, in the real or in the imaginary part
    ct::MatrixXcd large_sum = shifted_matrix(12, 5, 36);
    ct::MatrixXcd large_imaginary_sum = large_sum;
    for (Eigen::Index i = 0; i < 12; ++i) {
        const double entry = 5e307 * (1.0 - 0.01 * static_cast<double>(i));
        large_sum(i, 3) = entry;
        large_imaginary_sum(i, 3) = ct::Scalar(0.0, entry);
    }
    // The mean of that column is 4.725e307, taken from the entries divided by n. Normalized the centered column
    // fits, and without normalization its variance is beyond the range.
    for (const ct::MatrixXcd& X : {large_sum, large_imaginary_sum}) {
        pca::PCA centered(true, true);
        const pca::PCAResult result = centered.fit(X);
        EXPECT_NEAR(std::abs(centered.get_means()(3)) / 4.725e307, 1.0, 1e-12);
        EXPECT_NEAR((result.Z * result.V.adjoint()).col(3).norm(), 1.0, 1e-12);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)pca::PCA(true, false).fit(X); }),
                  "PCA: the explained variance exceeds the range of a double. Scale X down, or set normalize.");
    }

    // Without centering no sum is taken, and the norm of that column is in the range
    pca::PCA uncentered(false, true);
    const pca::PCAResult result = uncentered.fit(large_sum);
    const double norm = 1e307 * (large_sum.col(3) / 1e307).norm();
    // Worst case over 2,000 seeds: 1.3e-16 for the norm, 6.5e-15 for the column
    EXPECT_NEAR(uncentered.get_norms()(3) / norm, 1.0, 1e-13);
    EXPECT_NEAR((result.Z * result.V.adjoint()).col(3).norm(), 1.0, 1e-12);
}

/** @brief Data in the unit 1e150 are in the range: the variances are those of the unit 1 times the square of the
 *  unit, or the same ones under normalization, also when a single column has that unit. */
TEST_F(ComplexSVDTest, AHugeUnitWithinTheRangeScalesTheVariances) {
    for_each_pca_case([](const PCACase& c) {
        SCOPED_TRACE(c.text());
        const double unit = 1e150;
        const ct::VectorXd expected = c.model().fit(c.X).explained_variance;
        const ct::VectorXd variances = c.model().fit(unit * c.X).explained_variance;
        const double square = c.normalize ? 1.0 : unit * unit;
        // Worst case over 2,000 seeds: 2.8e-14, and 2.0e-14 for the single column
        EXPECT_LE((variances / square - expected).cwiseAbs().maxCoeff(), 1e-12 * expected(0));
        if (c.normalize) {
            ct::MatrixXcd one_column = c.X;
            one_column.col(3) *= unit;
            const ct::VectorXd of_one_column = c.model().fit(one_column).explained_variance;
            EXPECT_LE((of_one_column - expected).cwiseAbs().maxCoeff(), 1e-12 * expected(0));
        }
    });
}

/** @brief The SVD refuses a finite matrix whose norm exceeds the range of a double: its largest singular value would
 *  be infinity. Data in the unit 1e300 are within the range, with the singular values of the unit 1 times the unit. */
TEST_F(ComplexSVDTest, TheSVDRefusesAMatrixWhoseNormExceedsTheRange) {
    ct::MatrixXcd beyond = ct::MatrixXcd::Zero(3, 2);
    beyond.col(0) << 1.7e308, -1.0e308, -1.0e308;  // the norm of this column is 2.2e308
    beyond.col(1) << 1.0, 2.0, 4.0;
    for (const auto method : {svd::SVDMethod::JACOBI, svd::SVDMethod::DIVIDE_AND_CONQUER}) {
        SCOPED_TRACE(static_cast<int>(method));
        const svd::SVD solver(method);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)solver.compute(beyond); }),
                  "SVD: the norm of X exceeds the range of a double. Scale X down.");
        const ct::VectorXd expected = solver.compute(X_).S;
        const ct::VectorXd in_a_large_unit = solver.compute(1e300 * X_).S;
        EXPECT_LE((in_a_large_unit / 1e300 - expected).cwiseAbs().maxCoeff(), 1e-12 * expected(0));
    }
}

/** @brief Without normalization the PCA refuses data whose largest variance leaves the range of a double: infinity
 *  in large units, lost digits and zero in small ones. Normalized columns fit in each of these units, a zero matrix
 *  has the variance 0, and a refusal leaves the earlier fit. */
TEST_F(ComplexSVDTest, ThePCARefusesAVarianceOutsideTheRange) {
    const std::string above =
        "PCA: the explained variance exceeds the range of a double. Scale X down, or set normalize.";
    const std::string below =
        "PCA: the explained variance falls below the range of a double. Scale X up, or set normalize.";
    const ct::VectorXd normalized = pca::PCA(true, true).fit(X_).explained_variance;
    pca::PCA model;
    (void)model.fit(X_);
    const pca::PCA before = model;
    for (const auto& [unit, text] : {std::pair<double, std::string>{1e200, above}, {1e-155, below}, {1e-170, below}}) {
        SCOPED_TRACE(unit);
        const ct::MatrixXcd X = unit * X_;
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)model.fit(X); }), text);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)pca::PCA(false, false).fit(X); }), text);
        expect_same_fit(model, before, "the earlier fit");
        const ct::VectorXd variances = pca::PCA(true, true).fit(X).explained_variance;
        EXPECT_LE((variances - normalized).cwiseAbs().maxCoeff(), 1e-12 * normalized(0));
    }
    const ct::VectorXd of_zeros = pca::PCA().fit(ct::MatrixXcd::Zero(5, 3)).explained_variance;
    EXPECT_EQ(of_zeros.cwiseAbs().maxCoeff(), 0.0);
}

/** @brief The PCA names itself and the column when an entry minus the mean leaves the range, also without
 *  normalization, and it names itself when the norm of the matrix exceeds the range. */
TEST_F(ComplexSVDTest, ThePCANamesItselfWhenCenteredDataLeaveTheRange) {
    ct::MatrixXcd X = ct::MatrixXcd::Zero(3, 2);
    X.col(0) << 1.0, 2.0, 4.0;
    X.col(1) << 1.7e308, -1.0e308, -1.0e308;  // the mean is -1e307, and 1.7e308 + 1e307 is beyond the range
    EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)pca::PCA(true, false).fit(X); }),
              "PCA: the sum or the norm of column 1 of X exceeds the range of a double. Scale X down.");
    EXPECT_EQ(refusal_of<std::invalid_argument>([&] { (void)pca::PCA(false, false).fit(X); }),
              "PCA: the norm of X exceeds the range of a double. Scale X down.");
}

/** @brief The test of a constant column compares the centered norm with the raw norm, at 2^-26 = 1.5e-8. */
TEST_F(ComplexSVDTest, AColumnIsConstantBelowTheRelativeBoundOfTheSelectors) {
    const auto norm_of = [&](double variation) {
        ct::MatrixXcd X = X_;
        X.col(4) = (variation * X_.col(4).array() + ct::Scalar(0.6, 0.8)).matrix();
        pca::PCA model(true, true);
        (void)model.fit(X);
        return model.get_norms()(4);
    };
    EXPECT_EQ(norm_of(1e-9), 1.0);
    // Over 2,000 seeds the norm lies between 0.72 and 1.27 times 1e-7 sqrt(n)
    const double raw_norm = std::sqrt(40.0);
    EXPECT_GT(norm_of(1e-7), 0.5e-7 * raw_norm);
    EXPECT_LT(norm_of(1e-7), 2e-7 * raw_norm);
}

/** @brief Both classes take the budget of the library at the construction, or the one of the constructor or the
 *  setter. A budget below 1 is refused under the name of the class, and the budget stays. */
TEST_F(ComplexSVDTest, TheThreadBudgetIsTheOneOfTheLibraryByDefaultAndChecked) {
    // A call of the reference with the budget as the third argument does not compile
    static_assert(!std::is_constructible_v<pca::PCA, bool, bool, int>);

    EXPECT_EQ(svd::SVD().get_num_threads(), 1);
    EXPECT_EQ(pca::PCA().get_num_threads(), 1);
    const int former = omp_utils::set_num_threads(3);
    svd::SVD solver;
    pca::PCA model;
    EXPECT_EQ(omp_utils::set_num_threads(former), 3);
    EXPECT_EQ(solver.get_num_threads(), 3);
    EXPECT_EQ(model.get_num_threads(), 3);

    EXPECT_EQ(svd::SVD(svd::SVDMethod::JACOBI, 2).get_num_threads(), 2);
    EXPECT_EQ(pca::PCA(true, false, svd::SVDMethod::JACOBI, 2).get_num_threads(), 2);
    solver.set_num_threads(4);
    model.set_num_threads(4);
    for (const int refused : {0, -1}) {
        const std::string rest = ": n_threads must be >= 1. Got: " + std::to_string(refused);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { solver.set_num_threads(refused); }), "SVD" + rest);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { model.set_num_threads(refused); }), "PCA" + rest);
        EXPECT_EQ(refusal_of<std::invalid_argument>([&] { svd::SVD none(svd::SVDMethod::JACOBI, refused); }),
                  "SVD" + rest);
        EXPECT_EQ(refusal_of<std::invalid_argument>(
                      [&] { pca::PCA none(true, false, svd::SVDMethod::JACOBI, refused); }),
                  "PCA" + rest);
    }
    EXPECT_EQ(solver.get_num_threads(), 4);
    EXPECT_EQ(model.get_num_threads(), 4);
}

/** @brief The budget of a PCA reaches its SVD and the product of transform(): under a budget of two both hold the
 *  bits of two threads, while Eigen holds one thread for the process. Live in a build without BLAS. */
TEST_F(ComplexSVDTest, TheBudgetOfThePCAReachesItsSVDAndTransform) {
    if (!fx::eigen_keeps_two_threads()) { GTEST_SKIP() << "Eigen keeps no thread count of two in this build"; }
    const auto method = svd::SVDMethod::DIVIDE_AND_CONQUER;
    const ct::MatrixXcd X = shifted_matrix(600, 400, 35);
    ct::MatrixXcd Xc = X;
    for (Eigen::Index j = 0; j < Xc.cols(); ++j) { Xc.col(j).array() -= Xc.col(j).mean(); }

    // Eigen alone tells whether the thread count reaches the bits at all
    const auto loadings_of_eigen = [&](int eigen_threads) -> ct::MatrixXcd {
        const fx::EigenThreadsScope threads(eigen_threads);
        return Eigen::BDCSVD<ct::MatrixXcd, Eigen::ComputeThinU | Eigen::ComputeThinV>(Xc).matrixV();
    };
    const ct::MatrixXcd V_of_one = loadings_of_eigen(1);
    const ct::MatrixXcd V_of_two = loadings_of_eigen(2);
    if (same_bits(V_of_one, V_of_two)) { GTEST_SKIP() << "the bits of Eigen's SVD do not follow its threads here"; }

    const fx::EigenThreadsScope process(1);
    const svd::SVDResult two = svd::SVD(method, 2).compute(Xc);
    EXPECT_TRUE(same_bits(two.V, V_of_two));

    pca::PCA model(true, false, method, 2);
    const pca::PCAResult result = model.fit(X);
    EXPECT_TRUE(same_bits(result.V, two.V));
    EXPECT_TRUE(same_bits(result.Z, ct::MatrixXcd(two.U * two.S.asDiagonal())));
    const ct::MatrixXcd projected = model.transform(X);
    const auto product_under = [&](int eigen_threads) -> ct::MatrixXcd {
        const fx::EigenThreadsScope threads(eigen_threads);
        return Xc * two.V;
    };
    EXPECT_TRUE(same_bits(projected, product_under(2)));

    // The setter reaches both as well
    model.set_num_threads(1);
    EXPECT_TRUE(same_bits(model.transform(X), product_under(1)));
    EXPECT_TRUE(same_bits(model.fit(X).V, V_of_one));
}

} /* End of namespace ctrex::test::ml_methods */
