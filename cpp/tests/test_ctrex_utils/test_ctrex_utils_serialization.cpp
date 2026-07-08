#include <gtest/gtest.h>

#include <complex>
#include <sstream>

#include <ctrex_utils/serialization/utils_cereal_eigen.hpp>
#include <ctrex_utils/types/ctrex_types.hpp>

namespace ct = ctrex::ctrex_utils::types;

namespace ctrex::test::utils {

TEST(SerializationTest, ComplexDenseMatrixRoundTrip) {
    ct::MatrixXcd m(3, 2);
    m << ct::Scalar(1.0, -1.0), ct::Scalar(0.5, 2.0),
         ct::Scalar(-3.0, 0.0), ct::Scalar(0.0, 0.0),
         ct::Scalar(1e-12, 7.0), ct::Scalar(4.0, -4.0);

    std::stringstream ss;
    {
        cereal::PortableBinaryOutputArchive oar(ss);
        oar(m);
    }

    ct::MatrixXcd loaded;
    {
        cereal::PortableBinaryInputArchive iar(ss);
        iar(loaded);
    }

    ASSERT_EQ(loaded.rows(), m.rows());
    ASSERT_EQ(loaded.cols(), m.cols());
    EXPECT_TRUE(loaded.isApprox(m));
}

TEST(SerializationTest, ComplexVectorRoundTrip) {
    ct::VectorXcd v(4);
    v << ct::Scalar(1.0, 2.0), ct::Scalar(-2.0, 1.0),
         ct::Scalar(0.0, -1.0), ct::Scalar(3.5, 0.25);

    std::stringstream ss;
    {
        cereal::PortableBinaryOutputArchive oar(ss);
        oar(v);
    }

    ct::VectorXcd loaded;
    {
        cereal::PortableBinaryInputArchive iar(ss);
        iar(loaded);
    }

    EXPECT_TRUE(loaded.isApprox(v));
}

TEST(SerializationTest, RealMatrixStillSupported) {
    Eigen::MatrixXd m = Eigen::MatrixXd::Random(5, 3);

    std::stringstream ss;
    {
        cereal::PortableBinaryOutputArchive oar(ss);
        oar(m);
    }

    Eigen::MatrixXd loaded;
    {
        cereal::PortableBinaryInputArchive iar(ss);
        iar(loaded);
    }

    EXPECT_TRUE(loaded.isApprox(m));
}

TEST(SerializationTest, ComplexSparseMatrixRoundTrip) {
    Eigen::SparseMatrix<ct::Scalar> sm(4, 4);
    sm.insert(0, 1) = ct::Scalar(1.0, -2.0);
    sm.insert(2, 3) = ct::Scalar(0.5, 0.5);
    sm.insert(3, 0) = ct::Scalar(-1.0, 0.0);
    sm.makeCompressed();

    std::stringstream ss;
    {
        cereal::PortableBinaryOutputArchive oar(ss);
        oar(sm);
    }

    Eigen::SparseMatrix<ct::Scalar> loaded;
    {
        cereal::PortableBinaryInputArchive iar(ss);
        iar(loaded);
    }

    EXPECT_EQ(loaded.nonZeros(), sm.nonZeros());
    EXPECT_TRUE(Eigen::MatrixXcd(loaded).isApprox(Eigen::MatrixXcd(sm)));
}

} /* End of namespace ctrex::test::utils */
