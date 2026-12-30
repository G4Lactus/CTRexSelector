#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include <cutils/serialization/utils_cereal_eigen.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::cutils::types;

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

// A machine of the other byte order swaps the bytes of the real part and of the imaginary part, each alone, and
// keeps their order. So the bytes of a complex matrix are those of its parts, written one by one, in either order.
TEST(SerializationTest, AComplexEntryKeepsItsPartsInEitherByteOrder) {
    using Options = cereal::PortableBinaryOutputArchive::Options;
    ct::MatrixXcd m(1, 2);
    m << ct::Scalar(1.0, 2.0), ct::Scalar(-3.0, 0.5);
    for (const bool little_endian : {true, false}) {
        SCOPED_TRACE(little_endian ? "little endian" : "big endian");
        const Options options = little_endian ? Options::LittleEndian() : Options::BigEndian();
        std::stringstream matrix, parts;
        {
            cereal::PortableBinaryOutputArchive oar(matrix, options);
            oar(m);
        }
        {
            cereal::PortableBinaryOutputArchive oar(parts, options);
            oar(std::size_t{1}, std::size_t{2}, 1.0, 2.0, -3.0, 0.5);
        }
        EXPECT_TRUE(matrix.str() == parts.str());

        ct::MatrixXcd loaded;
        cereal::PortableBinaryInputArchive iar(parts);
        iar(loaded);
        ASSERT_EQ(loaded.cols(), 2);
        EXPECT_EQ(loaded(0, 0), ct::Scalar(1.0, 2.0));
        EXPECT_EQ(loaded(0, 1), ct::Scalar(-3.0, 0.5));
    }
}

// A damaged file can state any size. A size that no matrix of the type has is refused before the matrix is
// touched: a resize to it would read the file into memory that the matrix does not own.
TEST(SerializationTest, ASizeThatNoMatrixHasIsRefused) {
    const auto refused = [](auto& matrix, std::size_t rows, std::size_t cols) {
        std::stringstream ss;
        {
            cereal::PortableBinaryOutputArchive oar(ss);
            oar(rows, cols);
        }
        cereal::PortableBinaryInputArchive iar(ss);
        try {
            iar(matrix);
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string("nothing was refused");
    };
    const auto text = [](std::size_t rows, std::size_t cols) {
        return "the archive states a matrix of " + std::to_string(rows) + " x " + std::to_string(cols) + " entries.";
    };

    // Beyond the largest index (a negative size for Eigen), and two sizes whose product is beyond it
    const std::size_t negative = std::numeric_limits<std::size_t>::max() / 2 + 6;
    const std::size_t large = std::size_t{1} << 31;
    struct Stated { std::size_t rows, cols; };
    for (const Stated stated : {Stated{negative, 1}, Stated{1, negative}, Stated{large, large}}) {
        ct::MatrixXcd loaded = ct::MatrixXcd::Constant(2, 3, ct::Scalar(7.0, -1.0));
        EXPECT_EQ(refused(loaded, stated.rows, stated.cols), text(stated.rows, stated.cols));
        ASSERT_EQ(loaded.rows(), 2);
        ASSERT_EQ(loaded.cols(), 3);
        EXPECT_TRUE((loaded.array() == ct::Scalar(7.0, -1.0)).all());
    }

    // A type of a fixed size takes that size alone
    Eigen::Vector3d fixed(1.0, 2.0, 3.0);
    EXPECT_EQ(refused(fixed, 4, 1), text(4, 1));
    EXPECT_EQ(refused(fixed, 3, 2), text(3, 2));
    EXPECT_EQ(fixed, Eigen::Vector3d(1.0, 2.0, 3.0));
}

} /* End of namespace ctrex::test::utils */
