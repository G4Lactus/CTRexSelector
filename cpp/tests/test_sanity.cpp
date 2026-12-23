#include <gtest/gtest.h>

#include <cutils/version.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::cutils::types;

// Sanity check - project independent
TEST(SanityCheck, BasicMath) {
    EXPECT_EQ(2 + 2, 4);
    EXPECT_TRUE(1 < 2);
}

// Library links and reports a version
TEST(SanityCheck, Version) {
    EXPECT_FALSE(ctrex::cutils::version().empty());
}

// Complex type aliases and signum behave as expected
TEST(SanityCheck, ComplexTypes) {
    const ct::Scalar z(3.0, 4.0);
    EXPECT_DOUBLE_EQ(std::abs(z), 5.0);

    const ct::Scalar s = ct::complex_signum(z);
    EXPECT_NEAR(std::abs(s), 1.0, 10 * ct::epsilon);
    EXPECT_NEAR(s.real(), 0.6, 10 * ct::epsilon);
    EXPECT_NEAR(s.imag(), 0.8, 10 * ct::epsilon);

    // Zero maps to zero (not NaN)
    const ct::Scalar s0 = ct::complex_signum(ct::Scalar(0.0, 0.0));
    EXPECT_EQ(s0, ct::Scalar(0.0, 0.0));

    // Hermitian inner product convention: <p, q> = p^H q
    ct::VectorXcd p(2), q(2);
    p << ct::Scalar(1.0, 1.0), ct::Scalar(0.0, -2.0);
    q << ct::Scalar(2.0, 0.0), ct::Scalar(1.0, 1.0);
    const ct::Scalar ip = p.dot(q);  // Eigen's dot() conjugates the left factor
    EXPECT_NEAR(ip.real(), 0.0, 10 * ct::epsilon);   // (1-1i)*2 + (0+2i)*(1+1i) = 2-2i + 2i-2 = 0
    EXPECT_NEAR(ip.imag(), 0.0, 10 * ct::epsilon);
}
