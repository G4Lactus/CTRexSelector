#include <gtest/gtest.h>

#include <cutils/version.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

// The library reports the version of the CMake project
TEST(SanityCheck, Version) {
    EXPECT_EQ(ctrex::utils::library_version(), CTREX_TEST_PROJECT_VERSION);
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
}
