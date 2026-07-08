#include <gtest/gtest.h>

#include <ctrex_utils/openmp/utils_openmp.hpp>

namespace omp_utils = ctrex::ctrex_utils::openmp;

namespace ctrex::test::utils {

TEST(OpenMPTest, ApiIsCallable) {
    EXPECT_GE(omp_utils::get_max_threads(), 1);
    EXPECT_TRUE(omp_utils::status_string() != nullptr);
    // Version is 0 without OpenMP, a date-encoded int with it
    if (omp_utils::is_available()) {
        EXPECT_GT(omp_utils::version(), 200000);
    } else {
        EXPECT_EQ(omp_utils::version(), 0);
    }
}

TEST(OpenMPTest, ParallelReductionIsCorrect) {
    constexpr int N = 10000;
    long long sum = 0;

    #pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < N; ++i) {
        sum += i;
    }

    EXPECT_EQ(sum, static_cast<long long>(N) * (N - 1) / 2);
}

} /* End of namespace ctrex::test::utils */
