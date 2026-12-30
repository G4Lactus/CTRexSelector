#include <gtest/gtest.h>

namespace ctrex::test::utils {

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
