#include <gtest/gtest.h>

#include <iostream>
#include <sstream>

#include <ctrex_utils/logging/logger.hpp>

namespace ctrex::test::utils {

TEST(LoggingTest, InfoWritesToStdout) {
    std::stringstream captured;
    std::streambuf* old_buf = std::cout.rdbuf(captured.rdbuf());
    CTREX_INFO("hello info " << 42);
    std::cout.rdbuf(old_buf);
    EXPECT_EQ(captured.str(), "hello info 42\n");
}

TEST(LoggingTest, WarnWritesToStderr) {
    std::stringstream captured;
    std::streambuf* old_buf = std::cerr.rdbuf(captured.rdbuf());
    CTREX_WARN("careful: " << 3.14);
    std::cerr.rdbuf(old_buf);
    EXPECT_EQ(captured.str(), "careful: 3.14\n");
}

} /* End of namespace ctrex::test::utils */
