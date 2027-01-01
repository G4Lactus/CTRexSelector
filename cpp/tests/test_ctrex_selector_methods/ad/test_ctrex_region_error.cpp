// The error of a parallel region: the first exception is recorded as its kind and its text inside the region
// and thrown again behind it as a fresh exception of the same standard class.

#include <gtest/gtest.h>

#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_region_error.hpp>

namespace ctrex::test::ctrex_selector_methods::ad::ctrex_region_error {

namespace {

using ctrex::ctrex_selector_methods::ad::utils::region_error::RegionError;

/** @brief Throws @p thrown in every iteration of a parallel loop and records the first one. */
template <typename Thrown>
void raise_in_region(RegionError& error, const Thrown& thrown, int iterations = 8) {
    #pragma omp parallel for num_threads(2)
    for (int k = 0; k < iterations; ++k) {
        if (error.raised()) { continue; }
        try {
            throw thrown;
        } catch (...) {
            error.capture();
        }
    }
}

/** @brief Expects that Thrown crosses the region as the class Expected with its text. */
template <typename Thrown, typename Expected>
void expect_kind_and_text(const std::string& text) {
    RegionError error;
    raise_in_region(error, Thrown(text));
    ASSERT_TRUE(error.raised());
    try {
        error.rethrow();
        FAIL() << "rethrow() returned";
    } catch (const Expected& e) {
        EXPECT_EQ(std::string(e.what()), text);
    } catch (...) {
        FAIL() << "another class than expected";
    }
}

/** @brief An exception class outside the standard hierarchy of the library. */
struct Foreign : std::exception {
    const char* what() const noexcept override { return "foreign text"; }
};

}  // namespace

/** @brief Without an error the record stays empty and rethrow() returns. */
TEST(RegionError, NoErrorNoThrow) {
    RegionError error;
    EXPECT_FALSE(error.raised());
    EXPECT_NO_THROW(error.rethrow());
}

/** @brief Every standard class the library throws keeps its identity and its text. */
TEST(RegionError, StandardClassesKeepKindAndText) {
    expect_kind_and_text<std::invalid_argument, std::invalid_argument>("invalid argument text");
    expect_kind_and_text<std::domain_error, std::domain_error>("domain error text");
    expect_kind_and_text<std::length_error, std::length_error>("length error text");
    expect_kind_and_text<std::out_of_range, std::out_of_range>("out of range text");
    expect_kind_and_text<std::logic_error, std::logic_error>("logic error text");
    expect_kind_and_text<std::range_error, std::range_error>("range error text");
    expect_kind_and_text<std::overflow_error, std::overflow_error>("overflow error text");
    expect_kind_and_text<std::underflow_error, std::underflow_error>("underflow error text");
    expect_kind_and_text<std::runtime_error, std::runtime_error>("runtime error text");
}

/** @brief A derived class must not be caught as one of its bases of another branch. */
TEST(RegionError, InvalidArgumentIsNoRuntimeError) {
    RegionError error;
    raise_in_region(error, std::invalid_argument("bad input"));
    EXPECT_THROW(error.rethrow(), std::logic_error);
    try {
        error.rethrow();
    } catch (const std::runtime_error&) {
        FAIL() << "invalid_argument arrived as runtime_error";
    } catch (const std::exception&) {
        SUCCEED();
    }
}

/** @brief Memory exhaustion arrives as std::bad_alloc. */
TEST(RegionError, BadAllocStaysBadAlloc) {
    RegionError error;
    raise_in_region(error, std::bad_alloc());
    EXPECT_THROW(error.rethrow(), std::bad_alloc);
}

/** @brief Another exception class arrives as std::runtime_error with its text. */
TEST(RegionError, OtherClassBecomesRuntimeErrorWithText) {
    RegionError error;
    raise_in_region(error, Foreign());
    try {
        error.rethrow();
        FAIL() << "rethrow() returned";
    } catch (const std::runtime_error& e) {
        EXPECT_EQ(std::string(e.what()), "foreign text");
    }
}

/** @brief An object that is no std::exception arrives as std::runtime_error. */
TEST(RegionError, NonStandardObjectBecomesRuntimeError) {
    RegionError error;
    raise_in_region(error, 42);
    try {
        error.rethrow();
        FAIL() << "rethrow() returned";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("unknown error"), std::string::npos) << e.what();
    }
}

/** @brief The first recorded error wins, later ones do not replace it. */
TEST(RegionError, FirstErrorWins) {
    RegionError error;
    try { throw std::invalid_argument("first"); } catch (...) { error.capture(); }
    try { throw std::runtime_error("second"); } catch (...) { error.capture(); }
    try {
        error.rethrow();
        FAIL() << "rethrow() returned";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()), "first");
    }
}

/** @brief rethrow() can be called again and throws the same error. */
TEST(RegionError, RethrowIsRepeatable) {
    RegionError error;
    try { throw std::out_of_range("index"); } catch (...) { error.capture(); }
    EXPECT_THROW(error.rethrow(), std::out_of_range);
    EXPECT_THROW(error.rethrow(), std::out_of_range);
}

}  // namespace ctrex::test::ctrex_selector_methods::ad::ctrex_region_error
