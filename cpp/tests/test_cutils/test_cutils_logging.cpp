// The logger: progress lines and warnings, the switch and the collector of the warnings, the receiver of a
// binding, the classic locale, and lines that stay whole when several threads write at once.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cutils/logging/logger.hpp>

namespace lg = ctrex::cutils::logging;

namespace ctrex::test::utils {

TEST(LoggingTest, InfoWritesToStdout) {
    testing::internal::CaptureStdout();
    CTREX_INFO("hello info " << 42);
    EXPECT_EQ(testing::internal::GetCapturedStdout(), "hello info 42\n");
}

TEST(LoggingTest, WarnWritesToStderr) {
    testing::internal::CaptureStderr();
    CTREX_WARN("careful: " << 3.14);
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "careful: 3.14\n");
}

/** @brief The switch stops the print for a scope and gives the former state back. */
TEST(LoggingTest, TheSwitchStopsThePrint) {
    ASSERT_TRUE(lg::warnings_enabled());
    testing::internal::CaptureStderr();
    {
        const lg::ScopedWarningsOff quiet(true);
        EXPECT_FALSE(lg::warnings_enabled());
        CTREX_WARN("silent");
    }
    {
        const lg::ScopedWarningsOff not_asked(false);
        CTREX_WARN("heard");
    }
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "heard\n");
    EXPECT_TRUE(lg::warnings_enabled());
}

/** @brief Inside a collecting scope CTREX_WARN prints nothing, and take() gives each text once in the order
 *  of its first occurrence, with the count of a repeated text. Afterwards the buffer is empty. */
TEST(LoggingTest, CollectorCountsRepeatedWarnings) {
    testing::internal::CaptureStderr();
    std::vector<std::string> taken;
    {
        lg::ScopedWarningCollector collector;
        CTREX_WARN("first " << 1);
        CTREX_WARN("second");
        CTREX_WARN("first " << 1);
        CTREX_WARN("first " << 1);
        taken = collector.take();
        EXPECT_TRUE(collector.take().empty());
    }
    const std::string printed = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(printed.empty()) << printed;
    EXPECT_EQ(taken, (std::vector<std::string>{"first 1 (3 times)", "second"}));
    EXPECT_FALSE(lg::collecting_warnings());
}

/** @brief An inner scope takes nothing, the outer one takes the warnings of both. */
TEST(LoggingTest, OnlyTheOutermostCollectorTakes) {
    lg::ScopedWarningCollector outer;
    CTREX_WARN("outer");
    {
        lg::ScopedWarningCollector inner;
        CTREX_WARN("inner");
        EXPECT_TRUE(inner.take().empty());
    }
    EXPECT_EQ(outer.take(), (std::vector<std::string>{"outer", "inner"}));
}

/** @brief Switched-off warnings stay off inside a collecting scope. */
TEST(LoggingTest, CollectorKeepsSwitchedOffWarningsOff) {
    lg::ScopedWarningCollector collector;
    {
        const lg::ScopedWarningsOff quiet(true);
        CTREX_WARN("silent");
    }
    CTREX_WARN("heard");
    EXPECT_EQ(collector.take(), (std::vector<std::string>{"heard"}));
}

/** @brief The end of the outermost scope prints the warnings that nobody took, each distinct text once with its
 *  count. What was taken is not printed again, and the next scope starts empty. */
TEST(LoggingTest, TheEndOfTheOutermostCollectorPrintsWhatNobodyTook) {
    testing::internal::CaptureStderr();
    {
        lg::ScopedWarningCollector outer;
        CTREX_WARN("taken");
        EXPECT_EQ(outer.take(), (std::vector<std::string>{"taken"}));
        CTREX_WARN("left " << 1);
        {
            const lg::ScopedWarningCollector inner;
            CTREX_WARN("left " << 1);
            CTREX_WARN("inner");
        }
        CTREX_WARN("last");
        std::cerr << "end of the scope\n";  // the inner scope printed nothing
    }
    {
        lg::ScopedWarningCollector next;
        EXPECT_TRUE(next.take().empty()) << "a warning reached the next scope";
    }
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "end of the scope\nleft 1 (2 times)\ninner\nlast\n");
}

/** @brief A scope that an exception ends prints its warnings and lets the exception pass. */
TEST(LoggingTest, ACollectorThatAnExceptionEndsPrintsItsWarnings) {
    testing::internal::CaptureStderr();
    std::string caught;
    try {
        const lg::ScopedWarningCollector collector;
        CTREX_WARN("before the exception");
        throw std::runtime_error("the exception of the call");
    } catch (const std::runtime_error& e) {
        caught = e.what();
    }
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "before the exception\n");
    EXPECT_EQ(caught, "the exception of the call");
    EXPECT_FALSE(lg::collecting_warnings());
}

/** @brief The end of a scope prints nothing that was switched off: no warning that was given while the stream was
 *  off, and none at all when the stream is off at the end. The next scope starts empty in both cases. */
TEST(LoggingTest, TheEndOfACollectorKeepsSwitchedOffWarningsOff) {
    testing::internal::CaptureStderr();
    {
        const lg::ScopedWarningCollector collector;
        const lg::ScopedWarningsOff quiet(true);
        CTREX_WARN("given while off");
    }
    {
        const lg::ScopedWarningsOff restores_the_switch(true);
        lg::set_warnings_enabled(true);
        const lg::ScopedWarningCollector collector;
        CTREX_WARN("off at the end");
        lg::set_warnings_enabled(false);
    }
    EXPECT_TRUE(lg::warnings_enabled());
    lg::ScopedWarningCollector next;
    EXPECT_TRUE(next.take().empty());
    const std::string printed = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(printed.empty()) << printed;
}

/** @brief Warnings of the threads of a parallel region are collected under the lock, and every one is counted. */
TEST(LoggingTest, CollectorTakesTheWarningsOfAParallelRegion) {
    lg::ScopedWarningCollector collector;
    constexpr int iterations = 400;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(4)
#endif
    for (int i = 0; i < iterations; ++i) {
        CTREX_WARN((i % 2 == 0 ? "even" : "odd"));
    }
    // The order is that of the first occurrence, which the threads decide
    std::vector<std::string> taken = collector.take();
    std::sort(taken.begin(), taken.end());
    EXPECT_EQ(taken, (std::vector<std::string>{"even (200 times)", "odd (200 times)"}));
}

/** @brief Without a collector every warning of a parallel region reaches std::cerr whole: the text and its
 *  line end are one write under the lock. */
TEST(LoggingTest, AWarningOfAParallelRegionIsWrittenWhole) {
    testing::internal::CaptureStderr();
    constexpr int n = 2000;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(8) schedule(static, 1)
#endif
    for (int i = 0; i < n; ++i) {
        CTREX_WARN("CTLARS: variable " << i << " (0-based) is collinear with the active set and was refused.");
    }
    std::istringstream in(testing::internal::GetCapturedStderr());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) { lines.push_back(line); }
    ASSERT_EQ(lines.size(), static_cast<std::size_t>(n)) << "a line holds two warnings, or one is missing";
    std::sort(lines.begin(), lines.end());
    std::vector<std::string> expected;
    for (int i = 0; i < n; ++i) {
        expected.push_back("CTLARS: variable " + std::to_string(i) +
                           " (0-based) is collinear with the active set and was refused.");
    }
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(lines, expected);
}

namespace {

/** @brief A receiver of the tests: it keeps each line and the thread that wrote it. */
struct Received {
    std::mutex mutex;
    std::vector<std::string> lines;
    std::vector<std::thread::id> threads;
};

Received& received() {
    static Received r;
    return r;
}

void keep_line(const std::string& line) {
    const std::lock_guard<std::mutex> lock(received().mutex);
    received().lines.push_back(line);
    received().threads.push_back(std::this_thread::get_id());
}

/** @brief Installs keep_line() for a scope and gives std::cout back at its end. */
struct ReceiverScope {
    ReceiverScope() {
        received().lines.clear();
        received().threads.clear();
        lg::InfoChannel::instance().set_receiver(&keep_line);
    }
    ~ReceiverScope() {
        lg::flush_info();
        lg::InfoChannel::instance().set_receiver(nullptr);
    }
};

/** @brief A number format that differs from the classic one: 1.234.567 and 0,5. */
struct OtherNumbers : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

/** @brief Sets a global locale for a scope and gives the former one back. */
struct GlobalLocaleScope {
    explicit GlobalLocaleScope(const std::locale& locale) : previous(std::locale::global(locale)) {}
    ~GlobalLocaleScope() { std::locale::global(previous); }
    std::locale previous;
};

}  // namespace

/** @brief A line formats in a stream of its own: std::fixed stays in the line, and the stream of the program
 *  keeps its format. */
TEST(LoggingTest, AnInfoLineKeepsItsFormatToItself) {
    testing::internal::CaptureStdout();
    CTREX_INFO("Est. FDR: " << std::fixed << std::setprecision(4) << 0.5);
    std::cout << 0.25 << '\n';
    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_EQ(output, "Est. FDR: 0.5000\n0.25\n");
}

/** @brief A progress line and a warning format their numbers in the classic locale, also when the program
 *  set another global locale. */
TEST(LoggingTest, InfoAndWarningKeepTheClassicLocale) {
    const GlobalLocaleScope scope(std::locale(std::locale::classic(), new OtherNumbers));
    std::ostringstream of_the_program;
    of_the_program << 1234567 << " " << 0.5;
    ASSERT_EQ(of_the_program.str(), "1.234.567 0,5") << "the global locale of the test is not in effect";

    testing::internal::CaptureStdout();
    CTREX_INFO("dummies = " << 1234567 << ", FDP = " << 0.5);
    EXPECT_EQ(testing::internal::GetCapturedStdout(), "dummies = 1234567, FDP = 0.5\n");

    lg::ScopedWarningCollector collector;
    CTREX_WARN("dummies = " << 1234567 << ", FDP = " << 0.5);
    EXPECT_EQ(collector.take(), (std::vector<std::string>{"dummies = 1234567, FDP = 0.5"}));
}

/** @brief With a receiver, the lines of the calling thread go out at once, and the lines from inside a
 *  parallel region wait for the calling thread, which writes them before its next line or at flush_info(),
 *  each one whole. The line of the calling thread inside the region waits as well. */
TEST(LoggingTest, TheLinesOfWorkerThreadsWaitForTheCallingThread) {
    ReceiverScope scope;
    const std::thread::id calling = std::this_thread::get_id();
    CTREX_INFO("first");
    ASSERT_EQ(received().lines, (std::vector<std::string>{"first"}));
    constexpr int n = 200;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(2) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        CTREX_INFO("worker line " << i);
    }
#ifdef _OPENMP
    EXPECT_EQ(received().lines.size(), 1u) << "the lines of the parallel region wait";
#endif
    CTREX_INFO("last");
    ASSERT_EQ(received().lines.size(), static_cast<std::size_t>(n + 2));
    EXPECT_EQ(received().lines.back(), "last");
    for (int i = 0; i < n; ++i) {
        EXPECT_NE(std::find(received().lines.begin(), received().lines.end(), "worker line " + std::to_string(i)),
                  received().lines.end()) << i;
    }
    for (const std::thread::id id : received().threads) { EXPECT_EQ(id, calling); }
}

/** @brief A binding writes the waiting lines at the end of its call with flush_info(). */
TEST(LoggingTest, FlushInfoWritesTheWaitingLines) {
    ReceiverScope scope;
#ifdef _OPENMP
    #pragma omp parallel num_threads(2)
    {
        CTREX_INFO("from a worker");
    }
#else
    CTREX_INFO("from a worker");
    CTREX_INFO("from a worker");
#endif
    lg::flush_info();
    EXPECT_EQ(received().lines, (std::vector<std::string>{"from a worker", "from a worker"}));
}

/** @brief Without a receiver every line goes to std::cout at once and whole, also from a parallel region. */
TEST(LoggingTest, WithoutAReceiverEveryLineIsWrittenWhole) {
    testing::internal::CaptureStdout();
    constexpr int n = 100;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(2) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        CTREX_INFO("line " << i);
    }
    std::istringstream in(testing::internal::GetCapturedStdout());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) { lines.push_back(line); }
    ASSERT_EQ(lines.size(), static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        EXPECT_NE(std::find(lines.begin(), lines.end(), "line " + std::to_string(i)), lines.end()) << i;
    }
}

}  // namespace ctrex::test::utils
