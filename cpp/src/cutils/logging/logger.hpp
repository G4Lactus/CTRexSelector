//===================================================================================
/**
 * @brief Progress lines and warnings of the library: the macros CTREX_INFO and CTREX_WARN, a switch and a
 *        collector for the warnings, and a receiver for the progress lines that a binding installs.
 *        Ported from the logger of the real-valued reference, without its branch for an R build.
 */
//===================================================================================
#ifndef CUTILS_LOGGING_LOGGER_HPP
#define CUTILS_LOGGING_LOGGER_HPP
// ===================================================================================

#include <atomic>
#include <cstddef>
#include <iostream> // IWYU pragma: keep (std::cout and std::cerr of the two macros)
#include <locale> // IWYU pragma: keep (the classic locale of the two macros)
#include <mutex>
#include <sstream> // IWYU pragma: keep (CTREX_INFO, CTREX_WARN)
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _OPENMP
    #include <omp.h>
#endif

namespace ctrex::cutils::logging {

/** @brief Returns the process-wide switch of the warning stream (default: on). */
inline std::atomic<bool>& warnings_enabled_flag() noexcept {
    static std::atomic<bool> enabled{true};
    return enabled;
}

/** @brief Returns whether CTREX_WARN prints or collects at present. */
inline bool warnings_enabled() noexcept {
    return warnings_enabled_flag().load(std::memory_order_relaxed);
}

/** @brief Switches the warning stream on or off. A solver records its warnings in either case. */
inline void set_warnings_enabled(bool enabled) noexcept {
    warnings_enabled_flag().store(enabled, std::memory_order_relaxed);
}

/**
 * @brief Switches the warning stream off for a scope, when asked to, and restores the former state at
 *        the end of the scope or at restore(). It is meant for a caller that gives the warning itself, so
 *        that no message appears twice.
 */
class ScopedWarningsOff {
public:
    /** @brief Switches the stream off when @p off is true. */
    explicit ScopedWarningsOff(bool off) noexcept : previous_(warnings_enabled()), active_(off) {
        if (active_) { set_warnings_enabled(false); }
    }

    /** @brief Restores the former state before the end of the scope. */
    void restore() noexcept {
        if (active_) { set_warnings_enabled(previous_); }
        active_ = false;
    }

    ~ScopedWarningsOff() { restore(); }

    ScopedWarningsOff(const ScopedWarningsOff&) = delete;
    ScopedWarningsOff& operator=(const ScopedWarningsOff&) = delete;

private:
    bool previous_;
    bool active_;
};

/**
 * @brief The warnings of CTREX_WARN while a scope collects them: each distinct text once, in the order of
 *        its first occurrence, with the number of its occurrences. Worker threads of a parallel region
 *        append under a lock, and two threads of a host language share the buffer.
 */
class WarningBuffer {
public:
    /** @brief Returns the buffer of the process. */
    static WarningBuffer& instance() {
        static WarningBuffer buffer;
        return buffer;
    }

    /** @brief Appends a text, or counts it once more if it is there already. */
    void push(const std::string& text) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto it = index_.find(text);
        if (it != index_.end()) {
            ++entries_[it->second].second;
        } else {
            index_.emplace(text, entries_.size());
            entries_.emplace_back(text, 1);
        }
    }

    /** @brief Returns the texts and empties the buffer. A text that occurred n > 1 times ends with
     *  " (n times)". */
    std::vector<std::string> take() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> out;
        out.reserve(entries_.size());
        for (const auto& [text, count] : entries_) {
            out.push_back(count == 1 ? text : text + " (" + std::to_string(count) + " times)");
        }
        entries_.clear();
        index_.clear();
        return out;
    }

    /** @brief Returns the number of scopes that collect at present. */
    std::atomic<int>& depth() noexcept { return depth_; }

private:
    WarningBuffer() = default;
    std::mutex mutex_;
    std::vector<std::pair<std::string, std::size_t>> entries_;
    std::unordered_map<std::string, std::size_t> index_;
    std::atomic<int> depth_{0};
};

/**
 * @brief Collects the warnings of CTREX_WARN for the time of a scope, for a caller that raises them
 *        itself after the call. Scopes nest, and only the outermost one takes the warnings. Its end, also by
 *        an exception, prints those that nobody took, so none is lost or reaches the next scope. Warnings
 *        stay off where ScopedWarningsOff or set_warnings_enabled() switched them off: a stream that is off
 *        at the end of the scope prints none.
 */
class ScopedWarningCollector {
public:
    ScopedWarningCollector() noexcept { WarningBuffer::instance().depth().fetch_add(1); }
    ~ScopedWarningCollector();

    ScopedWarningCollector(const ScopedWarningCollector&) = delete;
    ScopedWarningCollector& operator=(const ScopedWarningCollector&) = delete;

    /** @brief Returns the collected warnings if this is the outermost scope, else nothing. */
    std::vector<std::string> take() {
        if (WarningBuffer::instance().depth().load() != 1) { return {}; }
        return WarningBuffer::instance().take();
    }
};

/** @brief Returns whether a scope collects the warnings at present. */
inline bool collecting_warnings() noexcept {
    return WarningBuffer::instance().depth().load(std::memory_order_relaxed) > 0;
}

/** @brief Returns whether the caller runs inside a parallel region of OpenMP. */
inline bool in_parallel_region() noexcept {
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

/** @brief The progress lines of CTREX_INFO: the receiver that a binding can install, and the lines from inside
 *  a parallel region that wait for the calling thread. A binding writes in its own language, which a worker
 *  thread must not call, so such a line waits until the calling thread writes again or the binding ends its
 *  call with flush_info(). */
class InfoChannel {
public:
    /** @brief A receiver writes one line, without its line break. */
    using Receiver = void (*)(const std::string&);

    /** @brief Returns the channel of the process. */
    static InfoChannel& instance() {
        static InfoChannel channel;
        return channel;
    }

    /** @brief Installs the receiver of a binding. nullptr gives std::cout back. */
    void set_receiver(Receiver receiver) noexcept { receiver_.store(receiver); }

    /** @brief Returns the receiver of a binding, or nullptr. */
    Receiver receiver() const noexcept { return receiver_.load(); }

    /** @brief Keeps a line from inside a parallel region for the calling thread. */
    void hold(const std::string& line) {
        const std::lock_guard<std::mutex> lock(mutex_);
        held_.push_back(line);
    }

    /** @brief Returns the held lines, in their order, and empties the store. */
    std::vector<std::string> take() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> out;
        out.swap(held_);
        return out;
    }

    /** @brief Returns the lock of std::cout and std::cerr, so the lines of several threads stay whole. */
    std::mutex& stream_mutex() noexcept { return stream_mutex_; }

private:
    InfoChannel() = default;
    std::mutex mutex_;
    std::mutex stream_mutex_;
    std::vector<std::string> held_;
    std::atomic<Receiver> receiver_{nullptr};
};

/** @brief Writes one progress line now: to the receiver of a binding, or to std::cout with a flush. */
inline void write_info_line(const std::string& line) {
    if (const InfoChannel::Receiver receiver = InfoChannel::instance().receiver()) {
        receiver(line);
        return;
    }
    const std::lock_guard<std::mutex> lock(InfoChannel::instance().stream_mutex());
    std::cout << line + "\n" << std::flush;
}

/** @brief Returns whether a line from inside a parallel region waits for the calling thread: with a
 *  receiver. */
inline bool holds_worker_lines() noexcept { return InfoChannel::instance().receiver() != nullptr; }

/** @brief Writes the lines that wait, on the calling thread. A binding with a receiver calls it after each call. */
inline void flush_info() {
    for (const std::string& line : InfoChannel::instance().take()) { write_info_line(line); }
}

/** @brief Hands on a progress line of the library: written at once, or held inside a parallel region
 *  with a receiver (omp_in_parallel() holds for every thread of the region, the calling one included). */
inline void emit_info(const std::string& line) {
    if (in_parallel_region() && holds_worker_lines()) {
        InfoChannel::instance().hold(line);
        return;
    }
    flush_info();
    write_info_line(line);
}

/** @brief Prints a warning to std::cerr. The text and its line end are one write under the lock of the
 *  streams, so the warnings of the threads of a parallel region do not run into each other. */
inline void write_warning_line(const std::string& text) {
    const std::lock_guard<std::mutex> lock(InfoChannel::instance().stream_mutex());
    std::cerr << text + "\n";
}

/** @brief Hands a warning to the collecting scope, or prints it. */
inline void emit_warning(const std::string& text) {
    if (collecting_warnings()) {
        WarningBuffer::instance().push(text);
        return;
    }
    write_warning_line(text);
}

inline ScopedWarningCollector::~ScopedWarningCollector() {
    WarningBuffer& buffer = WarningBuffer::instance();
    if (buffer.depth().fetch_sub(1) != 1) { return; }
    // A destructor must not throw: a text that cannot be printed is given up
    try {
        for (const std::string& text : buffer.take()) {
            if (warnings_enabled()) { write_warning_line(text); }
        }
    } catch (...) {
    }
}

} // namespace ctrex::cutils::logging

/** @brief A progress line of the library, formatted in a stream of its own in the classic locale and handed
 *  to emit_info(). A manipulator such as std::fixed stays in the line, and a global locale of the program
 *  does not change the numbers. */
#define CTREX_INFO(msg) do { \
    std::ostringstream ctrex_info_stream_; \
    ctrex_info_stream_.imbue(std::locale::classic()); \
    ctrex_info_stream_ << msg; \
    ctrex::cutils::logging::emit_info(ctrex_info_stream_.str()); \
} while(0)

/** @brief A warning of the library: printed, or collected while a ScopedWarningCollector is open. Its text
 *  is formatted in the classic locale, as a progress line. */
#define CTREX_WARN(msg) do { \
    if (ctrex::cutils::logging::warnings_enabled()) { \
        std::ostringstream ctrex_warn_stream_; \
        ctrex_warn_stream_.imbue(std::locale::classic()); \
        ctrex_warn_stream_ << msg; \
        ctrex::cutils::logging::emit_warning(ctrex_warn_stream_.str()); \
    } \
} while(0)

//===================================================================================
#endif /* End of CUTILS_LOGGING_LOGGER_HPP */
