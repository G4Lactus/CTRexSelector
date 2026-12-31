// =================================================================================
// buffer_registry.cpp
// =================================================================================
/**
 * @file buffer_registry.cpp
 *
 * @brief Implementation of the registry of buffers that a live writer holds (see buffer_registry.hpp).
 */
// =================================================================================

#include <cutils/buffer_registry.hpp>

#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>

// =================================================================================

namespace ctrex::cutils::buffer_registry {

namespace {

/** @brief The claimed ranges, begin -> end (one past the last byte), and their lock. The ranges never
 *  overlap. Addresses are kept as integers, whose order is defined for unrelated buffers too. */
struct Registry {
    std::mutex mutex;
    std::map<std::uintptr_t, std::uintptr_t> ranges;
};

/** @brief Returns the registry of the process. It is never destroyed, so an object with static storage
 *  can still release its claim while the program ends. */
Registry& registry() {
    static Registry* const instance = new Registry();
    return *instance;
}

/** @brief Returns the address of a pointer as an integer. */
std::uintptr_t address_of(const void* ptr) noexcept { return reinterpret_cast<std::uintptr_t>(ptr); }

/** @brief Returns whether a claimed range meets [begin, end). The caller holds the lock. */
bool overlaps_locked(const Registry& reg, std::uintptr_t begin, std::uintptr_t end) {
    auto it = reg.ranges.lower_bound(end);  // the first range that starts at or after end
    if (it == reg.ranges.begin()) { return false; }
    --it;  // the last range that starts before end, the earlier ones end before it
    return it->second > begin;
}

} // namespace


bool is_claimed(const void* ptr, std::size_t bytes) {
    if (ptr == nullptr || bytes == 0) { return false; }
    const std::uintptr_t begin = address_of(ptr);
    Registry& reg = registry();
    const std::lock_guard<std::mutex> lock(reg.mutex);
    return overlaps_locked(reg, begin, begin + bytes);
}


void claim_or_throw(const void* ptr, std::size_t bytes, const std::string& message) {
    if (ptr == nullptr || bytes == 0) { return; }
    const std::uintptr_t begin = address_of(ptr);
    Registry& reg = registry();
    const std::lock_guard<std::mutex> lock(reg.mutex);
    if (overlaps_locked(reg, begin, begin + bytes)) { throw std::logic_error(message); }
    reg.ranges.emplace(begin, begin + bytes);
}


void release(const void* ptr) noexcept {
    if (ptr == nullptr) { return; }
    Registry& reg = registry();
    const std::lock_guard<std::mutex> lock(reg.mutex);
    reg.ranges.erase(address_of(ptr));
}

// =================================================================================
} /* End of namespace ctrex::cutils::buffer_registry */
