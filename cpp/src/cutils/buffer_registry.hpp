// =================================================================================
// buffer_registry.hpp
// =================================================================================
#ifndef CUTILS_BUFFER_REGISTRY_HPP
#define CUTILS_BUFFER_REGISTRY_HPP
// =================================================================================
/**
 * @file buffer_registry.hpp
 *
 * @brief Process-wide registry of the data buffers that a live writer holds preprocessed in place. Port of
 * the reference's utils/buffer_registry.hpp.
 */
// =================================================================================

#include <cstddef>
#include <string>

// =================================================================================

/**
 * @brief A writer transforms a buffer of the caller in place and gives it back later. A second in-place
 * transformation of the same bytes is not idempotent: it moves the data by rounding. A writer therefore
 * claims the bytes of a buffer for as long as it holds them, and a second claim on any of them throws.
 * A claim is an address range, so two views that share memory meet each other. Readers never claim.
 */
namespace ctrex::cutils::buffer_registry {

// =================================================================================

/** @brief Returns whether a live writer holds any byte of [ptr, ptr + bytes). False for a null pointer or
 *  zero bytes. */
[[nodiscard]] bool is_claimed(const void* ptr, std::size_t bytes);

/** @brief Returns whether a live writer holds the byte at ptr. */
[[nodiscard]] inline bool is_claimed(const void* ptr) { return is_claimed(ptr, 1); }

/**
 * @brief Claims the bytes [ptr, ptr + bytes) for a writer. A null pointer or zero bytes claim nothing.
 *
 * @throws std::logic_error with @p message if a live writer holds any of the bytes.
 */
void claim_or_throw(const void* ptr, std::size_t bytes, const std::string& message);

/** @brief Releases the claim that starts at ptr. Does nothing for a null pointer or one without a claim. */
void release(const void* ptr) noexcept;

// =================================================================================

/**
 * @brief Claim on one buffer that lives as long as its owner: it claims at construction and releases at
 * destruction or at release(). Movable, so the claim travels with a moved owner, and not copyable.
 */
class BufferClaim {
public:
    /** @brief Constructs an object that holds no claim. */
    BufferClaim() = default;

    /** @brief Claims [ptr, ptr + bytes), see claim_or_throw(). */
    BufferClaim(const void* ptr, std::size_t bytes, const std::string& message) {
        claim_or_throw(ptr, bytes, message);
        if (bytes > 0) { ptr_ = ptr; }
    }

    ~BufferClaim() { release(); }

    BufferClaim(BufferClaim&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }

    BufferClaim& operator=(BufferClaim&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    BufferClaim(const BufferClaim&) = delete;
    BufferClaim& operator=(const BufferClaim&) = delete;

    /** @brief Releases the claim. A second call does nothing. */
    void release() noexcept {
        if (ptr_ != nullptr) {
            buffer_registry::release(ptr_);
            ptr_ = nullptr;
        }
    }

    /** @brief Returns whether this object holds a claim. */
    [[nodiscard]] bool active() const noexcept { return ptr_ != nullptr; }

private:
    /** @brief The start of the claimed range, null without a claim. */
    const void* ptr_ = nullptr;
};

// =================================================================================
} /* End of namespace ctrex::cutils::buffer_registry */

#endif /* End of CUTILS_BUFFER_REGISTRY_HPP */
