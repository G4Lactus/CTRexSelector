// The registry of buffers that a live writer holds (cutils/buffer_registry.hpp): a claim is an address range,
// a second claim on any byte of it throws, and a claim lives as long as its owner.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <cutils/buffer_registry.hpp>

namespace bufreg = ctrex::cutils::buffer_registry;

namespace ctrex::test::utils {

/** @brief Claim, a second claim that throws its text, release, and the claim that lives with its owner and
 *  travels with a move. Test of the reference. */
TEST(BufferRegistry, ClaimReleaseAndRaii) {
    double value = 0.0;
    const void* ptr = &value;
    const std::size_t bytes = sizeof(value);

    EXPECT_FALSE(bufreg::is_claimed(ptr));
    bufreg::claim_or_throw(ptr, bytes, "first");
    EXPECT_TRUE(bufreg::is_claimed(ptr));
    try {
        bufreg::claim_or_throw(ptr, bytes, "second");
        ADD_FAILURE() << "a claimed range was claimed again";
    } catch (const std::logic_error& e) {
        EXPECT_EQ(std::string(e.what()), "second");
    }
    bufreg::release(ptr);
    EXPECT_FALSE(bufreg::is_claimed(ptr));

    // A null pointer is never claimed and never throws
    EXPECT_NO_THROW(bufreg::claim_or_throw(nullptr, bytes, "null"));
    EXPECT_FALSE(bufreg::is_claimed(nullptr));
    EXPECT_NO_THROW(bufreg::release(nullptr));

    {
        bufreg::BufferClaim claim(ptr, bytes, "owner");
        EXPECT_TRUE(claim.active());
        EXPECT_TRUE(bufreg::is_claimed(ptr));

        // The claim travels with a move, and the object that was moved from holds nothing
        bufreg::BufferClaim moved(std::move(claim));
        EXPECT_FALSE(claim.active());
        EXPECT_TRUE(moved.active());
        EXPECT_TRUE(bufreg::is_claimed(ptr));

        moved.release();
        EXPECT_FALSE(moved.active());
        EXPECT_FALSE(bufreg::is_claimed(ptr));
        moved.release();  // a second release does nothing
    }
    EXPECT_FALSE(bufreg::is_claimed(ptr));

    {
        const bufreg::BufferClaim scoped(ptr, bytes, "scoped");
        EXPECT_TRUE(bufreg::is_claimed(ptr));
    }
    EXPECT_FALSE(bufreg::is_claimed(ptr));  // released by the destructor

    // A move assignment releases the claim of the target and hands over the one of the source
    double other = 0.0;
    bufreg::BufferClaim target(ptr, bytes, "target");
    bufreg::BufferClaim source(&other, sizeof(other), "source");
    target = std::move(source);
    EXPECT_FALSE(bufreg::is_claimed(ptr));
    EXPECT_TRUE(bufreg::is_claimed(&other));
    target.release();
    EXPECT_FALSE(bufreg::is_claimed(&other));
}

/** @brief A claim is an address range: a range that shares a byte with a claimed one is refused, a range
 *  beside it is not, and zero bytes claim nothing. */
TEST(BufferRegistry, OverlappingRangesMeetAndAdjacentOnesDoNot) {
    std::array<double, 30> buffer{};
    const double* base = buffer.data();
    const std::size_t one = sizeof(double);

    const bufreg::BufferClaim middle(base + 10, 10 * one, "middle");  // entries 10 to 19
    EXPECT_TRUE(bufreg::is_claimed(base + 10, 10 * one));   // the same range
    EXPECT_TRUE(bufreg::is_claimed(base + 5, 6 * one));     // ends on the first claimed entry
    EXPECT_TRUE(bufreg::is_claimed(base + 19, 5 * one));    // starts on the last claimed entry
    EXPECT_TRUE(bufreg::is_claimed(base + 12, 2 * one));    // inside
    EXPECT_TRUE(bufreg::is_claimed(base, 30 * one));        // around
    EXPECT_FALSE(bufreg::is_claimed(base, 10 * one));       // ends where the claim starts
    EXPECT_FALSE(bufreg::is_claimed(base + 20, 10 * one));  // starts where the claim ends
    EXPECT_THROW(bufreg::claim_or_throw(base + 15, 10 * one, "overlap"), std::logic_error);
    EXPECT_FALSE(bufreg::is_claimed(base + 20, 5 * one));   // the refused claim left nothing behind

    // The neighbours on both sides are claimed without a collision
    const bufreg::BufferClaim left(base, 10 * one, "left");
    const bufreg::BufferClaim right(base + 20, 10 * one, "right");
    EXPECT_TRUE(left.active());
    EXPECT_TRUE(right.active());

    // Zero bytes claim nothing, also inside a claimed range
    EXPECT_NO_THROW(bufreg::claim_or_throw(base + 12, 0, "zero bytes"));
    const bufreg::BufferClaim nothing(base + 12, 0, "zero bytes");
    EXPECT_FALSE(nothing.active());
    EXPECT_FALSE(bufreg::is_claimed(base + 12, 0));
}

} /* End of namespace ctrex::test::utils */
