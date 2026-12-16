#pragma once

#include <atomic>
#include <cstdint>
#include <memory>

namespace strix::sync {

// Tagging disambiguates a cycle back to the old head value, avoiding ABA.
struct alignas(8) TaggedHead {
    std::uint32_t head_id;
    // Monotonic counter incrementing on every push/pop.
    std::uint32_t tag;
};

static_assert(sizeof(std::atomic<TaggedHead>) == 8);
static_assert(std::atomic<TaggedHead>::is_always_lock_free);

class FreeList {
public:
    static constexpr std::uint32_t kEmpty = 0xFFFF'FFFF;

    explicit FreeList(std::uint32_t capacity);

    FreeList(const FreeList&)            = delete;
    FreeList& operator=(const FreeList&) = delete;
    FreeList(FreeList&&)                 = delete;
    FreeList& operator=(FreeList&&)      = delete;

    void Push(std::uint32_t id) noexcept;

    std::uint32_t Pop() noexcept;

private:
    std::atomic<TaggedHead>          head_;
    std::unique_ptr<std::uint32_t[]> next_;
};

}  // namespace strix::sync
