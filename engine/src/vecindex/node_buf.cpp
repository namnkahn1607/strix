#include "node_buf.h"

#include "base/check.h"

namespace strix::vecindex {

NodeBuf::NodeBuf(std::uint32_t capacity) : capacity{capacity} {
    STRIX_CHECK((capacity > 0) && ((capacity & (capacity - 1)) == 0),
                "capacity must be a power of 2");

    slots_ = std::make_unique_for_overwrite<std::atomic<std::uint32_t>[]>(capacity);
    for (std::uint32_t i = 0; i < capacity; ++i) {
        slots_[i].store(kEmpty, std::memory_order_relaxed);
    }
}

bool NodeBuf::TryEnqueue(std::uint32_t nid) noexcept {
    auto curr_push = push_head_.load(std::memory_order_relaxed);
    while (true) {
        if (curr_push - pop_tail_.load(std::memory_order_relaxed) >= capacity) return false;
        if (push_head_.compare_exchange_weak(curr_push, curr_push + 1, std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
            break;
        }
        // CAS failure means another producer won the race.
        // Loop rechecks capacity and retries.
    }

    const auto ring_pos = curr_push & (capacity - 1);
    slots_[ring_pos].store(nid, std::memory_order_release);
    return true;
}

std::uint32_t NodeBuf::TryDequeue() noexcept {
    const auto curr_pop = pop_tail_.load(std::memory_order_relaxed);
    if (curr_pop == push_head_.load(std::memory_order_relaxed)) return kEmpty;

    const auto ring_pos = curr_pop & (capacity - 1);
    const auto nid      = slots_[ring_pos].load(std::memory_order_acquire);
    slots_[ring_pos].store(kEmpty, std::memory_order_relaxed);

    // Only one consumer: a direct store is sufficient.
    pop_tail_.store(curr_pop + 1, std::memory_order_relaxed);
    return nid;
}

}  // namespace strix::vecindex
