#include "sync/free_list.h"

#include "base/check.h"

namespace strix::sync {

FreeList::FreeList(std::uint32_t capacity) {
    STRIX_CHECK(capacity != 0, "capacity must be positive");
    head_.store({.head_id = 0, .tag = 0}, std::memory_order_relaxed);
    next_ = std::make_unique_for_overwrite<std::uint32_t[]>(capacity);
    for (std::uint32_t i = 0; i < capacity - 1; ++i) {
        next_[i] = i + 1;
    }
    next_[capacity - 1] = kEmpty;
}

void FreeList::Push(std::uint32_t id) noexcept {
    TaggedHead old_head = head_.load(std::memory_order_relaxed);
    TaggedHead new_head;
    do {
        next_[id] = old_head.head_id;
        new_head  = {.head_id = id, .tag = old_head.tag + 1};
    } while (!head_.compare_exchange_weak(old_head, new_head, std::memory_order_release,
                                          std::memory_order_relaxed));
}

std::uint32_t FreeList::Pop() noexcept {
    TaggedHead old_head = head_.load(std::memory_order_acquire);
    while (true) {
        if (old_head.head_id == kEmpty) return kEmpty;
        const TaggedHead new_head{.head_id = next_[old_head.head_id], .tag = old_head.tag + 1};
        if (head_.compare_exchange_weak(old_head, new_head, std::memory_order_acquire,
                                        std::memory_order_acquire)) {
            return old_head.head_id;
        }
    }
}

}  // namespace strix::sync
