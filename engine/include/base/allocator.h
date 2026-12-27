#pragma once

#include <sys/mman.h>

#include <cstddef>
#include <system_error>

#include "assert.h"

namespace strix {

// Allocates an anonymous private page-size aligned mapping region.
// Caller owns the lifetime, must pair with `DeallocPages` using same `bytes` param.
[[nodiscard]] inline std::byte* AllocPages(std::size_t bytes) {
    ASSERT(bytes != 0, "bytes must be positive");

    constexpr int flags = MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE;
    void*         ptr   = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (ptr == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap failed");
    }
    return static_cast<std::byte*>(ptr);
}

// Deallocates a memory region previously allocated using `AllocPages`.
// Passing `nullptr, 0` yields no-op; other mismatch `ptr, bytes` pairs abort.
inline void DeallocPages(std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr && bytes == 0) return;
    ASSERT(ptr != nullptr && bytes != 0, "invalid ptr/size pair (ptr=%p, bytes=%zu",
           static_cast<void*>(ptr), bytes);
    ASSERT(::munmap(ptr, bytes) == 0, "munmap failed (ptr=%p, bytes=%zu)",
           static_cast<const void*>(ptr), bytes);
}

}  // namespace strix
