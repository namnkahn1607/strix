#pragma once

#include <sys/mman.h>

#include <cerrno>
#include <cstddef>
#include <system_error>

#include "check.h"

namespace strix::base {

// Allocates an anonymous private RW mapping region that's aligned to system
// page size (typically 4 KiB on Linux x86-64).
// Caller owns the lifetime, and must pair with `Dealloc` using the same `bytes`.
[[nodiscard]] inline std::byte* Alloc(std::size_t bytes) {
    STRIX_CHECK(bytes != 0, "bytes must be positive");

    constexpr int flags = MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE;
    void*         ptr   = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (ptr == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap failed");
    }
    return static_cast<std::byte*>(ptr);
}

// Deallocates a memory region previously allocated via `Alloc`.
// Passing `(nullptr, 0)` is a no-op; any other mismatched null/zero pair aborts.
inline void Dealloc(std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr && bytes == 0) return;
    STRIX_CHECK(ptr != nullptr && bytes != 0, "invalid ptr/size pair (ptr=%p, bytes=%zu)",
                static_cast<const void*>(ptr), bytes);

    const int rc = ::munmap(ptr, bytes);
    STRIX_PCHECK(rc == 0, "munmap failed (ptr=%p, bytes=%zu)", static_cast<const void*>(ptr),
                 bytes);
}

}  // namespace strix::base
