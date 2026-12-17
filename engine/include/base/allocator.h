#pragma once

#include <sys/mman.h>

#include <cerrno>
#include <cstddef>
#include <limits>
#include <span>
#include <system_error>
#include <type_traits>
#include <utility>

#include "check.h"

namespace strix {

// Allocates an anonymous private RW mapping region that's aligned to system
// page size (typically 4 KiB on Linux x86-64).
// Caller owns the lifetime, and must pair with `DeallocPages` using the same `bytes`.
[[nodiscard]] inline std::byte* AllocPages(std::size_t bytes) {
    STRIX_CHECK(bytes != 0, "bytes must be positive");

    constexpr int flags = MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE;
    void*         ptr   = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (ptr == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap failed");
    }
    return static_cast<std::byte*>(ptr);
}

// Deallocates a memory region previously allocated via `AllocPages`.
// Passing `(nullptr, 0)` is a no-op; any other mismatched null/zero pair aborts.
inline void DeallocPages(std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr && bytes == 0) return;
    STRIX_CHECK(ptr != nullptr && bytes != 0, "invalid ptr/size pair (ptr=%p, bytes=%zu)",
                static_cast<const void*>(ptr), bytes);

    const int rc = ::munmap(ptr, bytes);
    STRIX_PCHECK(rc == 0, "munmap failed (ptr=%p, bytes=%zu)", static_cast<const void*>(ptr),
                 bytes);
}

// Movable RAII owner for a page-backed array of trivial elements.
template <typename T>
class PageArray final {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                  "PageArray<T> requires trivially copyable and trivially destructible types");
    static_assert(alignof(T) <= 4096, "PageArray<T> alignment exceeds 4 KiB page size");

public:
    PageArray() noexcept = default;

    explicit PageArray(std::size_t count) {
        STRIX_CHECK(count != 0, "count must be positive");
        if constexpr (sizeof(T) > 1) {
            STRIX_CHECK(count <= std::numeric_limits<std::size_t>::max() / sizeof(T),
                        "PageArray size overflow (count=%zu, sizeof(T)=%zu)", count, sizeof(T));
        }
        std::byte* raw = AllocPages(count * sizeof(T));
        data_          = ::new (raw) T[count];
        count_         = count;
    }

    ~PageArray() { DeallocPages(reinterpret_cast<std::byte*>(data_), count_ * sizeof(T)); }

    PageArray(const PageArray&)            = delete;
    PageArray& operator=(const PageArray&) = delete;

    PageArray(PageArray&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}

    PageArray& operator=(PageArray&& other) noexcept {
        if (this != &other) {
            DeallocPages(reinterpret_cast<std::byte*>(data_), count_ * sizeof(T));
            data_  = std::exchange(other.data_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    [[nodiscard]] T*          data() noexcept { return data_; }
    [[nodiscard]] const T*    data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return count_ * sizeof(T); }
    [[nodiscard]] bool        empty() const noexcept { return count_ == 0; }

    T&       operator[](std::size_t idx) noexcept { return data_[idx]; }
    const T& operator[](std::size_t idx) const noexcept { return data_[idx]; }

    [[nodiscard]] std::span<T>       span() noexcept { return {data_, count_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, count_}; }

private:
    T*          data_  = nullptr;
    std::size_t count_ = 0;
};

}  // namespace strix
