#pragma once

#include <cstddef>
#include <cstdint>

#include "base/allocator.h"

namespace strix::memcache {

class Arena final {
public:
    static constexpr std::size_t kVectorDim = 384;

    explicit Arena(std::uint32_t slots, std::size_t payload_bytes);
    ~Arena() = default;

    Arena(const Arena&)            = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&&)                 = delete;
    Arena& operator=(Arena&&)      = delete;

    std::uint32_t slots() noexcept { return num_slots_; }

private:
    const std::uint32_t num_slots_;
    const std::size_t   payload_buf_size_;

    PageArray<float>     vectors_;
    PageArray<std::byte> payload_buf_;
};

}  // namespace strix::memcache
