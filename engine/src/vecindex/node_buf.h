#pragma once

#include <atomic>
#include <cstdint>
#include <memory>

namespace strix::vecindex {

// MPSC L0-tier node buffer: acquiring cache sets are producers, and background
// compaction is the sole consumer.
class NodeBuf {
public:
    static constexpr std::uint32_t kEmpty = 0xFFFF'FFFF;

    explicit NodeBuf(std::uint32_t capacity);

    NodeBuf(const NodeBuf&)            = delete;
    NodeBuf& operator=(const NodeBuf&) = delete;
    NodeBuf(NodeBuf&&)                 = delete;
    NodeBuf& operator=(NodeBuf&&)      = delete;

    bool TryEnqueue(std::uint32_t nid) noexcept;

    std::uint32_t TryDequeue() noexcept;

    const std::uint32_t capacity;

private:
    alignas(64) std::atomic<std::uint32_t> push_head_{0};
    alignas(64) std::atomic<std::uint32_t> pop_tail_{0};

    std::unique_ptr<std::atomic<std::uint32_t>[]> slots_;
};

}  // namespace strix::vecindex
