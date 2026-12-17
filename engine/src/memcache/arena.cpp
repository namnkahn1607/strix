#include "memcache/arena.h"

namespace strix::memcache {

Arena::Arena(std::uint32_t slots, std::size_t payload_bytes)
    : num_slots_{slots}
    , payload_buf_size_{payload_bytes}
    , vectors_{static_cast<std::size_t>(slots) * kVectorDim}
    , payload_buf_{payload_bytes} {}

}  // namespace strix::memcache
