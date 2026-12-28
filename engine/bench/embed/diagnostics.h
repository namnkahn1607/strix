#pragma once

#include "bench_fixture.h"

namespace strix::bench {

// Compares FP32 against INT8 on self-cosine drift, pairwise similarity delta, and
// positive vs. hard-negative ranking separation.
[[nodiscard]] int RunFidelityCheck(BenchContext& ctx);

}  // namespace strix::bench
