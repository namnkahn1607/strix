#pragma once

#include "bench_fixture.h"

namespace strix::bench {

// Compares FP32 against INT8 on self-cosine drift, pairwise similarity delta, and
// positive vs. hard-negative ranking separation.
[[nodiscard]] int RunFidelityCheck(BenchContext& ctx);

// Runs a one-shot ORT per-op profiling pass at 32/128/512 tokens for FP32 and INT8,
// writing `<prefix>_<dtype>_<tokens>_*.json` files.
[[nodiscard]] int RunOpProfile(BenchContext& ctx, const std::string& prefix);

}  // namespace strix::bench
