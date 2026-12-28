#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "base/assert.h"
#include "bench_fixture.h"
#include "diagnostics.h"

namespace {

inline constexpr std::array<std::size_t, 3>              kTokenLengths   = {32, 128, 512};
inline constexpr std::array<int, 2>                      kIntraOpThreads = {1, 2};
inline constexpr std::array<strix::bench::ModelDtype, 2> kDtypes         = {
    strix::bench::ModelDtype::kFp32,
    strix::bench::ModelDtype::kInt8,
};
inline constexpr std::size_t kInitialSampleReserve = 1024;

std::unique_ptr<strix::bench::BenchContext> g_ctx;

double Percentile(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted.front();
    const double idx  = p * static_cast<double>(sorted.size() - 1);
    const auto   lo   = static_cast<std::size_t>(std::floor(idx));
    const auto   hi   = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

// Aggregates per-thread latency vectors after each benchmark run (zero locking in hot loop).
struct LatencyAccumulator {
    std::mutex          mu;
    int                 finished = 0;
    std::vector<double> all_samples;

    void RecordAndPublish(benchmark::State& state, const std::vector<double>& local_samples) {
        std::lock_guard<std::mutex> lock{mu};
        all_samples.insert(all_samples.end(), local_samples.begin(), local_samples.end());
        ++finished;

        if (finished != state.threads()) return;

        if (!all_samples.empty()) {
            std::sort(all_samples.begin(), all_samples.end());
            state.counters["p50_ms"] = Percentile(all_samples, 0.50);
            state.counters["p95_ms"] = Percentile(all_samples, 0.95);
            state.counters["p99_ms"] = Percentile(all_samples, 0.99);
            state.counters["max_ms"] = all_samples.back();
            state.counters["qps"]    = benchmark::Counter(static_cast<double>(all_samples.size()),
                                                          benchmark::Counter::kIsRate);
        }

        all_samples.clear();
        finished = 0;
    }
};

double ElapsedMs(std::chrono::steady_clock::time_point start,
                 std::chrono::steady_clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void RegisterBenchmarks() {
    using Clock = std::chrono::steady_clock;

    // 1. Tokenization-only breakdown (isolates tokenizer from encoder compute).
    for (const std::size_t tokens : kTokenLengths) {
        const std::string name = "Bench_Tokenize/" + std::to_string(tokens);
        auto              acc  = std::make_shared<LatencyAccumulator>();
        benchmark::RegisterBenchmark(name,
                                     [tokens, acc](benchmark::State& state) {
                                         const auto& tok    = g_ctx->GetTokenizer();
                                         const auto& prompt = g_ctx->GetPrompt(tokens);

                                         std::vector<double> samples;
                                         samples.reserve(kInitialSampleReserve);

                                         for (auto _ : state) {
                                             const auto t0  = Clock::now();
                                             auto       res = tok.Encode(prompt.text);
                                             const auto t1  = Clock::now();
                                             ASSERT(res.Ok(), "Encode failed: %s",
                                                    res.GetStatus().message.c_str());
                                             auto* ptr = res.Value().input_ids.data();
                                             benchmark::DoNotOptimize(ptr);
                                             samples.push_back(ElapsedMs(t0, t1));
                                         }

                                         acc->RecordAndPublish(state, samples);
                                     })
            ->Unit(benchmark::kMillisecond)
            ->UseRealTime();
    }

    // 2. Encoder-only breakdown (pre-tokenized inputs -> model + L2-norm).
    for (const auto dtype : kDtypes) {
        for (const std::size_t tokens : kTokenLengths) {
            for (const int intra : kIntraOpThreads) {
                const std::string name = std::string("Bench_EmbedTokens/") +
                                         strix::bench::DtypeName(dtype) + "/" +
                                         std::to_string(tokens) + "/intra_" + std::to_string(intra);
                auto              acc  = std::make_shared<LatencyAccumulator>();
                benchmark::RegisterBenchmark(
                    name,
                    [dtype, tokens, intra, acc](benchmark::State& state) {
                        const auto&        emb    = g_ctx->GetEmbedder(dtype, intra);
                        const auto&        prompt = g_ctx->GetPrompt(tokens);
                        std::vector<float> out(emb.Dim());

                        std::vector<double> samples;
                        samples.reserve(kInitialSampleReserve);

                        for (auto _ : state) {
                            const auto t0 = Clock::now();
                            const auto st = emb.EmbedTokens(prompt.tokens.input_ids,
                                                            prompt.tokens.attention_mask,
                                                            prompt.tokens.token_type_ids, out);
                            const auto t1 = Clock::now();
                            ASSERT(st.Ok(), "EmbedTokens failed: %s", st.message.c_str());
                            benchmark::DoNotOptimize(out.data());
                            samples.push_back(ElapsedMs(t0, t1));
                        }

                        acc->RecordAndPublish(state, samples);
                    })
                    ->Unit(benchmark::kMillisecond)
                    ->UseRealTime();
            }
        }
    }

    // 3. End-to-end production path across concurrency 1..4 (2 cores / 4 vCPUs).
    for (const auto dtype : kDtypes) {
        for (const std::size_t tokens : kTokenLengths) {
            for (const int intra : kIntraOpThreads) {
                const std::string name = std::string("Bench_Embed/") +
                                         strix::bench::DtypeName(dtype) + "/" +
                                         std::to_string(tokens) + "/intra_" + std::to_string(intra);
                auto              acc  = std::make_shared<LatencyAccumulator>();
                benchmark::RegisterBenchmark(name,
                                             [dtype, tokens, intra, acc](benchmark::State& state) {
                                                 const auto& emb = g_ctx->GetEmbedder(dtype, intra);
                                                 const auto& prompt = g_ctx->GetPrompt(tokens);
                                                 std::vector<float> out(emb.Dim());

                                                 std::vector<double> samples;
                                                 samples.reserve(kInitialSampleReserve);

                                                 for (auto _ : state) {
                                                     const auto t0 = Clock::now();
                                                     const auto st = emb.Embed(prompt.text, out);
                                                     const auto t1 = Clock::now();
                                                     ASSERT(st.Ok(), "Embed failed: %s",
                                                            st.message.c_str());
                                                     benchmark::DoNotOptimize(out.data());
                                                     samples.push_back(ElapsedMs(t0, t1));
                                                 }

                                                 acc->RecordAndPublish(state, samples);
                                             })
                    ->Threads(1)
                    ->Threads(2)
                    ->Threads(3)
                    ->Threads(4)
                    ->Unit(benchmark::kMillisecond)
                    ->UseRealTime();
            }
        }
    }
}

void PrintCpuBanner() {
    const auto simd = strix::bench::DetectCpuSimd();
    std::printf("[INFO] CPU SIMD: avx2=%d avx512f=%d avx_vnni=%d avx512_vnni=%d\n", simd.has_avx2,
                simd.has_avx512f, simd.has_avx_vnni, simd.has_avx512_vnni);
    if (!simd.has_avx512_vnni && !simd.has_avx_vnni) {
        std::printf(
            "[WARN] No VNNI instruction set detected — reduce_range=False INT8 models may "
            "experience 16-bit saturation on this host.\n");
    } else if (!simd.has_avx512_vnni && simd.has_avx_vnni) {
        std::printf(
            "[INFO] AVX-VNNI detected (no AVX-512 VNNI): INT8 avoids 16-bit overflow, but "
            "latency will NOT match AVX-512 VNNI.\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
#ifndef NDEBUG
    std::fprintf(stderr,
                 "[WARN] Built without NDEBUG (Debug build?) — benchmark numbers are not "
                 "representative!\n");
#endif

    std::filesystem::path model_dir    = std::filesystem::path(STRIX_MODELS_DIR) / "mdbr-leaf-mt";
    bool                  run_fidelity = false;
    std::string           profile_prefix;
    std::vector<char*>    bench_argv;
    bench_argv.reserve(static_cast<std::size_t>(argc));
    bench_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--model-dir") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[ERROR] --model-dir requires a path argument\n");
                return EXIT_FAILURE;
            }
            model_dir = argv[++i];
        } else if (arg == "--fidelity") {
            run_fidelity = true;
        } else if (arg == "--profile") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[ERROR] --profile requires a prefix argument\n");
                return EXIT_FAILURE;
            }
            profile_prefix = argv[++i];
        } else {
            if (arg == "-h" || arg == "--help") {
                std::printf(
                    "Custom flags:\n"
                    "  --model-dir <path>   Override model directory (default: "
                    "<models>/mdbr-leaf-mt)\n"
                    "  --fidelity           Run FP32 vs INT8 cosine drift & ranking check\n"
                    "  --profile <prefix>   Run ORT per-op profiling pass (32/128/512, FP32/INT8)\n"
                    "\n");
            }
            bench_argv.push_back(argv[i]);
        }
    }

    if (run_fidelity && !profile_prefix.empty()) {
        std::fprintf(stderr, "[ERROR] --fidelity and --profile are mutually exclusive\n");
        return 2;
    }

    PrintCpuBanner();
    std::printf("[INFO] Model dir: %s\n", model_dir.c_str());

    g_ctx = std::make_unique<strix::bench::BenchContext>(model_dir);
    for (const std::size_t n : kTokenLengths) {
        const auto& sample = g_ctx->GetPrompt(n);
        std::printf("[INFO] Prompt ready: tokens=%zu chars=%zu\n", sample.tokens.input_ids.size(),
                    sample.text.size());
    }

    if (run_fidelity) return strix::bench::RunFidelityCheck(*g_ctx);
    if (!profile_prefix.empty()) return strix::bench::RunOpProfile(*g_ctx, profile_prefix);

    RegisterBenchmarks();

    int bench_argc = static_cast<int>(bench_argv.size());
    benchmark::Initialize(&bench_argc, bench_argv.data());
    if (benchmark::ReportUnrecognizedArguments(bench_argc, bench_argv.data())) {
        return EXIT_FAILURE;
    }

    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return EXIT_SUCCESS;
}
