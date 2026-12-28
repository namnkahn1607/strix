#include <benchmark/benchmark.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

#include "bench_fixture.h"

namespace {

inline constexpr std::array<std::size_t, 3> kTokenLengths = {32, 128, 512};

std::unique_ptr<strix::bench::BenchContext> g_ctx;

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

    std::filesystem::path model_dir = std::filesystem::path(STRIX_MODELS_DIR) / "mdbr-leaf-mt";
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
        } else {
            bench_argv.push_back(argv[i]);
        }
    }

    PrintCpuBanner();
    std::printf("[INFO] Model dir: %s\n", model_dir.c_str());

    g_ctx = std::make_unique<strix::bench::BenchContext>(model_dir);
    for (const std::size_t n : kTokenLengths) {
        const auto& sample = g_ctx->GetPrompt(n);
        std::printf("[INFO] Prompt ready: tokens=%zu chars=%zu\n", sample.tokens.input_ids.size(),
                    sample.text.size());
    }

    int bench_argc = static_cast<int>(bench_argv.size());
    benchmark::Initialize(&bench_argc, bench_argv.data());
    if (benchmark::ReportUnrecognizedArguments(bench_argc, bench_argv.data())) {
        return EXIT_FAILURE;
    }

    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return EXIT_SUCCESS;
}
