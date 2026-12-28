#include "diagnostics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "base/assert.h"

namespace strix::bench {
namespace {

inline constexpr std::array<std::size_t, 3> kProfileTokenLengths = {32, 128, 512};
inline constexpr std::array<ModelDtype, 2>  kProfileDtypes       = {
    ModelDtype::kFp32,
    ModelDtype::kInt8,
};

inline constexpr int kProfileWarmupIters = 2;
inline constexpr int kProfileIters       = 10;

struct EvalPair {
    std::string_view label;
    std::string_view a;
    std::string_view b;
    bool             is_positive;
};

inline constexpr std::array<EvalPair, 10> kEvalPairs = {{
    {"pos_password_reset", "how do I reset my account password",
     "forgot my password, what are the steps to reset it", true},
    {"pos_http_timeout", "why does my API gateway return HTTP 504 gateway timeout",
     "troubleshooting 504 timeout errors behind an API gateway", true},
    {"pos_cancel_sub", "cancel my monthly subscription and request a refund",
     "how can I end my monthly plan and get my money back", true},
    {"pos_postgres_idx", "speed up slow PostgreSQL queries with a B-tree index",
     "improving PostgreSQL query performance by adding an index", true},
    {"pos_docker_oom", "kubernetes pod killed with OOMKilled exit code 137",
     "why did my k8s container terminate due to out of memory 137", true},
    {"neg_password_ssh", "how do I reset my account password",
     "how do I generate an Ed25519 SSH key pair for git", false},
    {"neg_http_status", "why does my API gateway return HTTP 504 gateway timeout",
     "how to configure rate limiting headers on an API gateway", false},
    {"neg_sub_upgrade", "cancel my monthly subscription and request a refund",
     "upgrade from monthly subscription to annual enterprise plan", false},
    {"neg_postgres_backup", "speed up slow PostgreSQL queries with a B-tree index",
     "automate nightly PostgreSQL backups using pg_dump to S3", false},
    {"neg_docker_quantum", "kubernetes pod killed with OOMKilled exit code 137",
     "superconducting qubit coherence times in quantum processors", false},
}};

double Dot(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

void MustEmbed(const embed::Embedder& emb, std::string_view text, std::vector<float>& out) {
    const auto st = emb.Embed(text, out);
    ASSERT(st.Ok(), "Embed failed during diagnostic: %s", st.message.c_str());
}

}  // namespace

int RunFidelityCheck(BenchContext& ctx) {
    const auto& fp32 = ctx.GetEmbedder(ModelDtype::kFp32, 1);
    const auto& int8 = ctx.GetEmbedder(ModelDtype::kInt8, 1);
    ASSERT(fp32.Dim() == int8.Dim(), "FP32 dim (%zu) != INT8 dim (%zu)", fp32.Dim(), int8.Dim());

    const std::size_t  dim = fp32.Dim();
    std::vector<float> e_fp32_a(dim);
    std::vector<float> e_fp32_b(dim);
    std::vector<float> e_int8_a(dim);
    std::vector<float> e_int8_b(dim);

    // 1. Self-cosine drift across unique eval prompts + exact 32/128/512 prose prompts.
    std::unordered_set<std::string_view> seen;
    double                               min_self = 2.0;
    double                               max_self = -2.0;
    double                               sum_self = 0.0;
    std::size_t                          num_self = 0;

    auto record_self = [&](std::string_view text, const char* tag) {
        MustEmbed(fp32, text, e_fp32_a);
        MustEmbed(int8, text, e_int8_a);
        const double sc = Dot(e_fp32_a, e_int8_a);
        min_self        = std::min(min_self, sc);
        max_self        = std::max(max_self, sc);
        sum_self += sc;
        ++num_self;
        if (tag != nullptr) std::printf("[SELF] %-12s cos(fp32, int8) = %.6f\n", tag, sc);
    };

    for (const auto& pair : kEvalPairs) {
        if (seen.insert(pair.a).second) record_self(pair.a, nullptr);
        if (seen.insert(pair.b).second) record_self(pair.b, nullptr);
    }

    std::printf("\n=== FP32 vs INT8 Self-Cosine Drift (dim=%zu) ===\n", dim);
    for (const std::size_t tokens : kProfileTokenLengths) {
        const std::string tag = "prose_" + std::to_string(tokens);
        record_self(ctx.GetPrompt(tokens).text, tag.c_str());
    }
    const double mean_self = sum_self / static_cast<double>(num_self);
    std::printf("[SELF] summary (n=%zu): min=%.6f  mean=%.6f  max=%.6f\n", num_self, min_self,
                mean_self, max_self);

    // 2. Pairwise similarity table and ranking margin.
    std::printf("\n=== Pairwise Cosine Similarity (FP32 vs INT8) ===\n");
    std::printf("%-22s %-4s %10s %10s %10s\n", "pair", "type", "fp32", "int8", "delta");
    std::printf("%-22s %-4s %10s %10s %10s\n", "----------------------", "----", "----------",
                "----------", "----------");

    double sum_abs_delta = 0.0;
    double max_abs_delta = 0.0;
    double fp32_min_pos  = std::numeric_limits<double>::infinity();
    double fp32_max_neg  = -std::numeric_limits<double>::infinity();
    double int8_min_pos  = std::numeric_limits<double>::infinity();
    double int8_max_neg  = -std::numeric_limits<double>::infinity();

    for (const auto& pair : kEvalPairs) {
        MustEmbed(fp32, pair.a, e_fp32_a);
        MustEmbed(fp32, pair.b, e_fp32_b);
        MustEmbed(int8, pair.a, e_int8_a);
        MustEmbed(int8, pair.b, e_int8_b);

        const double sim_fp32  = Dot(e_fp32_a, e_fp32_b);
        const double sim_int8  = Dot(e_int8_a, e_int8_b);
        const double delta     = sim_int8 - sim_fp32;
        const double abs_delta = std::fabs(delta);

        sum_abs_delta += abs_delta;
        max_abs_delta = std::max(max_abs_delta, abs_delta);

        if (pair.is_positive) {
            fp32_min_pos = std::min(fp32_min_pos, sim_fp32);
            int8_min_pos = std::min(int8_min_pos, sim_int8);
        } else {
            fp32_max_neg = std::max(fp32_max_neg, sim_fp32);
            int8_max_neg = std::max(int8_max_neg, sim_int8);
        }

        std::printf("%-22.*s %-4s %10.6f %10.6f %+10.6f\n", static_cast<int>(pair.label.size()),
                    pair.label.data(), pair.is_positive ? "pos" : "neg", sim_fp32, sim_int8, delta);
    }

    const double mean_abs_delta = sum_abs_delta / static_cast<double>(kEvalPairs.size());
    const double fp32_margin    = fp32_min_pos - fp32_max_neg;
    const double int8_margin    = int8_min_pos - int8_max_neg;

    std::printf("\n[DIFF] mean_abs_delta=%.6f  max_abs_delta=%.6f\n", mean_abs_delta,
                max_abs_delta);
    std::printf("[RANK] FP32: min_pos=%.6f  max_neg=%.6f  margin=%.6f\n", fp32_min_pos,
                fp32_max_neg, fp32_margin);
    std::printf("[RANK] INT8: min_pos=%.6f  max_neg=%.6f  margin=%.6f\n", int8_min_pos,
                int8_max_neg, int8_margin);

    if (min_self < 0.98) {
        std::printf("[WARN] min self-cosine %.6f < 0.98 — inspect quantization drift.\n", min_self);
    }
    if (int8_margin <= 0.0) {
        std::printf("[WARN] INT8 flipped positive/negative separation (margin=%.6f).\n",
                    int8_margin);
    }

    return EXIT_SUCCESS;
}

int RunOpProfile(BenchContext& ctx, const std::string& prefix) {
    std::printf("\n=== ORT Per-Op Profiling (intra_op=1, %d iters) ===\n", kProfileIters);
    for (const auto dtype : kProfileDtypes) {
        for (const std::size_t tokens : kProfileTokenLengths) {
            const std::string prof_prefix =
                prefix + "_" + DtypeName(dtype) + "_" + std::to_string(tokens);

            embed::EmbedderConfig cfg{
                .tokenizer_path   = ctx.TokenizerPath(),
                .model_path       = ctx.ModelPath(dtype),
                .intra_op_threads = 1,
                .max_tokens       = 512,
                .l2_normalize     = true,
                .enable_profiling = true,
                .profile_prefix   = prof_prefix,
            };
            auto res = embed::Embedder::Create(cfg);
            if (!res.Ok()) {
                std::fprintf(stderr, "[ERROR] Embedder::Create(%s, %zu) failed: %s\n",
                             DtypeName(dtype), tokens, res.GetStatus().message.c_str());
                return EXIT_FAILURE;
            }

            const auto&        emb    = res.Value();
            const auto&        prompt = ctx.GetPrompt(tokens);
            std::vector<float> out(emb.Dim());

            for (int i = 0; i < kProfileWarmupIters; ++i) { MustEmbed(emb, prompt.text, out); }
            for (int i = 0; i < kProfileIters; ++i) { MustEmbed(emb, prompt.text, out); }

            const std::string file = emb.EndProfiling();
            std::printf("[PROFILE] %-4s %3zu tokens -> %s\n", DtypeName(dtype), tokens,
                        file.c_str());
        }
    }

    std::printf(
        "\n[TIP] Open in https://ui.perfetto.dev or summarize op shares with jq:\n"
        "      jq -r 'map(select(.cat==\"Node\")) | group_by(.args.op_name) | "
        "map({op:.[0].args.op_name, us:(map(.dur)|add)}) | sort_by(-.us)[] | "
        "\"\\(.op)\\t\\(.us) us\"' <profile.json>\n");

    return EXIT_SUCCESS;
}

}  // namespace strix::bench
