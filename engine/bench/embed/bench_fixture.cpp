#include "bench_fixture.h"

#include <array>
#include <fstream>
#include <sstream>
#include <string_view>
#include <vector>

#include "base/assert.h"

namespace strix::bench {
namespace {

inline constexpr int         kWarmupIterations = 5;
inline constexpr std::size_t kWarmupTokens     = 32;

// Diverse technical prose bank so WordPiece exercises realistic subword lookup & hashing.
inline constexpr std::array<std::string_view, 72> kProseWords = {
    "semantic",    "caching",      "reduces",     "inference",    "latency",    "across",
    "distributed", "clusters",     "serving",     "transformer",  "embeddings", "under",
    "strict",      "service",      "level",       "objectives",   "while",      "maintaining",
    "high",        "recall",       "accuracy",    "during",       "concurrent", "request",
    "bursts",      "modern",       "processors",  "accelerate",   "quantized",  "matrix",
    "multiplies",  "through",      "vectorized",  "instructions", "reducing",   "memory",
    "bandwidth",   "pressure",     "and",         "improving",    "throughput", "per",
    "physical",    "core",         "however",     "excessive",    "thread",     "oversubscription",
    "degrades",    "tail",         "percentiles", "because",      "context",    "switching",
    "contention",  "stalls",       "execution",   "pipelines",    "careful",    "benchmarking",
    "isolates",    "tokenization", "overhead",    "from",         "encoder",    "compute",
    "before",      "tuning",       "production",  "deployments",  "on",         "cloud",
};

inline constexpr std::array<std::string_view, 4> kFillerTokens = {"the", "and", "for", "with"};

}  // namespace

const char* DtypeName(ModelDtype dtype) noexcept {
    switch (dtype) {
        case ModelDtype::kFp32:
            return "fp32";
        case ModelDtype::kInt8:
            return "int8";
    }
    return "unknown";
}

CpuSimdInfo DetectCpuSimd() {
    CpuSimdInfo   info;
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (!cpuinfo.is_open()) return info;

    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("flags", 0) != 0) continue;
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::istringstream iss(line.substr(colon + 1));
        std::string        flag;
        while (iss >> flag) {
            if (flag == "avx2") {
                info.has_avx2 = true;
            } else if (flag == "avx512f") {
                info.has_avx512f = true;
            } else if (flag == "avx_vnni") {
                info.has_avx_vnni = true;
            } else if (flag == "avx512_vnni") {
                info.has_avx512_vnni = true;
            }
        }
        break;
    }
    return info;
}

PromptSample BuildExactPrompt(const embed::Tokenizer& tokenizer, std::size_t target_tokens) {
    ASSERT(target_tokens >= 2 && target_tokens <= tokenizer.MaxTokens(),
           "target_tokens (%zu) must be in [2, %zu]", target_tokens, tokenizer.MaxTokens());

    std::vector<std::string_view> words;
    words.reserve(target_tokens);

    auto join_words = [](const std::vector<std::string_view>& ws) {
        std::string out;
        for (std::size_t i = 0; i < ws.size(); ++i) {
            if (i > 0) out.push_back(' ');
            out.append(ws[i]);
        }
        return out;
    };

    std::size_t idx = 0;
    while (true) {
        words.push_back(kProseWords[idx % kProseWords.size()]);
        ++idx;

        const std::string candidate = join_words(words);
        const auto        res       = tokenizer.EncodeUnchecked(candidate);
        ASSERT(res.Ok(), "EncodeUnchecked failed while building prompt: %s",
               res.GetStatus().message.c_str());

        const std::size_t len = res.Value().input_ids.size();
        if (len == target_tokens) {
            const auto checked = tokenizer.Encode(candidate);
            ASSERT(checked.Ok() && checked.Value().input_ids.size() == target_tokens,
                   "failed exact token check for target_tokens=%zu", target_tokens);
            return PromptSample{
                .target_tokens = target_tokens,
                .text          = candidate,
                .tokens        = checked.Value(),
            };
        }
        if (len > target_tokens) {
            // Back off the multi-subword word that overshot and fill with single-token words.
            words.pop_back();
            break;
        }
    }

    for (std::size_t step = 0; step < target_tokens; ++step) {
        words.push_back(kFillerTokens[step % kFillerTokens.size()]);
        const std::string candidate = join_words(words);
        const auto        checked   = tokenizer.Encode(candidate);
        ASSERT(checked.Ok(), "Encode failed while padding prompt: %s",
               checked.GetStatus().message.c_str());
        if (checked.Value().input_ids.size() == target_tokens) {
            return PromptSample{
                .target_tokens = target_tokens,
                .text          = candidate,
                .tokens        = checked.Value(),
            };
        }
        ASSERT(checked.Value().input_ids.size() < target_tokens,
               "overshot target_tokens=%zu while appending single-token filler", target_tokens);
    }

    ASSERT(false, "unreachable: could not construct prompt of exact length %zu", target_tokens);
}

BenchContext::BenchContext(std::filesystem::path model_dir) : model_dir_{std::move(model_dir)} {}

const std::filesystem::path& BenchContext::ModelDir() const noexcept { return model_dir_; }

std::filesystem::path BenchContext::TokenizerPath() const { return model_dir_ / "tokenizer.onnx"; }

std::filesystem::path BenchContext::ModelPath(ModelDtype dtype) const {
    switch (dtype) {
        case ModelDtype::kFp32:
            return model_dir_ / "model_mrl.onnx";
        case ModelDtype::kInt8:
            return model_dir_ / "model_int8_mrl.onnx";
    }
    ASSERT(false, "invalid ModelDtype");
}

const embed::Tokenizer& BenchContext::GetTokenizerLocked() {
    if (!tokenizer_) {
        embed::TokenizerConfig cfg{
            .model_path       = TokenizerPath(),
            .max_tokens       = 512,
            .intra_op_threads = 1,
        };
        auto res = embed::Tokenizer::Create(cfg);
        ASSERT(res.Ok(), "Tokenizer::Create failed: %s", res.GetStatus().message.c_str());
        tokenizer_ = std::make_unique<embed::Tokenizer>(std::move(res.Value()));
    }
    return *tokenizer_;
}

const PromptSample& BenchContext::GetPromptLocked(std::size_t target_tokens) {
    auto it = prompts_.find(target_tokens);
    if (it == prompts_.end()) {
        PromptSample sample = BuildExactPrompt(GetTokenizerLocked(), target_tokens);
        it                  = prompts_.emplace(target_tokens, std::move(sample)).first;
    }
    return it->second;
}

const embed::Tokenizer& BenchContext::GetTokenizer() {
    std::lock_guard<std::mutex> lock(mu_);
    return GetTokenizerLocked();
}

const PromptSample& BenchContext::GetPrompt(std::size_t target_tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    return GetPromptLocked(target_tokens);
}

const embed::Embedder& BenchContext::GetEmbedder(ModelDtype dtype, int intra_op_threads) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto                  key = std::make_pair(dtype, intra_op_threads);
    auto                        it  = embedders_.find(key);
    if (it != embedders_.end()) { return *it->second; }

    embed::EmbedderConfig cfg{
        .tokenizer_path   = TokenizerPath(),
        .model_path       = ModelPath(dtype),
        .intra_op_threads = intra_op_threads,
        .max_tokens       = 512,
        .l2_normalize     = true,
    };
    auto res = embed::Embedder::Create(cfg);
    ASSERT(res.Ok(), "Embedder::Create(%s, intra=%d) failed: %s", DtypeName(dtype),
           intra_op_threads, res.GetStatus().message.c_str());

    auto emb = std::make_unique<embed::Embedder>(std::move(res.Value()));

    // Unmeasured warmup so arena allocations and lazy kernel dispatch settle before timing.
    const PromptSample& warmup_prompt = GetPromptLocked(kWarmupTokens);
    std::vector<float>  warmup_buf(emb->Dim());
    for (int i = 0; i < kWarmupIterations; ++i) {
        const auto st = emb->Embed(warmup_prompt.text, warmup_buf);
        ASSERT(st.Ok(), "warmup Embed failed: %s", st.message.c_str());
    }

    it = embedders_.emplace(key, std::move(emb)).first;
    return *it->second;
}

}  // namespace strix::bench
