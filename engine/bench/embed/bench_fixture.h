#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "embed/embedder.h"
#include "embed/tokenizer.h"

namespace strix::bench {

enum class ModelDtype : std::uint8_t { kFp32, kInt8 };

[[nodiscard]] const char* DtypeName(ModelDtype dtype) noexcept;

struct CpuSimdInfo {
    bool has_avx2        = false;
    bool has_avx512f     = false;
    bool has_avx_vnni    = false;
    bool has_avx512_vnni = false;
};

[[nodiscard]] CpuSimdInfo DetectCpuSimd();

struct PromptSample {
    std::size_t           target_tokens = 0;
    std::string           text;
    embed::TokenizedInput tokens;
};

// Constructs realistic English prose whose tokenized length equals `target_tokens` exactly.
[[nodiscard]] PromptSample BuildExactPrompt(const embed::Tokenizer& tokenizer,
                                            std::size_t             target_tokens);

// Shared lazy fixture cache for benchmark runs (at most 1 tokenizer, 3 prompts, 4 embedders).
class BenchContext {
public:
    explicit BenchContext(std::filesystem::path model_dir);

    [[nodiscard]] const std::filesystem::path& ModelDir() const noexcept;
    [[nodiscard]] std::filesystem::path        TokenizerPath() const;
    [[nodiscard]] std::filesystem::path        ModelPath(ModelDtype dtype) const;

    [[nodiscard]] const embed::Tokenizer& GetTokenizer();
    [[nodiscard]] const PromptSample&     GetPrompt(std::size_t target_tokens);
    [[nodiscard]] const embed::Embedder&  GetEmbedder(ModelDtype dtype, int intra_op_threads);

private:
    [[nodiscard]] const embed::Tokenizer& GetTokenizerLocked();
    [[nodiscard]] const PromptSample&     GetPromptLocked(std::size_t target_tokens);

    std::filesystem::path model_dir_;
    std::mutex            mu_;

    std::unique_ptr<embed::Tokenizer>                                      tokenizer_;
    std::unordered_map<std::size_t, PromptSample>                          prompts_;
    std::map<std::pair<ModelDtype, int>, std::unique_ptr<embed::Embedder>> embedders_;
};

}  // namespace strix::bench
