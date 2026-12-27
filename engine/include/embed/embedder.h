#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "embed/status.h"
#include "embed/tokenizer.h"

namespace strix::embed {

struct EmbedderConfig {
    std::filesystem::path tokenizer_path;
    std::filesystem::path model_path;
    int                   intra_op_threads = 1;
    int                   inter_op_threads = 1;
    std::size_t           max_tokens       = 512;
    bool                  l2_normalize     = true;
    bool                  enable_profiling = false;
    std::string           profile_prefix   = {};
};

class Embedder {
public:
    ~Embedder();

    Embedder(const Embedder&)            = delete;
    Embedder& operator=(const Embedder&) = delete;

    Embedder(Embedder&& other) noexcept;
    Embedder& operator=(Embedder&& other) noexcept;

    [[nodiscard]] static Result<Embedder> Create(const EmbedderConfig& config);

    // Tokenizes `text` and runs the encoder with zero-copy `Ort::Value` handoff.
    // Writes `Dim()` floats into `out` (L2-normalized when configured).
    [[nodiscard]] Status Embed(std::string_view text, std::span<float> out) const;

    // Runs the encoder directly on pre-tokenized `[seq_len]` buffers.
    // Writes `Dim()` floats into `out` (L2-normalized when configured).
    [[nodiscard]] Status EmbedTokens(std::span<const std::int64_t> input_ids,
                                     std::span<const std::int64_t> attention_mask,
                                     std::span<const std::int64_t> token_type_ids,
                                     std::span<float>              out) const;

    [[nodiscard]] const Tokenizer& GetTokenizer() const noexcept;
    [[nodiscard]] std::size_t      Dim() const noexcept;
    [[nodiscard]] std::size_t      MaxTokens() const noexcept;

    // Flushes and returns the ORT profile file path, or empty string if profiling is disabled.
    [[nodiscard]] std::string EndProfiling() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    explicit Embedder(std::unique_ptr<Impl> impl) noexcept;
};

}  // namespace strix::embed
