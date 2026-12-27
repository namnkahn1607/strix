#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

#include "embed/status.h"

namespace strix::embed {

struct TokenizerConfig {
    std::filesystem::path model_path;
    std::size_t           max_tokens       = 512;
    int                   intra_op_threads = 1;
};

struct TokenizedInput {
    std::vector<std::int64_t> input_ids;
    std::vector<std::int64_t> attention_mask;
    std::vector<std::int64_t> token_type_ids;
};

class Embedder;

class Tokenizer {
public:
    ~Tokenizer();

    Tokenizer(const Tokenizer&)            = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    Tokenizer(Tokenizer&& other) noexcept;
    Tokenizer& operator=(Tokenizer&& other) noexcept;

    [[nodiscard]] static Result<Tokenizer> Create(const TokenizerConfig& config);

    // Tokenizes `text` and rejects inputs whose token count exceeds `MaxTokens()`.
    [[nodiscard]] Result<TokenizedInput> Encode(std::string_view text) const;

    // Tokenizes `text` without enforcing `MaxTokens()` (returns raw model output, e.g.
    // length max_tokens + 1 on overflow). Intended for parity testing.
    [[nodiscard]] Result<TokenizedInput> EncodeUnchecked(std::string_view text) const;

    [[nodiscard]] std::size_t MaxTokens() const noexcept;

private:
    friend class Embedder;

    struct Impl;
    std::unique_ptr<Impl> impl_;

    explicit Tokenizer(std::unique_ptr<Impl> impl) noexcept;
};

}  // namespace strix::embed
