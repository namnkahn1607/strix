#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include "embed/tokenizer.h"

namespace strix::embed {

namespace detail {

inline constexpr std::array<const char*, 1> kTokenizerInputNames  = {"text"};
inline constexpr std::array<const char*, 3> kTokenizerOutputNames = {
    "input_ids",
    "attention_mask",
    "token_type_ids",
};

}  // namespace detail

struct Tokenizer::Impl {
    // ORT's `Session::Run()` is non-const, though concurrent `Run()` call on same
    // session are documented as thread-safe.
    mutable Ort::Session session;
    std::size_t          max_tokens;

    Impl(Ort::Session sess, std::size_t max_tok) noexcept
        : session{std::move(sess)}, max_tokens{max_tok} {}

    [[nodiscard]] Result<std::vector<Ort::Value>> RunRaw(std::string_view text) const;
};

}  // namespace strix::embed
