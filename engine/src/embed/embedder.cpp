#include "embed/embedder.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "ort_env.h"
#include "tokenizer_internal.h"

namespace strix::embed {

namespace {

inline constexpr std::array<const char*, 3> kEncoderInputNames = {
    "input_ids",
    "attention_mask",
    "token_type_ids",
};
inline constexpr std::array<const char*, 1> kEncoderOutputNames = {"sentence_embedding"};

Result<std::size_t> ValidateEncoderContract(const Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;

    const std::size_t input_count = session.GetInputCount();
    for (const char* required_name : kEncoderInputNames) {
        bool found = false;
        for (std::size_t i = 0; i < input_count; ++i) {
            const auto name = session.GetInputNameAllocated(i, allocator);
            if (std::string_view(name.get()) == required_name) {
                const auto type_info   = session.GetInputTypeInfo(i);
                const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
                if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                    return Status::LoadError(std::string("encoder input '") + required_name +
                                             "' must be INT64 tensor");
                }
                found = true;
                break;
            }
        }
        if (!found) {
            return Status::LoadError(std::string("encoder model missing required input: ") +
                                     required_name);
        }
    }

    const std::size_t output_count = session.GetOutputCount();
    for (std::size_t i = 0; i < output_count; ++i) {
        const auto name = session.GetOutputNameAllocated(i, allocator);
        if (std::string_view(name.get()) == kEncoderOutputNames[0]) {
            const auto type_info   = session.GetOutputTypeInfo(i);
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                return Status::LoadError("encoder output 'sentence_embedding' must be FLOAT");
            }
            const auto shape = tensor_info.GetShape();
            if (shape.size() != 2 || shape[1] <= 0) {
                return Status::LoadError(
                    "encoder output 'sentence_embedding' must have shape [batch, static_dim]");
            }
            return static_cast<std::size_t>(shape[1]);
        }
    }

    return Status::LoadError("encoder model missing required output: sentence_embedding");
}

void L2Normalize(std::span<float> vec) noexcept {
    double sum_sq = 0.0;
    for (const float v : vec) {
        const double d = static_cast<double>(v);
        sum_sq += d * d;
    }
    const double denom     = std::max(std::sqrt(sum_sq), 1e-12);
    const float  inv_denom = static_cast<float>(1.0 / denom);
    for (float& v : vec) { v *= inv_denom; }
}

}  // namespace

struct Embedder::Impl {
    Tokenizer tokenizer;
    // ORT's `Session::Run()` is non-const, though concurrent `Run()` call on same
    // session are documented as thread-safe.
    mutable Ort::Session session;
    Ort::MemoryInfo      cpu_mem_info;
    std::size_t          dim;
    std::size_t          max_tokens;
    bool                 l2_normalize;
    bool                 profiling_enabled;

    Impl(Tokenizer tok, Ort::Session sess, Ort::MemoryInfo mem_info, std::size_t embedding_dim,
         std::size_t max_tok, bool normalize, bool prof_enabled) noexcept
        : tokenizer{std::move(tok)}
        , session{std::move(sess)}
        , cpu_mem_info{std::move(mem_info)}
        , dim{embedding_dim}
        , max_tokens{max_tok}
        , l2_normalize{normalize}
        , profiling_enabled{prof_enabled} {}

    [[nodiscard]] Status RunEncoder(const Ort::Value* inputs, std::size_t input_count,
                                    std::span<float> out) const {
        try {
            auto outputs =
                session.Run(Ort::RunOptions{nullptr}, kEncoderInputNames.data(), inputs,
                            input_count, kEncoderOutputNames.data(), kEncoderOutputNames.size());
            if (outputs.size() != kEncoderOutputNames.size() || !outputs[0].IsTensor()) {
                return Status::RuntimeError("encoder did not return 'sentence_embedding' tensor");
            }
            const auto info = outputs[0].GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                return Status::RuntimeError("encoder output 'sentence_embedding' is not FLOAT");
            }
            if (info.GetElementCount() != dim) {
                return Status::InvalidDim("encoder returned unexpected embedding dimension");
            }

            const float* src = outputs[0].GetTensorData<float>();
            std::memcpy(out.data(), src, dim * sizeof(float));
            if (l2_normalize) L2Normalize(out);
            return Status::OkStatus();
        } catch (const Ort::Exception& e) {
            return Status::RuntimeError(std::string("ORT encoder inference failed: ") + e.what());
        }
    }
};

Embedder::Embedder(std::unique_ptr<Impl> impl) noexcept : impl_{std::move(impl)} {}

Embedder::~Embedder() = default;

Embedder::Embedder(Embedder&& other) noexcept            = default;
Embedder& Embedder::operator=(Embedder&& other) noexcept = default;

Result<Embedder> Embedder::Create(const EmbedderConfig& config) {
    if (config.intra_op_threads < 1) {
        return Status::InvalidArgument("EmbedderConfig.intra_op_threads must be >= 1");
    }
    if (config.inter_op_threads < 1) {
        return Status::InvalidArgument("EmbedderConfig.inter_op_threads must be >= 1");
    }
    if (config.max_tokens == 0) {
        return Status::InvalidArgument("EmbedderConfig.max_tokens must be > 0");
    }
    if (config.enable_profiling && config.profile_prefix.empty()) {
        return Status::InvalidArgument(
            "EmbedderConfig.profile_prefix must be non-empty when enable_profiling is true");
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(config.model_path, ec) || ec) {
        return Status::LoadError("encoder model not found: " + config.model_path.string());
    }

    TokenizerConfig tok_cfg{
        .model_path       = config.tokenizer_path,
        .max_tokens       = config.max_tokens,
        .intra_op_threads = 1,
    };
    auto tok_res = Tokenizer::Create(tok_cfg);
    if (!tok_res.Ok()) return tok_res.GetStatus();

    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(config.intra_op_threads);
        opts.SetInterOpNumThreads(config.inter_op_threads);
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (config.enable_profiling) opts.EnableProfiling(config.profile_prefix.c_str());

        Ort::Session session(detail::SharedOrtEnv(), config.model_path.c_str(), opts);

        auto dim_res = ValidateEncoderContract(session);
        if (!dim_res.Ok()) return dim_res.GetStatus();

        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        return Embedder(std::make_unique<Impl>(
            std::move(tok_res.Value()), std::move(session), std::move(mem_info), dim_res.Value(),
            config.max_tokens, config.l2_normalize, config.enable_profiling));
    } catch (const Ort::Exception& e) {
        return Status::LoadError(std::string("failed to load encoder model.onnx: ") + e.what());
    }
}

Status Embedder::Embed(std::string_view text, std::span<float> out) const {
    if (out.size() != impl_->dim) {
        return Status::InvalidDim("output span size (" + std::to_string(out.size()) +
                                  ") does not match embedding dim (" + std::to_string(impl_->dim) +
                                  ")");
    }

    auto raw_res = impl_->tokenizer.impl_->RunRaw(text);
    if (!raw_res.Ok()) { return raw_res.GetStatus(); }

    const auto&       raw_outputs = raw_res.Value();
    const auto        shape       = raw_outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    const std::size_t seq_len     = static_cast<std::size_t>(shape[1]);
    if (seq_len > impl_->max_tokens) {
        return Status::TokenLimitExceeded("prompt exceeds max_tokens limit (" +
                                          std::to_string(seq_len) + " > " +
                                          std::to_string(impl_->max_tokens) + ")");
    }

    return impl_->RunEncoder(raw_outputs.data(), kEncoderInputNames.size(), out);
}

Status Embedder::EmbedTokens(std::span<const std::int64_t> input_ids,
                             std::span<const std::int64_t> attention_mask,
                             std::span<const std::int64_t> token_type_ids,
                             std::span<float>              out) const {
    if (out.size() != impl_->dim) {
        return Status::InvalidDim("output span size (" + std::to_string(out.size()) +
                                  ") does not match embedding dim (" + std::to_string(impl_->dim) +
                                  ")");
    }
    if (input_ids.empty()) { return Status::InvalidArgument("input_ids must not be empty"); }
    if (attention_mask.size() != input_ids.size() || token_type_ids.size() != input_ids.size()) {
        return Status::InvalidArgument(
            "input_ids, attention_mask, and token_type_ids must have equal length");
    }
    if (input_ids.size() > impl_->max_tokens) {
        return Status::TokenLimitExceeded("token sequence exceeds max_tokens limit (" +
                                          std::to_string(input_ids.size()) + " > " +
                                          std::to_string(impl_->max_tokens) + ")");
    }

    const std::array<std::int64_t, 2> shape{1, static_cast<std::int64_t>(input_ids.size())};

    // ORT's `CreateTensor` takes a non-const pointer even for read-only session inputs;
    // ORT never mutates input tensors during `Session::Run()`.
    std::array<Ort::Value, 3> inputs{
        Ort::Value::CreateTensor<std::int64_t>(impl_->cpu_mem_info,
                                               const_cast<std::int64_t*>(input_ids.data()),
                                               input_ids.size(), shape.data(), shape.size()),
        Ort::Value::CreateTensor<std::int64_t>(impl_->cpu_mem_info,
                                               const_cast<std::int64_t*>(attention_mask.data()),
                                               attention_mask.size(), shape.data(), shape.size()),
        Ort::Value::CreateTensor<std::int64_t>(impl_->cpu_mem_info,
                                               const_cast<std::int64_t*>(token_type_ids.data()),
                                               token_type_ids.size(), shape.data(), shape.size()),
    };

    return impl_->RunEncoder(inputs.data(), inputs.size(), out);
}

const Tokenizer& Embedder::GetTokenizer() const noexcept { return impl_->tokenizer; }
std::size_t      Embedder::Dim() const noexcept { return impl_->dim; }
std::size_t      Embedder::MaxTokens() const noexcept { return impl_->max_tokens; }

std::string Embedder::EndProfiling() const {
    if (!impl_->profiling_enabled) return {};
    Ort::AllocatorWithDefaultOptions allocator;
    const auto                       path = impl_->session.EndProfilingAllocated(allocator);
    return std::string(path.get());
}

}  // namespace strix::embed
