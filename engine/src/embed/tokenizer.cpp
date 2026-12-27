#include <cstring>
#include <string>

#include "ort_env.h"
#include "tokenizer_internal.h"

namespace strix::embed {

namespace {

Status ValidateTokenizerContract(const Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;

    if (session.GetInputCount() != detail::kTokenizerInputNames.size()) {
        return Status::LoadError("tokenizer must have exactly 1 input ('text')");
    }
    const auto input_name = session.GetInputNameAllocated(0, allocator);
    if (std::string_view(input_name.get()) != detail::kTokenizerInputNames[0]) {
        return Status::LoadError(std::string("unexpected tokenizer input name: ") +
                                 input_name.get());
    }
    const auto input_type = session.GetInputTypeInfo(0);
    const auto input_info = input_type.GetTensorTypeAndShapeInfo();
    if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
        return Status::LoadError("tokenizer input 'text' must be STRING tensor");
    }

    if (session.GetOutputCount() != detail::kTokenizerOutputNames.size()) {
        return Status::LoadError(
            "tokenizer must have exactly 3 outputs "
            "('input_ids', 'attention_mask', 'token_type_ids')");
    }
    for (std::size_t i = 0; i < detail::kTokenizerOutputNames.size(); ++i) {
        const auto out_name = session.GetOutputNameAllocated(i, allocator);
        if (std::string_view(out_name.get()) != detail::kTokenizerOutputNames[i]) {
            return Status::LoadError(std::string("unexpected tokenizer output name: ") +
                                     out_name.get());
        }
        const auto out_type = session.GetOutputTypeInfo(i);
        const auto out_info = out_type.GetTensorTypeAndShapeInfo();
        if (out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            return Status::LoadError(std::string("tokenizer output '") + out_name.get() +
                                     "' must be INT64 tensor");
        }
    }

    return Status::OkStatus();
}

Result<TokenizedInput> CopyOutputs(const std::vector<Ort::Value>& outputs, std::size_t max_tokens,
                                   bool check_limit) {
    const auto        shape   = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    const std::size_t seq_len = static_cast<std::size_t>(shape[1]);

    if (check_limit && seq_len > max_tokens) {
        return Status::TokenLimitExceeded("prompt exceeds max_tokens limit (" +
                                          std::to_string(seq_len) + " > " +
                                          std::to_string(max_tokens) + ")");
    }

    TokenizedInput out;
    const auto*    ids_ptr  = outputs[0].GetTensorData<std::int64_t>();
    const auto*    mask_ptr = outputs[1].GetTensorData<std::int64_t>();
    const auto*    type_ptr = outputs[2].GetTensorData<std::int64_t>();

    out.input_ids.assign(ids_ptr, ids_ptr + seq_len);
    out.attention_mask.assign(mask_ptr, mask_ptr + seq_len);
    out.token_type_ids.assign(type_ptr, type_ptr + seq_len);
    return out;
}

}  // namespace

Result<std::vector<Ort::Value>> Tokenizer::Impl::RunRaw(std::string_view text) const {
    try {
        Ort::AllocatorWithDefaultOptions  allocator;
        const std::array<std::int64_t, 1> shape{1};
        Ort::Value input_tensor = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(),
                                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING);
        char*      buf          = input_tensor.GetResizedStringTensorElementBuffer(0, text.size());
        if (!text.empty()) { std::memcpy(buf, text.data(), text.size()); }

        auto outputs =
            session.Run(Ort::RunOptions{nullptr}, detail::kTokenizerInputNames.data(),
                        &input_tensor, detail::kTokenizerInputNames.size(),
                        detail::kTokenizerOutputNames.data(), detail::kTokenizerOutputNames.size());
        if (outputs.size() != detail::kTokenizerOutputNames.size()) {
            return Status::RuntimeError("tokenizer returned unexpected number of output tensors");
        }

        std::int64_t expected_seq_len = -1;
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (!outputs[i].IsTensor()) {
                return Status::RuntimeError("tokenizer output is not a tensor");
            }
            const auto info = outputs[i].GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                return Status::RuntimeError("tokenizer output tensor is not INT64");
            }
            const auto out_shape = info.GetShape();
            if (out_shape.size() != 2 || out_shape[0] != 1 || out_shape[1] < 0) {
                return Status::RuntimeError("tokenizer output tensor must have shape [1, seq_len]");
            }
            if (i == 0) {
                expected_seq_len = out_shape[1];
            } else if (out_shape[1] != expected_seq_len) {
                return Status::RuntimeError("tokenizer output tensors have mismatched seq_len");
            }
        }

        return outputs;
    } catch (const Ort::Exception& e) {
        return Status::RuntimeError(std::string("ORT tokenizer inference failed: ") + e.what());
    }
}

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) noexcept : impl_{std::move(impl)} {}

Tokenizer::~Tokenizer() = default;

Tokenizer::Tokenizer(Tokenizer&& other) noexcept            = default;
Tokenizer& Tokenizer::operator=(Tokenizer&& other) noexcept = default;

Result<Tokenizer> Tokenizer::Create(const TokenizerConfig& config) {
    if (config.max_tokens == 0) {
        return Status::InvalidArgument("TokenizerConfig.max_tokens must be > 0");
    }
    if (config.intra_op_threads < 1) {
        return Status::InvalidArgument("TokenizerConfig.intra_op_threads must be >= 1");
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(config.model_path, ec) || ec) {
        return Status::LoadError("tokenizer model not found: " + config.model_path.string());
    }

    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(config.intra_op_threads);
        opts.SetInterOpNumThreads(1);
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.EnableOrtCustomOps();

        Ort::Session session(detail::SharedOrtEnv(), config.model_path.c_str(), opts);

        const Status contract = ValidateTokenizerContract(session);
        if (!contract.Ok()) return contract;

        return Tokenizer(std::make_unique<Impl>(std::move(session), config.max_tokens));
    } catch (const Ort::Exception& e) {
        return Status::LoadError(std::string("failed to load tokenizer.onnx: ") + e.what());
    }
}

Result<TokenizedInput> Tokenizer::Encode(std::string_view text) const {
    auto raw = impl_->RunRaw(text);
    if (!raw.Ok()) return raw.GetStatus();
    return CopyOutputs(raw.Value(), impl_->max_tokens, /*check_limit=*/true);
}

Result<TokenizedInput> Tokenizer::EncodeUnchecked(std::string_view text) const {
    auto raw = impl_->RunRaw(text);
    if (!raw.Ok()) return raw.GetStatus();
    return CopyOutputs(raw.Value(), impl_->max_tokens, /*check_limit=*/false);
}

std::size_t Tokenizer::MaxTokens() const noexcept { return impl_->max_tokens; }

}  // namespace strix::embed
