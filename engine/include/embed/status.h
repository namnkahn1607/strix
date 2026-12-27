#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/assert.h"

namespace strix::embed {

enum class ErrorCode : std::uint8_t {
    kOk = 0,
    kInvalidArgument,
    kTokenLimitExceeded,
    kInvalidDim,
    kLoadError,
    kRuntimeError,
};

struct Status {
    ErrorCode   code = ErrorCode::kOk;
    std::string message;

    [[nodiscard]] bool Ok() const noexcept { return code == ErrorCode::kOk; }

    static Status OkStatus() { return {}; }
    static Status InvalidArgument(std::string msg) {
        return {ErrorCode::kInvalidArgument, std::move(msg)};
    }
    static Status TokenLimitExceeded(std::string msg) {
        return {ErrorCode::kTokenLimitExceeded, std::move(msg)};
    }
    static Status InvalidDim(std::string msg) { return {ErrorCode::kInvalidDim, std::move(msg)}; }
    static Status LoadError(std::string msg) { return {ErrorCode::kLoadError, std::move(msg)}; }
    static Status RuntimeError(std::string msg) {
        return {ErrorCode::kRuntimeError, std::move(msg)};
    }
};

template <typename T>
class Result {
public:
    Result(T value) noexcept(std::is_nothrow_move_constructible_v<T>) : value_(std::move(value)) {}

    Result(Status status) noexcept : status_(std::move(status)) {
        ASSERT(!status_.Ok(), "error Result must carry a non-OK Status");
    }

    [[nodiscard]] bool          Ok() const noexcept { return status_.Ok(); }
    [[nodiscard]] const Status& GetStatus() const noexcept { return status_; }

    [[nodiscard]] T& Value() & noexcept {
        ASSERT(Ok(), "Value() called on error Result: %s", status_.message.c_str());
        return *value_;
    }

    [[nodiscard]] const T& Value() const& noexcept {
        ASSERT(Ok(), "Value() called on error Result: %s", status_.message.c_str());
        return *value_;
    }

    [[nodiscard]] T&& Value() && noexcept {
        ASSERT(Ok(), "Value() called on error Result: %s", status_.message.c_str());
        return std::move(*value_);
    }

private:
    Status           status_;
    std::optional<T> value_;
};

}  // namespace strix::embed
