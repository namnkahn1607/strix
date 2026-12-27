#pragma once

#include <onnxruntime_cxx_api.h>

namespace strix::embed::detail {

// Process-wide `Ort::Env` shared across all sessions.
inline Ort::Env& SharedOrtEnv() {
    static Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "strix_embed"};
    return env;
}

}  // namespace strix::embed::detail
