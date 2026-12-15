#pragma once

#include <string.h>
#include <unistd.h>

#include <cerrno>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strix::base::detail {

// Half of Linux `PIPE_BUF` so a single `write()` stays atomic on pipes.
inline constexpr std::size_t kCheckBufSize = 2048;

inline const char* FormatErrno(int err) noexcept {
    const char* desc = ::strerrordesc_np(err);
    return desc != nullptr ? desc : "unknown error";
}

struct CheckBuf {
    char        data[kCheckBufSize];
    std::size_t len       = 0;
    bool        truncated = false;

    [[gnu::format(printf, 2, 0)]] void AppendV(const char* fmt, std::va_list args) noexcept {
        if (truncated || len >= kCheckBufSize - 1) {
            truncated = true;
            return;
        }
        const std::size_t rem = kCheckBufSize - len;
        const int         n   = std::vsnprintf(data + len, rem, fmt, args);
        if (n < 0) {
            return;
        }
        if (static_cast<std::size_t>(n) >= rem) {
            len       = kCheckBufSize - 1;
            truncated = true;
        } else {
            len += static_cast<std::size_t>(n);
        }
    }

    [[gnu::format(printf, 2, 3)]] void Append(const char* fmt, ...) noexcept {
        std::va_list args;
        va_start(args, fmt);
        AppendV(fmt, args);
        va_end(args);
    }

    void FinishAndWriteStderr() noexcept {
        if (truncated) {
            static constexpr char        kTruncSuffix[]  = "... [truncated]\n";
            static constexpr std::size_t kTruncSuffixLen = sizeof(kTruncSuffix) - 1;
            std::memcpy(data + kCheckBufSize - kTruncSuffixLen, kTruncSuffix, kTruncSuffixLen);
            len = kCheckBufSize;
        } else {
            data[len++] = '\n';
        }

        std::size_t written = 0;
        while (written < len) {
            const ssize_t n = ::write(STDERR_FILENO, data + written, len - written);
            if (n > 0) {
                written += static_cast<std::size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
    }
};

[[noreturn, gnu::cold, gnu::noinline]] inline void CheckFail(const char* file, int line,
                                                             const char* expr) noexcept {
    CheckBuf buf;
    buf.Append("FATAL [%s:%d] Check failed: %s", file, line, expr);
    buf.FinishAndWriteStderr();
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline, gnu::format(printf, 4, 5)]] inline void CheckFail(
    const char* file, int line, const char* expr, const char* fmt, ...) noexcept {
    CheckBuf buf;
    buf.Append("FATAL [%s:%d] Check failed: %s: ", file, line, expr);
    std::va_list args;
    va_start(args, fmt);
    buf.AppendV(fmt, args);
    va_end(args);
    buf.FinishAndWriteStderr();
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline]] inline void PCheckFail(const char* file, int line,
                                                              const char* expr, int err) noexcept {
    const char* errstr = FormatErrno(err);
    CheckBuf    buf;
    buf.Append("FATAL [%s:%d] Check failed: %s: %s (errno=%d)", file, line, expr, errstr, err);
    buf.FinishAndWriteStderr();
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline, gnu::format(printf, 5, 6)]] inline void PCheckFail(
    const char* file, int line, const char* expr, int err, const char* fmt, ...) noexcept {
    const char* errstr = FormatErrno(err);
    CheckBuf    buf;
    buf.Append("FATAL [%s:%d] Check failed: %s: ", file, line, expr);
    std::va_list args;
    va_start(args, fmt);
    buf.AppendV(fmt, args);
    va_end(args);
    buf.Append(": %s (errno=%d)", errstr, err);
    buf.FinishAndWriteStderr();
    std::abort();
}

}  // namespace strix::base::detail

// Runtime check macros (active in both Debug and Release builds).
#define STRIX_CHECK(cond, ...)                                                  \
    do {                                                                        \
        if (!(cond)) [[unlikely]] {                                             \
            ::strix::base::detail::CheckFail(__FILE__, __LINE__,                \
                                             #cond __VA_OPT__(, ) __VA_ARGS__); \
        }                                                                       \
    } while (false)

#define STRIX_PCHECK(cond, ...)                                                                \
    do {                                                                                       \
        if (!(cond)) [[unlikely]] {                                                            \
            const int strix_pcheck_errno_ = errno;                                             \
            ::strix::base::detail::PCheckFail(__FILE__, __LINE__, #cond,                       \
                                              strix_pcheck_errno_ __VA_OPT__(, ) __VA_ARGS__); \
        }                                                                                      \
    } while (false)
