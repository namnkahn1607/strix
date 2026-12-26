#pragma once

#include <unistd.h>

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strix::detail {

// Half the Linux's atomic write limit `4096` keeps the whole `AssertFail` frame staying safe
// within a single Linux stack guard page.
inline constexpr std::size_t kAssertBufSize = 2048;

struct AssertBuf {
    char        data[kAssertBufSize];
    std::size_t len       = 0;
    bool        truncated = false;

    [[gnu::format(printf, 2, 0)]] void AppendV(const char* fmt, std::va_list args) noexcept {
        if (truncated || len >= kAssertBufSize - 1) {
            truncated = true;
            return;
        }
        const auto rem = kAssertBufSize - len;
        const int  n   = std::vsnprintf(data + len, rem, fmt, args);
        if (n < 0) return;
        if (static_cast<std::size_t>(n) >= rem) {
            len       = kAssertBufSize - 1;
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
            std::memcpy(data + kAssertBufSize - kTruncSuffixLen, kTruncSuffix, kTruncSuffixLen);
            len = kAssertBufSize;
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

[[noreturn, gnu::cold, gnu::noinline]] inline void AssertFail(const char* file, int line,
                                                              const char* expr) noexcept {
    AssertBuf buf;
    buf.Append("FATAL [%s:%d] Assert failed: %s\n", file, line, expr);
    buf.FinishAndWriteStderr();
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline, gnu::format(printf, 4, 5)]] inline void AssertFail(
    const char* file, int line, const char* expr, const char* fmt, ...) noexcept {
    AssertBuf buf;
    buf.Append("FATAL [%s:%d] Assert failed: %s: ", file, line, expr);
    std::va_list args;
    va_start(args, fmt);
    buf.AppendV(fmt, args);
    va_end(args);
    buf.FinishAndWriteStderr();
    std::abort();
}

}  // namespace strix::detail

#define ASSERT(cond, ...)                                                                      \
    do {                                                                                       \
        if (!(cond)) [[unlikely]] {                                                            \
            ::strix::detail::AssertFail(__FILE__, __LINE__, #cond __VA_OPT__(, ) __VA_ARGS__); \
        }                                                                                      \
    } while (false)
