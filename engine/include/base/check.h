#pragma once

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strix::base::detail {

[[noreturn, gnu::cold, gnu::noinline]] inline void CheckFail(const char* file, int line,
                                                             const char* expr) noexcept {
    std::fprintf(stderr, "FATAL [%s:%d] Check failed: %s\n", file, line, expr);
    std::fflush(stderr);
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline, gnu::format(printf, 4, 5)]] inline void CheckFail(
    const char* file, int line, const char* expr, const char* fmt, ...) noexcept {
    std::fprintf(stderr, "FATAL [%s:%d] Check failed: %s: ", file, line, expr);
    std::va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline]] inline void PCheckFail(const char* file, int line,
                                                              const char* expr, int err) noexcept {
    std::fprintf(stderr, "FATAL [%s:%d] Check failed: %s: %s (errno=%d)\n", file, line, expr,
                 std::strerror(err), err);
    std::fflush(stderr);
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline, gnu::format(printf, 5, 6)]] inline void PCheckFail(
    const char* file, int line, const char* expr, int err, const char* fmt, ...) noexcept {
    std::fprintf(stderr, "FATAL [%s:%d] Check failed: %s: ", file, line, expr);
    std::va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fprintf(stderr, ": %s (errno=%d)\n", std::strerror(err), err);
    std::fflush(stderr);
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
