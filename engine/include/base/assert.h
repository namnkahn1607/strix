#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace strix::detail {

[[noreturn, gnu::cold, gnu::noinline]] inline void AssertFail(const char* file, int line,
                                                              const char* expr) noexcept {
    std::fprintf(stderr, "FATAL [%s:%d] Assert failed: %s\n", file, line, expr);
    std::fflush(stderr);
    std::abort();
}

[[noreturn, gnu::cold, gnu::noinline, gnu::format(printf, 4, 5)]] inline void AssertFail(
    const char* file, int line, const char* expr, const char* fmt, ...) noexcept {
    std::fprintf(stderr, "FATAL [%s:%d] Assert failed: %s: ", file, line, expr);
    std::va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    std::abort();
}

}  // namespace strix::detail

#define ASSERT(cond, ...)                                                                      \
    do {                                                                                       \
        if (!(cond)) [[unlikely]] {                                                            \
            ::strix::detail::AssertFail(__FILE__, __LINE__, #cond __VA_OPT__(, ) __VA_ARGS__); \
        }                                                                                      \
    } while (false)
