cmake_minimum_required(VERSION 3.28)

option(STRIX_BUILD_BENCHMARKS "Build benchmarks" ON)
if(STRIX_BUILD_BENCHMARKS)
    list(APPEND VCPKG_MANIFEST_FEATURES "benchmarks")
endif()

project(strix_engine VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(STRIX_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
option(STRIX_BUILD_TESTS "Build tests" ON)
set(STRIX_MARCH "native" CACHE STRING "Target CPU architecture passed to -march=")

add_library(engine_options INTERFACE)
target_compile_options(engine_options INTERFACE
    "$<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic;-Wshadow;-Wconversion>"
    "$<$<CXX_COMPILER_ID:Clang>:-Wunreachable-code>")
if(STRIX_MARCH)
    target_compile_options(engine_options INTERFACE
        "$<$<CXX_COMPILER_ID:GNU,Clang>:-march=${STRIX_MARCH}>")
endif()
if(STRIX_WARNINGS_AS_ERRORS)
    target_compile_options(engine_options INTERFACE "$<$<CXX_COMPILER_ID:GNU,Clang>:-Werror>")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

add_subdirectory(src)
if(STRIX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(STRIX_BUILD_BENCHMARKS)
    add_subdirectory(bench)
endif()

if(CMAKE_EXPORT_COMPILE_COMMANDS AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    file(CREATE_LINK "${CMAKE_BINARY_DIR}/compile_commands.json"
                     "${CMAKE_SOURCE_DIR}/compile_commands.json" SYMBOLIC)
endif()
