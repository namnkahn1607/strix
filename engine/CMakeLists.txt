cmake_minimum_required(VERSION 3.28)
project(strix_engine VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

option(ENGINE_WARNING_AS_ERRORS "Treat warnings as errors" OFF)

set(PUBLIC_HEADER_ROOT "${PROJECT_SOURCE_DIR}/include")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(add-module)

add_library(engine_options INTERFACE)
set(GCC_CLANG_WARNINGS -march=x86-64-v3 -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
set(CLANG_ONLY_WARNINGS -Wunreachable-code)
target_compile_options(engine_options INTERFACE
    "$<$<CXX_COMPILER_ID:GNU,Clang>:${GCC_CLANG_WARNINGS}>"
    "$<$<CXX_COMPILER_ID:Clang>:${CLANG_ONLY_WARNINGS}>")
if(ENGINE_WARNING_AS_ERRORS)
    target_compile_options(engine_options INTERFACE "$<$<CXX_COMPILER_ID:GNU,Clang>:-Werror>")
endif()

add_subdirectory(src)

if(CMAKE_EXPORT_COMPILE_COMMANDS)
    file(CREATE_LINK "${CMAKE_BINARY_DIR}/compile_commands.json"
                     "${CMAKE_SOURCE_DIR}/compile_commands.json" SYMBOLIC)
endif()
