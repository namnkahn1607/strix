cmake_minimum_required(VERSION 3.28)
project(strix_engine VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)

add_library(engine_options INTERFACE)
target_compile_options(engine_options INTERFACE
    "-march=x86-64-v3 -Wall -Wextra -Wpedantic -Wshadow -Wconversion"
    "$<$<CXX_COMPILER_ID:Clang>:-Wunreachable-code>")
if(WARNINGS_AS_ERRORS)
    target_compile_options(engine_options INTERFACE "-Werror")
endif()

add_subdirectory(src)

if(CMAKE_EXPORT_COMPILE_COMMANDS)
    file(CREATE_LINK "${CMAKE_BINARY_DIR}/compile_commands.json"
                     "${CMAKE_SOURCE_DIR}/compile_commands.json" SYMBOLIC)
endif()
