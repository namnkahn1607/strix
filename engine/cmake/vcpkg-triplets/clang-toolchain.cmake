# cmake/vcpkg-triplets/clang-toolchain.cmake

set(CMAKE_C_COMPILER "clang")
set(CMAKE_CXX_COMPILER "clang++")
set(CMAKE_EXE_LINKER_FLAGS "-fuse-ld=lld")
