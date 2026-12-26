# cmake/toolchains/linux-clang.cmake
# vcpkg chainload toolchain for Linux x86-64 using Clang.

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)

if(DEFINED Z_VCPKG_ROOT_DIR)
    include("${Z_VCPKG_ROOT_DIR}/scripts/toolchains/linux.cmake")
elseif(DEFINED _VCPKG_ROOT_DIR)
    include("${_VCPKG_ROOT_DIR}/scripts/toolchains/linux.cmake")
else()
    include("${CMAKE_CURRENT_LIST_DIR}/../../external/vcpkg/scripts/toolchains/linux.cmake")
endif()
