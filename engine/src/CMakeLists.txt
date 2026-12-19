set(PUBLIC_HEADER_ROOT "${PROJECT_SOURCE_DIR}/include")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(add-module)

add_subdirectory(sync)
add_subdirectory(memcache)
add_subdirectory(vecindex)
add_subdirectory(server)

add_executable(strix_engine main.cpp)
target_link_libraries(strix_engine PRIVATE engine_options)
