set(PUBLIC_HEADER_ROOT "${PROJECT_SOURCE_DIR}/include")

add_executable(strix_engine main.cpp)
target_link_libraries(strix_engine PRIVATE engine_options)
