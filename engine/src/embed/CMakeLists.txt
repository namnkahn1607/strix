set(ORT_ROOT "${CMAKE_SOURCE_DIR}/ort")
if(NOT EXISTS "${ORT_ROOT}/lib/libonnxruntime.so")
    message(FATAL_ERROR "[embed] libonnxruntime.so not found under ${ORT_ROOT}/lib")
endif()

add_library(ONNXRuntime SHARED IMPORTED GLOBAL)
set_target_properties(ONNXRuntime PROPERTIES
    IMPORTED_LOCATION "${ORT_ROOT}/lib/libonnxruntime.so"
    INTERFACE_INCLUDE_DIRECTORIES "${ORT_ROOT}/include"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${ORT_ROOT}/include")

add_module(embed
    SOURCES
        tokenizer.cpp
        embedder.cpp
    DEPS_PRIVATE
        ONNXRuntime)
