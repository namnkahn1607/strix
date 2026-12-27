find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
include(protoc)

set(PROTO_NAME "cache")
set(PROTO_DIR "${STRIX_REPO_ROOT}/proto/strix/ipc")
set(PROTO_FILE "${PROTO_DIR}/${PROTO_NAME}.proto")
set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GRPC_PLUGIN_EXEC "$<TARGET_FILE:gRPC::grpc_cpp_plugin>")

file(MAKE_DIRECTORY ${PROTO_GEN_DIR})

add_custom_command(
    OUTPUT
        "${PROTO_GEN_DIR}/${PROTO_NAME}.pb.cc" "${PROTO_GEN_DIR}/${PROTO_NAME}.pb.h"
        "${PROTO_GEN_DIR}/${PROTO_NAME}.grpc.pb.cc" "${PROTO_GEN_DIR}/${PROTO_NAME}.grpc.pb.h"
    COMMAND ${PROTOC_EXEC}
    ARGS --grpc_out="${PROTO_GEN_DIR}" --cpp_out="${PROTO_GEN_DIR}"
         --plugin=protoc-gen-grpc="${GRPC_PLUGIN_EXEC}" -I "${PROTO_DIR}" "${PROTO_FILE}"
    DEPENDS "${PROTO_FILE}" "${PROTOC_EXEC}" gRPC::grpc_cpp_plugin
    COMMENT "Generating server-side gRPC stubs"
)

add_library(engine_contract STATIC
    "${PROTO_GEN_DIR}/${PROTO_NAME}.pb.cc" "${PROTO_GEN_DIR}/${PROTO_NAME}.grpc.pb.cc")
target_link_libraries(engine_contract PUBLIC gRPC::grpc++ protobuf::libprotobuf)
target_include_directories(engine_contract PUBLIC "${PROTO_GEN_DIR}")

add_module(server
    SOURCES
        service_impl.cpp
    DEPS_PUBLIC
        engine_contract)
