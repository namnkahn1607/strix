# cmake/protoc.cmake

if(NOT DEFINED Protobuf_VERSION)
    message(FATAL_ERROR "[protoc] Protobuf_VERSION is not defined")
endif()

execute_process(COMMAND git rev-parse --show-toplevel
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE STRIX_REPO_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _strix_git_result)
if(NOT _strix_git_result EQUAL 0)
    message(FATAL_ERROR "[protoc] Could not resolve repository root")
endif()

# Step 1. Locate the executable
find_program(PROTOC_EXEC protoc PATHS "${STRIX_REPO_ROOT}/tools/protoc/bin" NO_DEFAULT_PATH)
if(NOT PROTOC_EXEC)
    message(FATAL_ERROR "[protoc] Binary executable not found")
endif()

# Step 2. Ensure vendored protoc matches vcpkg's Protobuf_VERSION
execute_process(COMMAND ${PROTOC_EXEC} --version
    OUTPUT_VARIABLE _protoc_version_output
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _protoc_version_result)
if(NOT _protoc_version_result EQUAL 0)
    message(FATAL_ERROR "[protoc] Failed to run ${PROTOC_EXEC} --version")
endif()

string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" _protoc_actual_version "${_protoc_version_output}")
if(NOT _protoc_actual_version)
    message(FATAL_ERROR "[protoc] Could not parse version from '${_protoc_version_output}'")
endif()

if(NOT "${_protoc_actual_version}" VERSION_EQUAL "${Protobuf_VERSION}")
    message(FATAL_ERROR "[protoc] Version mismatch: ${PROTOC_EXEC} reports 
            ${_protoc_actual_version}, but vcpkg Protobuf is ${Protobuf_VERSION}")
endif()

message(STATUS "[protoc] Using protoc ${_protoc_actual_version}")
