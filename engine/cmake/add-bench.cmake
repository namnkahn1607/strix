# cmake/add-bench.cmake

function(add_module_bench NAME)
    cmake_parse_arguments(ARG "" "" "SOURCES;DEPS;DEFINES" ${ARGN})
    if(NOT ARG_SOURCES)
        message(FATAL_ERROR "[add-bench] SOURCES not specified")
    endif()

    set(target ${NAME}_bench)
    add_executable(${target} ${ARG_SOURCES})
    target_link_libraries(${target} PRIVATE engine_options benchmark::benchmark)
    if(ARG_DEPS)
        target_link_libraries(${target} PRIVATE ${ARG_DEPS})
    endif()
    if(ARG_DEFINES)
        target_compile_definitions(${target} PRIVATE ${ARG_DEFINES})
    endif()
endfunction()
