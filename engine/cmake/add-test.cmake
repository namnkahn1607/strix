# cmake/add-test.cmake

function(add_module_test NAME)
    cmake_parse_arguments(ARG "" "" "SOURCES;DEPS;DEFINES" ${ARGN})
    if(NOT ARG_SOURCES)
        message(FATAL_ERROR "[add-test] SOURCES not specified")
    endif()

    set(target ${NAME}_test)
    add_executable(${target} ${ARG_SOURCES})
    target_link_libraries(${target} PRIVATE engine_options GTest::gtest_main)
    if(ARG_DEPS)
        target_link_libraries(${target} PRIVATE ${ARG_DEPS})
    endif()
    if(ARG_DEFINES)
        target_compile_definitions(${target} PRIVATE ${ARG_DEFINES})
    endif()

    gtest_discover_tests(${target})
endfunction()
