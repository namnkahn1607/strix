find_package(nlohmann_json CONFIG REQUIRED)

add_module_test(embed
    SOURCES
        embedder_test.cpp
    DEPS
        engine_embed
    DEFINES
        STRIX_MODELS_DIR="${CMAKE_SOURCE_DIR}/models")
