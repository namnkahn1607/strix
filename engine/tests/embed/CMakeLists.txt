find_package(nlohmann_json CONFIG REQUIRED)

add_module_test(embed
    SOURCES
        tokenizer_parity_test.cpp
        embedder_test.cpp
    DEPS
        engine_embed
        nlohmann_json::nlohmann_json
    DEFINES
        STRIX_MODELS_DIR="${CMAKE_SOURCE_DIR}/models")
