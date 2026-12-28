add_module_bench(embed
    SOURCES
        bench_fixture.cpp
        embed_bench.cpp
    DEPS
        engine_embed
    DEFINES
        STRIX_MODELS_DIR="${CMAKE_SOURCE_DIR}/models")
