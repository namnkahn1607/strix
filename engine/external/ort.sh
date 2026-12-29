#!/usr/bin/env bash
set -euo pipefail

log() { echo "[INFO] $*" >&2; }
die() { echo "[ERROR] $*" >&2; exit 1; }

REPO_ROOT="${STRIX_REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # strix/
PROJECT_ROOT="$REPO_ROOT/engine"
cd "$PROJECT_ROOT"

ORT_SRC_DIR="$REPO_ROOT/engine/external/onnxruntime"

(
    cd "$ORT_SRC_DIR"
    ./build.sh \
        --cmake_generator Ninja \
        --config Release \
        --build_shared_lib \
        --parallel "${ORT_PARALLEL:-4}" \
        --target onnxruntime \
        --skip_tests \
        --skip_submodule_sync \
        --compile_no_warning_as_error \
        --use_extensions \
        --cmake_extra_defines \
            CMAKE_CXX_FLAGS="-Wno-error -O3" \
            CMAKE_C_FLAGS="-Wno-error -O3" \
            onnxruntime_BUILD_UNIT_TESTS=OFF \
            onnxruntime_ENABLE_PYTHON=OFF \
            onnxruntime_USE_TELEMETRY=OFF \
            onnxruntime_ENABLE_TRAINING=OFF \
) || die "Build failed"

log "Harvesting artifacts & headers"
ORT_HARVEST_DIR="$PROJECT_ROOT/ort"
mkdir -p "$ORT_HARVEST_DIR/lib" "$ORT_HARVEST_DIR/include"
cp -a "$ORT_SRC_DIR"/build/Linux/Release/libonnxruntime.so* "$ORT_HARVEST_DIR/lib/"
cp -a "$ORT_SRC_DIR"/include/onnxruntime/core/session/. "$ORT_HARVEST_DIR/include/"

if [[ -n "${ORT_COMMIT:-}" ]]; then
    ORT_ACTUAL_COMMIT="$ORT_COMMIT"
else
    ORT_ACTUAL_COMMIT="$(git -C "$ORT_SRC_DIR" rev-parse HEAD)"
fi
ORT_BUILT_MARKER="$ORT_HARVEST_DIR/.ort-commit"
echo "$ORT_ACTUAL_COMMIT" > "$ORT_BUILT_MARKER"

if git -C "$ORT_SRC_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$ORT_SRC_DIR" clean -fdx
else
    rm -rf "$ORT_SRC_DIR/build"
fi
log "onnxruntime ready"
