#!/usr/bin/env bash
set -euo pipefail

log()  { echo "[INFO] $*" >&2; }
warn() { echo "[WARN] $*" >&2; }
die()  { echo "[ERROR] $*" >&2; exit 1; }

REPO_ROOT="$(git rev-parse --show-toplevel)"  # strix/
PROJECT_ROOT="$REPO_ROOT/engine"
cd "$PROJECT_ROOT"

log "Applying Clang 18.1.3 compatibility patch series"
ORT_PATCH_DIR="$PROJECT_ROOT/vendor/patches/onnxruntime"
shopt -s nullglob
patches=("$ORT_PATCH_DIR"/*.diff)
shopt -u nullglob

if [[ ${#patches[@]} -eq 0 ]]; then
    warn "No patches found at $ORT_PATCH_DIR. Skipping patch"
else
    ORT_SRC_DIR="$PROJECT_ROOT/vendor/onnxruntime"
    for p in "${patches[@]}"; do
        git -C "$ORT_SRC_DIR" apply --check "$p" || die "Patch $p failed"
    done
    for p in "${patches[@]}"; do
        git -C "$ORT_SRC_DIR" apply "$p"
    done
fi

log "Building onnxruntime. Might take a while..."
(
    cd "$ORT_SRC_DIR"
    export CC=/usr/bin/clang
    export CXX=/usr/bin/clang++
    ./build.sh \
        --cmake_generator Ninja \
        --config Release \
        --build_shared_lib \
        --parallel 4 \
        --target onnxruntime \
        --skip_tests \
        --skip_submodule_sync \
        --compile_no_warning_as_error \
        --use_extensions \
        --cmake_extra_defines \
            CMAKE_CXX_FLAGS="-Wno-error -O3 -march=x86-64-v3" \
            CMAKE_C_FLAGS="-Wno-error -O3 -march=x86-64-v3" \
            onnxruntime_BUILD_UNIT_TESTS=OFF \
            onnxruntime_ENABLE_PYTHON=OFF \
            onnxruntime_USE_TELEMETRY=OFF \
            onnxruntime_ENABLE_TRAINING=OFF \
) || die "Build failed."

log "Harvesting artifacts & headers"
ORT_HARVEST_DIR="$PROJECT_ROOT/ort"
mkdir -p "$ORT_HARVEST_DIR/lib" "$ORT_HARVEST_DIR/include"
cp -a "$ORT_SRC_DIR"/build/Linux/Release/libonnxruntime.so* "$ORT_HARVEST_DIR/lib/"
cp -a "$ORT_SRC_DIR"/include/onnxruntime/core/session/. "$ORT_HARVEST_DIR/include/"

ORT_ACTUAL_COMMIT="$(git -C "$ORT_SRC_DIR" rev-parse HEAD)"
ORT_BUILT_MARKER="$ORT_HARVEST_DIR/.ort-commit"
echo "$ORT_ACTUAL_COMMIT" > "$ORT_BUILT_MARKER"

git -C "$ORT_SRC_DIR" reset --hard HEAD
git -C "$ORT_SRC_DIR" clean -fdx
log "onnxruntime ready"
