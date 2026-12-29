# syntax=docker/dockerfile:1

FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        cmake \
        curl \
        git \
        jq \
        lld \
        ninja-build \
        perl \
        pkg-config \
        python3 \
        tar \
        unzip \
        zip \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /uvx /usr/local/bin/

# --- Stage: ORT source + build ---
FROM base AS ort-builder

ARG ORT_COMMIT
ARG ORT_PARALLEL=4

RUN test -n "${ORT_COMMIT}" || { echo "ORT_COMMIT build arg is required" >&2; exit 1; } \
    && git init /src/engine/external/onnxruntime \
    && git -C /src/engine/external/onnxruntime remote add origin https://github.com/microsoft/onnxruntime.git \
    && git -C /src/engine/external/onnxruntime fetch --depth 1 origin "${ORT_COMMIT}" \
    && git -C /src/engine/external/onnxruntime checkout --detach FETCH_HEAD

COPY engine/external/ort.sh /src/engine/external/ort.sh

RUN STRIX_REPO_ROOT=/src ORT_PARALLEL="${ORT_PARALLEL}" bash /src/engine/external/ort.sh

# --- Stage: vcpkg checkout + bootstrap (shared by vcpkg-builder and protoc-builder) ---
FROM base AS vcpkg-src

ARG VCPKG_COMMIT
ENV VCPKG_DISABLE_METRICS=1

RUN test -n "${VCPKG_COMMIT}" || { echo "VCPKG_COMMIT build arg is required" >&2; exit 1; } \
    && git init /opt/strix/vcpkg \
    && git -C /opt/strix/vcpkg remote add origin https://github.com/microsoft/vcpkg.git \
    && git -C /opt/strix/vcpkg fetch --depth 1 origin "${VCPKG_COMMIT}" \
    && git -C /opt/strix/vcpkg checkout --detach FETCH_HEAD \
    && /opt/strix/vcpkg/bootstrap-vcpkg.sh -disableMetrics

# --- Stage: vcpkg static dependencies ---
FROM vcpkg-src AS vcpkg-builder

ARG VCPKG_MAX_CONCURRENCY=4

COPY engine/vcpkg.json /src/engine/vcpkg.json
COPY engine/cmake/toolchains /src/engine/cmake/toolchains
COPY engine/cmake/vcpkg-triplets /src/engine/cmake/vcpkg-triplets

WORKDIR /src/engine
RUN VCPKG_MAX_CONCURRENCY="${VCPKG_MAX_CONCURRENCY}" \
    VCPKG_BINARY_SOURCES=clear \
    /opt/strix/vcpkg/vcpkg install \
        --vcpkg-root=/opt/strix/vcpkg \
        --x-install-root=/opt/strix/vcpkg_installed \
        --overlay-triplets=/src/engine/cmake/vcpkg-triplets \
        --triplet=x64-linux-clang \
        --host-triplet=x64-linux-host \
        --x-feature=benchmarks \
        --clean-after-build

# --- Stage: vendored protoc ---
FROM base AS protoc-builder

ARG VCPKG_COMMIT

COPY engine/vcpkg.json /src/engine/vcpkg.json
COPY proto/protoc.sh /src/proto/protoc.sh
COPY --from=vcpkg-src /opt/strix/vcpkg/versions/baseline.json /src/engine/external/vcpkg/versions/baseline.json

RUN --mount=type=secret,id=github_token,required=false \
    if [ -s /run/secrets/github_token ]; then \
        export GITHUB_TOKEN="$(cat /run/secrets/github_token)"; \
    fi \
    && STRIX_REPO_ROOT=/src VCPKG_COMMIT="${VCPKG_COMMIT}" bash /src/proto/protoc.sh

# --- Final CI runtime image ---
FROM base AS ci

COPY --from=ort-builder /src/engine/ort /opt/strix/ort
COPY --from=vcpkg-builder /opt/strix/vcpkg_installed /opt/strix/vcpkg_installed
COPY --from=vcpkg-src /opt/strix/vcpkg/.vcpkg-root /opt/strix/vcpkg/.vcpkg-root
COPY --from=vcpkg-src /opt/strix/vcpkg/scripts /opt/strix/vcpkg/scripts
COPY --from=protoc-builder /src/tools/protoc /opt/strix/protoc
