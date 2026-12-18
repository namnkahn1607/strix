# CI and Toolchain

## Toolchain
C++20, Go 1.27, Python 3.12. Ubuntu 24.04 LTS (WSL2 dev, EC2), native LLVM 18.

## Libraries
gRPC/protobuf, ONNX Runtime, Google Test, Google Benchmark.

## Build
- CMake presets; vcpkg as a submodule pinned to an exact baseline commit.
- ONNX Runtime from a pinned shallow submodule plus a documented compatibility patch series (specifically for Clang 18).

Limitations: third-party builds have no sanitizer instrumentation; manual version bumps.

## Tests
Sequential and concurrent correctness groups. TSan is mandatory for every lock-free structure.

## CI
Matrix: Debug + ASan/UBSan; TSan; Release + benchmark regression. Plus `clang-tidy`, benchmark trend tracking.

## Benchmarking
- Certification target: AWS `c7i.xlarge` (4 vCPU / 8 GiB). WSL2 is used for regression detection only.
- Internal target: 50 ms P99 at 1000 QPS. Not to be published as an absolute claim (traffic dependent).
