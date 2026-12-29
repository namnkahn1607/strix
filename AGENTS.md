# Strix

A high-performance semantic cache proxy for LLMs: a [Gateway](gateway/cmd/main.go) written in
**Go 1.27** and an [Engine](engine/src/main.cpp) written in **C++20** talking gRPC/Protobuf over
a Unix domain socket. The full contract lies at `proto/strix/ipc/cache.proto`.
