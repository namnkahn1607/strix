#!/usr/bin/env bash
# Generate Go protobuf and gRPC stubs using the vendored protoc and
# go.mod-pinned plugins.
set -euo pipefail

log() { echo "[INFO] $*" >&2; }
die() { echo "[ERROR] $*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${STRIX_REPO_ROOT:-$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)}"
GATEWAY_DIR="$REPO_ROOT/gateway"

command -v go >/dev/null 2>&1 || die "go missing"

"$REPO_ROOT/proto/protoc.sh"

PROTOC_BIN="$REPO_ROOT/tools/protoc/bin/protoc"
[[ -x "$PROTOC_BIN" ]] || die "protoc not executable at $PROTOC_BIN"

PLUGIN_DIR="$(mktemp -d)"
trap 'rm -rf "$PLUGIN_DIR"' EXIT

log "Building pinned protoc plugins from gateway/go.mod"
(
    cd "$GATEWAY_DIR"
    go build -o "$PLUGIN_DIR/protoc-gen-go" google.golang.org/protobuf/cmd/protoc-gen-go
    go build -o "$PLUGIN_DIR/protoc-gen-go-grpc" google.golang.org/grpc/cmd/protoc-gen-go-grpc
)

PROTO_ROOT="$REPO_ROOT/proto"
mapfile -t PROTO_FILES < <(find "$PROTO_ROOT" -type f -name '*.proto' | LC_ALL=C sort)
[[ ${#PROTO_FILES[@]} -gt 0 ]] || die "No .proto files found under $PROTO_ROOT"

PB_DIR="$GATEWAY_DIR/internal/pb"
mkdir -p "$PB_DIR"
find "$PB_DIR" -type f -name '*.pb.go' -delete

log "Generating Go stubs for ${#PROTO_FILES[@]} proto file(s)"
"$PROTOC_BIN" \
    --proto_path="$PROTO_ROOT" \
    --proto_path="$REPO_ROOT/tools/protoc/include" \
    --plugin="protoc-gen-go=$PLUGIN_DIR/protoc-gen-go" \
    --plugin="protoc-gen-go-grpc=$PLUGIN_DIR/protoc-gen-go-grpc" \
    --go_out="$GATEWAY_DIR" \
    --go_opt=module=strix \
    --go-grpc_out="$GATEWAY_DIR" \
    --go-grpc_opt=module=strix \
    "${PROTO_FILES[@]}"

log "Generated Go stubs in $PB_DIR"
