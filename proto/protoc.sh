#!/usr/bin/env bash
# Vendor a protoc executable with port version based on builtin-baseline hash
# at engine/vcpkg.json.
set -euo pipefail

log() { echo "[INFO] $*" >&2; }
die() { echo "[ERROR] $*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${STRIX_REPO_ROOT:-$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)}"  # strix/
cd "$REPO_ROOT"

command -v curl >/dev/null 2>&1 || die "curl missing"
command -v unzip >/dev/null 2>&1 || die "unzip missing"

VCPKG_JSON="$REPO_ROOT/engine/vcpkg.json"
[[ -f "$VCPKG_JSON" ]] || die "$VCPKG_JSON not found"

BASELINE_HASH=$(grep -oP '"builtin-baseline"\s*:\s*"\K[a-f0-9]{40}' "$VCPKG_JSON") \
    || die "Could not find builtin-baseline in $VCPKG_JSON"

fetch_protobuf_version() {
    local hash="$1"
    local local_vcpkg="$REPO_ROOT/engine/external/vcpkg"
    local local_baseline="$local_vcpkg/versions/baseline.json"

    local raw_version=""
    if [[ -f "$local_baseline" ]]; then
        local local_head
        local_head="${VCPKG_COMMIT:-$(git -C "$local_vcpkg" rev-parse HEAD 2>/dev/null || true)}"
        if [[ "$local_head" == "$hash" ]]; then
            log "Reading baseline.json from local vcpkg checkout ($hash)"
            raw_version="$(python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
print(data["default"]["protobuf"]["baseline"])
' "$local_baseline")" || die "Failed to parse local $local_baseline"
        fi
    fi

    if [[ -z "$raw_version" ]]; then
        local url="https://raw.githubusercontent.com/microsoft/vcpkg/${hash}/versions/baseline.json"
        log "Fetching baseline.json from GitHub ($hash)"
        raw_version="$(curl -fsSL "$url" | python3 -c '
import json, sys
data = json.load(sys.stdin)
print(data["default"]["protobuf"]["baseline"])
')" || die "Failed to fetch/parse vcpkg baseline.json at commit ${hash}. Is the hash valid and reachable?"
    fi

    # Strip vcpkg-internal revision suffix (e.g. "33.4.0#1" -> "33.4.0").
    clean_version="${raw_version%%#*}"
    # Strip language major version (e.g. "6.33.4" -> "33.4").
    echo "${clean_version#*.}"
}

TARGET_VERSION="$(fetch_protobuf_version "$BASELINE_HASH")"
log "Baseline protobuf port version: $TARGET_VERSION"

resolve_protoc_release_tag() {
    local version="$1"
    local candidates=("v${version}")
    [[ "$version" == *.0 ]] && candidates+=("v${version%.0}")

    local curl_args=(-fsSL -o /dev/null -w '%{http_code}')
    if [[ -n "${GITHUB_TOKEN:-}" ]]; then
        curl_args+=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
    fi

    local tag http_code
    for tag in "${candidates[@]}"; do
        http_code="$(curl "${curl_args[@]}" \
            "https://api.github.com/repos/protocolbuffers/protobuf/releases/tags/${tag}" || true)"
        if [[ "$http_code" == "200" ]]; then
            echo "$tag"
            return 0
        fi
    done
    die "Could not resolve protobuf release tag for version $version"
}

VENDOR_DIR="$REPO_ROOT/tools/protoc"
PROTOC_BIN="$VENDOR_DIR/bin/protoc"
CURRENT_VERSION=""
if [[ -x "$PROTOC_BIN" ]]; then
    CURRENT_VERSION="$("$PROTOC_BIN" --version | awk '{print $2}')"
fi

if [[ "$CURRENT_VERSION" == "$TARGET_VERSION" ]]; then
    log "protoc $TARGET_VERSION already installed"
else
    log "Installing protoc $TARGET_VERSION (current: '${CURRENT_VERSION:-none}')"

    RELEASE_TAG="$(resolve_protoc_release_tag "$TARGET_VERSION")"
    log "Resolved release tag: $RELEASE_TAG"

    ARCHIVE="protoc-${TARGET_VERSION}-linux-x86_64.zip"
    mkdir -p "$VENDOR_DIR"
    curl -fsSL -o "/tmp/$ARCHIVE" \
        "https://github.com/protocolbuffers/protobuf/releases/download/${RELEASE_TAG}/${ARCHIVE}" \
        || die "Failed to download $ARCHIVE from tag $RELEASE_TAG"

    rm -rf "${VENDOR_DIR:?}/bin" "$VENDOR_DIR/include"
    unzip -q "/tmp/$ARCHIVE" -d "$VENDOR_DIR" 'bin/protoc' 'include/*'
    rm -f "/tmp/$ARCHIVE"
    chmod +x "$PROTOC_BIN"

    INSTALLED_VERSION="$("$PROTOC_BIN" --version | awk '{print $2}')"
    [[ "$INSTALLED_VERSION" == "$TARGET_VERSION" ]] \
        || die "What?: installed '$INSTALLED_VERSION', expected '$TARGET_VERSION'."
    log "Installed protoc $INSTALLED_VERSION at $PROTOC_BIN"
fi

log "protoc ready at $PROTOC_BIN"
