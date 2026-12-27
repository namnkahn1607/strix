#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="$MODELS_DIR/manifest.json"

CHECK_ONLY=0
FILTER_MODEL=""

usage() {
    cat <<'EOF'
Usage: fetch.sh [--check] [--model <name>]

Options:
  --check          Verify existing files against manifest.json without downloading.
  --model <name>   Only process the given model (matches dir name or full repo).
  -h, --help       Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            shift
            ;;
        --model)
            [[ $# -ge 2 ]] || { echo "[ERROR] --model requires an argument" >&2; exit 2; }
            FILTER_MODEL="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

for cmd in jq curl; do
    command -v "$cmd" >/dev/null 2>&1 || { echo "[ERROR] Missing required tool: $cmd" >&2; exit 1; }
done

[[ -f "$MANIFEST" ]] || { echo "[ERROR] Manifest not found: $MANIFEST" >&2; exit 1; }

CURRENT_TMP=""
cleanup() {
    if [[ -n "$CURRENT_TMP" ]]; then
        rm -f "$CURRENT_TMP"
    fi
}
trap cleanup EXIT INT TERM

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

matched_any=0
failed=0

while IFS=$'\t' read -r repo revision remote local_path expected_sha; do
    model_dir="${repo##*/}"

    if [[ -n "$FILTER_MODEL" && "$FILTER_MODEL" != "$model_dir" && "$FILTER_MODEL" != "$repo" ]]; then
        continue
    fi
    matched_any=1

    if [[ -z "$repo" || -z "$revision" || -z "$remote" || -z "$local_path" || ! "$expected_sha" =~ ^[0-9a-fA-F]{64}$ ]]; then
        echo "[ERROR] Invalid manifest entry for repo='$repo' local='$local_path'" >&2
        exit 1
    fi
    if [[ "$local_path" == /* || "$local_path" == *".."* ]]; then
        echo "[ERROR] Unsafe local path in manifest: $local_path" >&2
        exit 1
    fi

    expected_sha="${expected_sha,,}"
    dest="$MODELS_DIR/$model_dir/$local_path"
    rel="$model_dir/$local_path"

    if [[ -f "$dest" ]]; then
        actual_sha="$(sha256_of "$dest")"
        if [[ "$actual_sha" == "$expected_sha" ]]; then
            echo "[SKIP] $rel"
            continue
        fi
        if [[ "$CHECK_ONLY" -eq 1 ]]; then
            echo "[FAIL] $rel (sha256 mismatch)" >&2
            echo "       expected: $expected_sha" >&2
            echo "       actual:   $actual_sha" >&2
            failed=1
            continue
        fi
        echo "[WARN] $rel sha256 mismatch (expected $expected_sha, got $actual_sha) — re-downloading" >&2
    elif [[ "$CHECK_ONLY" -eq 1 ]]; then
        echo "[MISS] $rel" >&2
        failed=1
        continue
    fi

    url="https://huggingface.co/${repo}/resolve/${revision}/${remote}"
    mkdir -p "$(dirname -- "$dest")"
    tmp="${dest}.part"
    CURRENT_TMP="$tmp"

    curl_args=(-fL --retry 3 --retry-delay 2 -o "$tmp")
    if [[ -n "${HF_TOKEN:-}" ]]; then
        curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi

    echo "[FETCH] $rel <- $url"
    curl "${curl_args[@]}" "$url"

    actual_sha="$(sha256_of "$tmp")"
    if [[ "$actual_sha" != "$expected_sha" ]]; then
        echo "[ERROR] SHA256 mismatch after download for $rel" >&2
        echo "        url:      $url" >&2
        echo "        expected: $expected_sha" >&2
        echo "        actual:   $actual_sha" >&2
        rm -f "$tmp"
        CURRENT_TMP=""
        exit 1
    fi

    mv -f "$tmp" "$dest"
    CURRENT_TMP=""
    echo "[OK] $rel"
done < <(
    jq -er '
        .[] | .repo as $repo | .revision as $rev | .files[]
        | [$repo, $rev, .remote, .local, .sha256]
        | @tsv
    ' "$MANIFEST"
)

if [[ "$matched_any" -eq 0 ]]; then
    if [[ -n "$FILTER_MODEL" ]]; then
        echo "[ERROR] Model '$FILTER_MODEL' not found in $MANIFEST" >&2
    else
        echo "[ERROR] No files listed in $MANIFEST" >&2
    fi
    exit 1
fi

exit "$failed"
