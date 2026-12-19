#!/usr/bin/env bash
# Fetch and verify HuggingFace model artifacts listed in models/manifest.toml.
set -euo pipefail

log()  { echo "[INFO] $*" >&2; }
warn() { echo "[WARN] $*" >&2; }
die()  { echo "[ERROR] $*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"  # strix/

MANIFEST="$REPO_ROOT/models/manifest.toml"
OUT_DIR="${STRIX_MODEL_DIR:-$REPO_ROOT/models/artifacts}"
HF_BASE_URL="${HF_BASE_URL:-https://huggingface.co}"
HF_BASE_URL="${HF_BASE_URL%/}"
VERIFY_ONLY=0
PIN_MODE=0
MODELS=()

ACTIVE_PART=""
cleanup() {
    if [[ -n "$ACTIVE_PART" && -e "$ACTIVE_PART" ]]; then
        rm -f -- "$ACTIVE_PART"
    fi
}
trap cleanup EXIT INT TERM

usage() {
    cat <<'EOF'
Usage: models/scripts/fetch.sh [OPTIONS] [MODEL_NAME...]

Fetch, verify, or pin upstream HuggingFace model artifacts defined in
models/manifest.toml. If no MODEL_NAME is given, all models in the manifest
are processed.

Options:
  --manifest <path>  Path to manifest.toml (default: <repo>/models/manifest.toml)
  --out-dir <path>   Artifacts root directory (default: $STRIX_MODEL_DIR or
                     <repo>/models/artifacts)
  --verify-only      Verify local upstream/ files against manifest SHA-256
                     offline (no network access)
  --pin              Resolve current 40-char HF commit SHA, download listed
                     files at that commit (reusing cached files whose revision
                     and SHA-256 already match), and record digests in manifest
  -h, --help         Show this help message and exit

Environment:
  STRIX_MODEL_DIR    Default artifacts root directory
  HF_BASE_URL        HuggingFace base URL (default: https://huggingface.co)
  HF_TOKEN           Optional bearer token for gated/private repositories
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --manifest)
            [[ $# -ge 2 ]] || die "--manifest requires a path"
            MANIFEST="$2"
            shift 2
            ;;
        --out-dir)
            [[ $# -ge 2 ]] || die "--out-dir requires a path"
            OUT_DIR="$2"
            shift 2
            ;;
        --verify-only)
            VERIFY_ONLY=1
            shift
            ;;
        --pin)
            PIN_MODE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                MODELS+=("$1")
                shift
            done
            ;;
        -*)
            die "Unknown option: $1 (try --help)"
            ;;
        *)
            MODELS+=("$1")
            shift
            ;;
    esac
done

if [[ "$VERIFY_ONLY" -eq 1 && "$PIN_MODE" -eq 1 ]]; then
    die "--verify-only and --pin are mutually exclusive"
fi

for tool in python3 sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || die "Required '$tool' not found"
done
if [[ "$VERIFY_ONLY" -eq 0 ]]; then
    command -v curl >/dev/null 2>&1 || die "Required 'curl' not found"
fi

python3 -c 'import sys, tomllib; assert sys.version_info >= (3, 12)' \
    || die "Python >= 3.12 with stdlib tomllib is required"

[[ -f "$MANIFEST" ]] || die "Manifest not found: $MANIFEST"

CURL_AUTH_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    CURL_AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

sha256_of() { sha256sum -- "$1" | awk '{print $1}'; }
is_hex40() { [[ "$1" =~ ^[0-9a-f]{40}$ ]] }
is_hex64() { [[ "$1" =~ ^[0-9a-f]{64}$ ]] }

# Validate that a manifest local path stays strictly relative inside upstream/.
validate_local_path() {
    local model="$1"
    local rel="$2"
    python3 - "$model" "$rel" <<'PY'
import posixpath, sys

model, rel = sys.argv[1], sys.argv[2]
if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
    sys.exit(f"[ERROR] {model}: invalid local path {rel!r} (must be safe relative path)")
parts = rel.split("/")
if any(p in ("", ".", "..") for p in parts):
    sys.exit(f"[ERROR] {model}: unsafe local path {rel!r} (contains traversal or empty segment)")
norm = posixpath.normpath(rel)
if norm != rel:
    sys.exit(f"[ERROR] {model}: non-normalized local path {rel!r}")
PY
}

list_manifest_models() {
    python3 - "$MANIFEST" <<'PY'
import sys, tomllib

with open(sys.argv[1], "rb") as f:
    data = tomllib.load(f)
models = data.get("models", {})
if not isinstance(models, dict) or not models:
    sys.exit("[ERROR] manifest contains no [models.*] entries")
for name in models:
    print(name)
PY
}

# Print JSON description of one model entry from the manifest.
read_model_json() {
    local model="$1"
    python3 - "$MANIFEST" "$model" <<'PY'
import json, sys, tomllib

manifest_path, model = sys.argv[1], sys.argv[2]
with open(manifest_path, "rb") as f:
    data = tomllib.load(f)
models = data.get("models", {})
if model not in models:
    sys.exit(f"[ERROR] Model '{model}' not found in {manifest_path}")
entry = models[model]
print(json.dumps({
    "repo": entry.get("repo", ""),
    "revision": entry.get("revision", ""),
    "files": entry.get("files", []),
}))
PY
}

# Resolve 40-char HF commit SHA from ${HF_BASE_URL}/api/models/${repo}.
resolve_hf_revision() {
    local repo="$1"
    local api_url="${HF_BASE_URL}/api/models/${repo}"
    local rev
    rev="$(curl -fsSL "${CURL_AUTH_ARGS[@]}" "$api_url" | python3 -c '
import json, re, sys
data = json.load(sys.stdin)
sha = data.get("sha", "")
if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
    sys.exit(f"[ERROR] Invalid or missing 40-char sha in HF API response: {sha!r}")
print(sha)
')" || die "Failed to resolve revision from $api_url"
    echo "$rev"
}

# Update revision and per-file sha256 values in manifest.toml while preserving
# comments and formatting, validating with tomllib before atomic replacement.
update_manifest_pin() {
    local model="$1"
    local revision="$2"
    local hashes_json="$3"
    python3 - "$MANIFEST" "$model" "$revision" "$hashes_json" <<'PY'
import json, os, re, stat, sys, tempfile, tomllib

manifest_path, model, revision, hashes = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])

with open(manifest_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

model_header_re = re.compile(r'^\s*\[\s*models\.(?:"([^"]+)"|([A-Za-z0-9_-]+))\s*\]\s*(?:#.*)?$')
files_header_re = re.compile(r'^\s*\[\[\s*models\.(?:"([^"]+)"|([A-Za-z0-9_-]+))\.files\s*\]\]\s*(?:#.*)?$')
any_header_re = re.compile(r'^\s*\[')
revision_re = re.compile(r'^(\s*revision\s*=\s*)"[^"]*"(.*)$')
local_re = re.compile(r'^\s*local\s*=\s*"([^"]+)"')
sha_re = re.compile(r'^(\s*sha256\s*=\s*)"[^"]*"(.*)$')

def header_model(match):
    return match.group(1) if match.group(1) is not None else match.group(2)

# Track table sections: ("model", name) | ("files", name) | ("other", None)
section = ("other", None)
updated_revision = False
updated_locals = set()

# Buffer each [[models."<name>".files]] block so key order (local vs sha256) does not matter.
out = []
i = 0
while i < len(lines):
    line = lines[i]
    m_files = files_header_re.match(line)
    if m_files:
        target = header_model(m_files)
        out.append(line)
        i += 1
        block = []
        while i < len(lines) and not any_header_re.match(lines[i]):
            block.append(lines[i])
            i += 1
        if target == model:
            block_local = None
            for bl in block:
                ml = local_re.match(bl)
                if ml:
                    block_local = ml.group(1)
                    break
            if block_local in hashes:
                new_block = []
                replaced = False
                for bl in block:
                    ms = sha_re.match(bl)
                    if ms and not replaced:
                        new_block.append(f'{ms.group(1)}"{hashes[block_local]}"{ms.group(2)}\n')
                        replaced = True
                    else:
                        new_block.append(bl)
                if not replaced:
                    sys.exit(f"[ERROR] {model}: missing sha256 field in [[models.\"{model}\".files]] for {block_local}")
                updated_locals.add(block_local)
                out.extend(new_block)
            else:
                out.extend(block)
        else:
            out.extend(block)
        section = ("other", None)
        continue

    m_model = model_header_re.match(line)
    if m_model:
        section = ("model", header_model(m_model))
        out.append(line)
        i += 1
        continue

    if any_header_re.match(line):
        section = ("other", None)
        out.append(line)
        i += 1
        continue

    if section == ("model", model):
        mr = revision_re.match(line)
        if mr:
            out.append(f'{mr.group(1)}"{revision}"{mr.group(2)}\n')
            updated_revision = True
            i += 1
            continue

    out.append(line)
    i += 1

if not updated_revision:
    sys.exit(f"[ERROR] {model}: could not find revision field in [models.\"{model}\"]")
missing_locals = set(hashes) - updated_locals
if missing_locals:
    sys.exit(f"[ERROR] {model}: could not update sha256 for: {sorted(missing_locals)}")

new_text = "".join(out)
parsed = tomllib.loads(new_text)
entry = parsed["models"][model]
if entry["revision"] != revision:
    sys.exit(f"[ERROR] {model}: post-edit validation failed for revision")
for f in entry["files"]:
    expected = hashes.get(f["local"])
    if expected is not None and f["sha256"] != expected:
        sys.exit(f"[ERROR] {model}: post-edit validation failed for {f['local']}")

manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
fd, tmp_path = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=manifest_dir)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
        tmpf.write(new_text)
    os.chmod(tmp_path, stat.S_IMODE(os.stat(manifest_path).st_mode))
    os.replace(tmp_path, manifest_path)
except Exception:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)
    raise
PY
}

# Emit NUL-delimited pairs: remote \0 local \0 sha256 \0
iter_files_nul() {
    local files_json="$1"
    python3 - "$files_json" <<'PY'
import json, sys

for f in json.loads(sys.argv[1]):
    for key in ("remote", "local", "sha256"):
        sys.stdout.write(f.get(key, ""))
        sys.stdout.write("\0")
PY
}

download_to_part() {
    local url="$1"
    local part="$2"
    ACTIVE_PART="$part"
    rm -f -- "$part"
    curl -fSL "${CURL_AUTH_ARGS[@]}" -o "$part" "$url" \
        || die "Download failed: $url"
}

process_model() {
    local model="$1"
    local model_json repo revision files_json
    model_json="$(read_model_json "$model")"
    repo="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["repo"])' "$model_json")"
    revision="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["revision"])' "$model_json")"
    files_json="$(python3 -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1])["files"]))' "$model_json")"

    [[ -n "$repo" ]] || die "$model: repo is empty in $MANIFEST"

    local model_dir="$OUT_DIR/$model"
    local upstream_dir="$model_dir/upstream"
    local derived_dir="$model_dir/derived"

    if [[ "$PIN_MODE" -eq 1 ]]; then
        local old_revision="$revision"
        log "[$model] Resolving latest revision for $repo"
        revision="$(resolve_hf_revision "$repo")"
        log "[$model] Pinning revision $revision"

        mkdir -p "$upstream_dir" "$derived_dir"
        local new_hashes_json="{}"
        local remote local_rel expected_sha
        while IFS= read -r -d '' remote && IFS= read -r -d '' local_rel && IFS= read -r -d '' expected_sha; do
            validate_local_path "$model" "$local_rel"
            local dest="$upstream_dir/$local_rel"
            mkdir -p "$(dirname "$dest")"
            local actual_sha=""
            if [[ "$old_revision" == "$revision" ]] && is_hex64 "$expected_sha" && [[ -f "$dest" ]]; then
                local cached_sha
                cached_sha="$(sha256_of "$dest")"
                if [[ "$cached_sha" == "$expected_sha" ]]; then
                    actual_sha="$cached_sha"
                    log "[$model] Pinned (cached) $local_rel ($actual_sha)"
                fi
            fi
            if [[ -z "$actual_sha" ]]; then
                local url="${HF_BASE_URL}/${repo}/resolve/${revision}/${remote}"
                local part="${dest}.part"
                log "[$model] Downloading $remote -> upstream/$local_rel"
                download_to_part "$url" "$part"
                actual_sha="$(sha256_of "$part")"
                mv -f -- "$part" "$dest"
                ACTIVE_PART=""
                log "[$model] Pinned $local_rel ($actual_sha)"
            fi
            new_hashes_json="$(python3 - "$new_hashes_json" "$local_rel" "$actual_sha" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
d[sys.argv[2]] = sys.argv[3]
print(json.dumps(d))
PY
)"
        done < <(iter_files_nul "$files_json")

        update_manifest_pin "$model" "$revision" "$new_hashes_json"
        log "[$model] Manifest updated"
        return 0
    fi

    # Normal fetch and --verify-only fail closed on unpinned manifests.
    if ! is_hex40 "$revision"; then
        die "$model: revision is not pinned to a 40-char HF commit SHA (got '${revision}'). Run: models/scripts/fetch.sh --pin $model"
    fi

    local remote local_rel expected_sha
    while IFS= read -r -d '' remote && IFS= read -r -d '' local_rel && IFS= read -r -d '' expected_sha; do
        validate_local_path "$model" "$local_rel"
        if ! is_hex64 "$expected_sha"; then
            die "$model: $local_rel sha256 is not a 64-char lowercase hex digest (got '${expected_sha}'). Run: models/scripts/fetch.sh --pin $model"
        fi
    done < <(iter_files_nul "$files_json")

    if [[ "$VERIFY_ONLY" -eq 1 ]]; then
        [[ -d "$upstream_dir" ]] || die "$model: missing directory $upstream_dir"
        while IFS= read -r -d '' remote && IFS= read -r -d '' local_rel && IFS= read -r -d '' expected_sha; do
            local dest="$upstream_dir/$local_rel"
            [[ -f "$dest" ]] || die "$model: missing file $dest"
            local actual_sha
            actual_sha="$(sha256_of "$dest")"
            [[ "$actual_sha" == "$expected_sha" ]] \
                || die "$model: SHA-256 mismatch for $local_rel (got $actual_sha, expected $expected_sha)"
            log "[$model] Verified $local_rel"
        done < <(iter_files_nul "$files_json")
        log "[$model] All files verified offline"
        return 0
    fi

    mkdir -p "$upstream_dir" "$derived_dir"
    while IFS= read -r -d '' remote && IFS= read -r -d '' local_rel && IFS= read -r -d '' expected_sha; do
        local dest="$upstream_dir/$local_rel"
        mkdir -p "$(dirname "$dest")"
        if [[ -f "$dest" ]]; then
            local cached_sha
            cached_sha="$(sha256_of "$dest")"
            if [[ "$cached_sha" == "$expected_sha" ]]; then
                log "[$model] Verified (cached) $local_rel"
                continue
            fi
            warn "[$model] Cached $local_rel hash mismatch (got $cached_sha, expected $expected_sha); re-fetching"
        fi

        local url="${HF_BASE_URL}/${repo}/resolve/${revision}/${remote}"
        local part="${dest}.part"
        log "[$model] Downloading $remote -> upstream/$local_rel"
        download_to_part "$url" "$part"
        local actual_sha
        actual_sha="$(sha256_of "$part")"
        if [[ "$actual_sha" != "$expected_sha" ]]; then
            rm -f -- "$part"
            ACTIVE_PART=""
            die "$model: SHA-256 mismatch for $local_rel (got $actual_sha, expected $expected_sha); existing destination untouched"
        fi
        mv -f -- "$part" "$dest"
        ACTIVE_PART=""
        log "[$model] Verified $local_rel"
    done < <(iter_files_nul "$files_json")

    log "[$model] Ready at $model_dir"
}

if [[ ${#MODELS[@]} -eq 0 ]]; then
    mapfile -t MODELS < <(list_manifest_models)
fi

for model in "${MODELS[@]}"; do
    process_model "$model"
done
