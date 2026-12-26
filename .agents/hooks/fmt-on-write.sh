#!/usr/bin/env bash
# PostToolUse: format the files just modified usign clang-format / gofmt.
set -u
trap 'printf "{}\n"' EXIT

log() { echo "$*" >&2; }
die() { echo "$*" >&2; exit 0; }

command -v gofmt >/dev/null 2>&1 || die "gofmt missing"
command -v clang-format >/dev/null 2>&1 || die "clang-format missing"
command -v jq >/dev/null 2>&1 || die "jq missing"
command -v realpath >/dev/null 2>&1 || die "realpath missing"

payload=$(cat)
err=$(jq -r '.error // ""' <<<"$payload" 2>/dev/null)
[ -z "$err" ] || exit 0

name=$(jq -r '.toolCall.name // ""' <<<"$payload" 2>/dev/null)
raw=$(jq -r '.toolCall.args.Path // ""' <<<"$payload" 2>/dev/null)
[ -n "$raw" ] || die "no Path for tool '$name' (schema drift?)"

conv=$(jq -r '.conversationId // "unknown"' <<<"$payload" 2>/dev/null)
conv=${conv//[^A-Za-z0-9-]/_}
mapfile -t roots < <(jq -r '.workspacePaths[]?' <<<"$payload" 2>/dev/null)
if [ "${#roots[@]}" -eq 0 ]; then
    # fallback: git top level
    roots=("$(git -C "$(dirname "$raw")" rev-parse --show-toplevel 2>/dev/null || true)")
fi

# Relative paths are taken relative to the first workspace root.
case "$raw" in /*) ;; *) raw="${roots[0]:-.}/$raw"; log "relative path resolved: $raw" ;; esac

# Canonicalize then require it to sit inside a workspace root.
file=$(realpath -m -- "$raw") || exit 0
root=""
for r in "${roots[@]}"; do
    [ -n "$r" ] || continue
    rr=$(realpath -m -- "$r")
    case "$file" in "$rr"/*) root=$rr; break ;; esac
done
[ -n "$root" ] || die "outside workspace, skipped: $file"
[ -f "$file" ] || exit 0
case "/${file#"$root"/}" in */.git/*|*/build/*|*/external/*|*/tools/*) exit 0 ;; esac

before=$(cksum <"$file")
case "$file" in
    *.go)
        command -v gofmt >/dev/null || exit 0
        gofmt -w "$file" >&2 ;;
    *.c|*.cc|*.cpp|*.cxx|*.h|*.hh|*.hpp|*.hxx)
        command -v clang-format >/dev/null || exit 0
        # No fallback to LLVM style: without .clang-format, do nothing.
        clang-format -i --style=file --fallback-style=none "$file" >&2 ;;
    *) exit 0 ;;
esac
after=$(cksum <"$file")
if [ "$before" != "$after" ]; then
    d="${TMPDIR:-/tmp}/agy-refmt-$(id -u)"
    mkdir -p "$d" && printf '%s\n' "$file" >> "$d/$conv"
fi
exit 0
