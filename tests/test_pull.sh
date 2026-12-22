#!/bin/sh
# kepler pull: local copy, no re-download, GGUF check, dry-run mapping.
# Usage: tests/test_pull.sh [path/to/kepler]
set -eu

kepler=${1:-./tools/kepler}
tmp=$(mktemp -d 2>/dev/null || mktemp -d -t kepler-pull)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

printf 'GGUF' > "$tmp/good.gguf"
dd if=/dev/zero bs=1024 count=4 >> "$tmp/good.gguf" 2>/dev/null

"$kepler" pull "file://$tmp/good.gguf" --dir "$tmp/out" >/dev/null
cmp "$tmp/good.gguf" "$tmp/out/good.gguf"

"$kepler" pull "file://$tmp/good.gguf" --dir "$tmp/out" | grep -q "already exists"

printf 'NOPE' > "$tmp/bad.gguf"
dd if=/dev/zero bs=64 count=1 >> "$tmp/bad.gguf" 2>/dev/null
if "$kepler" pull "file://$tmp/bad.gguf" --dir "$tmp/bad" >/dev/null 2>&1; then
    echo "test_pull: bad magic was accepted" >&2
    exit 1
fi
test ! -e "$tmp/bad/bad.gguf"

"$kepler" pull qwen3.5-0.8b --dry-run | grep -q 'Qwen3.5-0.8B-Q4_K_M.gguf'
"$kepler" pull qwen3.5-0.8b --dry-run | grep -q 'mmproj-Qwen3.5-0.8B-F16.gguf'
"$kepler" pull qwen3.5-4b --dry-run | grep -q 'mmproj-Qwen3.5-4B-F16.gguf'
"$kepler" pull hf:owner/repo/sub/file.gguf --dry-run | grep -q 'huggingface.co/owner/repo/resolve/main/sub/file.gguf'
"$kepler" pull owner/repo/sub/file.gguf --dry-run | grep -q 'huggingface.co/owner/repo/resolve/main/sub/file.gguf'
"$kepler" pull 'https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/blob/main/Qwen_Qwen3.5-2B-Q4_K_M.gguf' --dry-run | grep -q 'huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/main/Qwen_Qwen3.5-2B-Q4_K_M.gguf'
"$kepler" pull 'https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/main/Qwen_Qwen3.5-2B-Q4_K_M.gguf' --dry-run | grep -q 'huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/main/Qwen_Qwen3.5-2B-Q4_K_M.gguf'
if "$kepler" pull 'https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF' --dry-run >"$tmp/page.out" 2>&1; then
    echo "test_pull: model page URL was accepted as a file" >&2
    exit 1
fi
grep -q 'model page' "$tmp/page.out"
if "$kepler" pull bare-file-name.gguf --dry-run >"$tmp/bare.out" 2>&1; then
    echo "test_pull: bare file name was accepted" >&2
    exit 1
fi
grep -q 'bare file name is not enough' "$tmp/bare.out"

echo "test_pull: all checks passed"
