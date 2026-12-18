#!/usr/bin/env bash
# Prepare a new, isolated source tree. Never patch a user's running server.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage() {
    echo "Usage: $0 {pvc|turbo|both|pipeline} NEW_SOURCE_DIRECTORY" >&2
    exit 2
}
[[ $# == 2 ]] || usage
mode=$1
dest=$2
case "$mode" in pvc|turbo|both|pipeline) ;; *) usage ;; esac
[[ -n "$dest" && ! -e "$dest" && ! -L "$dest" ]] || usage
pin=$(cat "$root/llama.cpp")
[[ "$pin" =~ ^[0-9a-f]{40}$ ]]
parent=$(dirname -- "$dest")
mkdir -p -- "$parent"
work=$(mktemp -d -- "$parent/.deepseek-build-XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
git -C "$work" init --quiet
git -C "$work" fetch --quiet --depth=1 "${LLAMA_UPSTREAM:-https://github.com/ggml-org/llama.cpp.git}" "$pin"
git -C "$work" checkout --quiet --detach FETCH_HEAD
[[ $(git -C "$work" rev-parse HEAD) == "$pin" ]]
apply_patch_file() {
    git -C "$work" apply --index "$root/patches/$1"
}
if [[ "$mode" != turbo ]]; then
    apply_patch_file 0001-ds41-pvc.patch
    apply_patch_file 0002-preamble.patch
    apply_patch_file 0003-auto-preamble.patch
fi
if [[ "$mode" != pvc ]]; then
    apply_patch_file 0004-m40-turbo.patch
fi
if [[ "$mode" == pipeline ]]; then
    apply_patch_file 0005-pipelined-prefill.patch
fi
git -C "$work" diff --cached --check
mv -Tn -- "$work" "$dest"
[[ ! -e "$work" ]]
trap - EXIT
echo "Prepared DeepSeek 4.1 ($mode) at $pin in $dest"
