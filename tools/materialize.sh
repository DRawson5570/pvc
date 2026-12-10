#!/usr/bin/env bash
# Fetch the pinned upstream llama.cpp and apply the PVC patch series in order.
# Usage: tools/materialize.sh [NEW_SOURCE_DIRECTORY]   (default: src/llama.cpp)
set -euo pipefail
release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dest=${1:-"$release/src/llama.cpp"}
if (( $# > 1 )) || [[ -e "$dest" || -L "$dest" ]]; then
    echo "Usage: materialize.sh [new-source-directory]" >&2
    exit 2
fi
pin=$(cat "$release/pins/llama.cpp")
[[ "$pin" =~ ^[0-9a-f]{40}$ ]]
mkdir -p -- "$(dirname -- "$dest")"
work=$(mktemp -d -- "$(dirname -- "$dest")/.pvc-source-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
git -C "$work" init --quiet
git -C "$work" fetch --quiet --depth 1 "${LLAMA_UPSTREAM:-https://github.com/ggml-org/llama.cpp.git}" "$pin"
git -C "$work" checkout --quiet --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$pin"
while read -r patch; do
    [[ -z "$patch" || "$patch" == \#* ]] && continue
    # git am keeps each patch's author, date and message as a commit.
    GIT_COMMITTER_NAME="PVC materialize" GIT_COMMITTER_EMAIL="materialize@example.invalid" \
        git -C "$work" am --quiet --whitespace=nowarn "$release/patches/$patch"
done < "$release/patches/series"
mv -T -- "$work" "$dest"
trap - EXIT
echo "Prepared llama.cpp at $pin with $(git -C "$dest" rev-list --count "$pin"..HEAD) PVC patches."
