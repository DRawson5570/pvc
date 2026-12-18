#!/usr/bin/env bash
# Experimental single-slot reference profile. Run on a dedicated host only.
set -euo pipefail
umask 077
if [[ $# != 3 && $# != 4 ]]; then
    echo "Usage: $0 LLAMA_SERVER FIRST_MODEL_SHARD DSPARK_GGUF [PRIVATE_PAGE_DIRECTORY]" >&2
    exit 2
fi
server=$1
model=$2
draft=$3
[[ -f "$server" && -x "$server" && -s "$model" && -s "$draft" ]] || {
    echo 'Check server, model and draft paths.' >&2; exit 2;
}
# This profile uses logical CUDA devices 0 through 3 and dedicated CPU cores.
unset GGML_CUDA_P2P LLAMA_PVC_DIR LLAMA_PVC_MAX_TOKENS LLAMA_PVC_AUTO_PREAMBLE
unset LLAMA_PVC_PREAMBLE_SHA256 LLAMA_PVC_AUX_SHA256
export GGML_CUDA_GRAPHS_BELOW_AMPERE=1
export R11_SPARSE=1 R11_PIN=1 R12_VIEW=1 R22_MASK=15
export R28=1 R28_THRESHOLD=12 R28_RESERVE_MB=1800 R28_NO_CAPS=1 R34=1 R37=1
export RSI_SHAPECACHE=1 RSI_HCPRE_ANYDEV=1
# Pipeline builds keep the same command line as the combined build.
# Opt in explicitly. Preserve logical device order, especially DSpark on CUDA2.
case "${WREN_PREFILL_PIPE:-0}" in
    0) ;;
    1)
        [[ $# == 4 ]] || { echo "Pipeline mode requires a PVC store." >&2; exit 2; }
        export WREN_PREFILL_PIPE=1
        export WREN_PREFILL_PIPE_SLOTS="${WREN_PREFILL_PIPE_SLOTS:-4}"
        export WREN_PREFILL_PIPE_SAFETY_MIB="${WREN_PREFILL_PIPE_SAFETY_MIB:-512}"
        export WREN_F32_RESERVE_MIB="${WREN_F32_RESERVE_MIB:-1792}"
        export WREN_MOE_CEILINGS_MIB="${WREN_MOE_CEILINGS_MIB:-12032,14336,8832,14976}"
        ;;
    *) echo 'Use WREN_PREFILL_PIPE=0 or 1.' >&2; exit 2 ;;
esac
if [[ $# == 4 ]]; then
    [[ -d "$4" && ! -L "$4" && -O "$4" && $(stat -c %a -- "$4") == 700 ]] || {
        echo 'Use a private directory owned by this user with mode 0700.' >&2; exit 2;
    }
    export LLAMA_PVC_DIR="$(realpath -- "$4")"
    export LLAMA_PVC_MAX_TOKENS=1048576 LLAMA_PVC_AUTO_PREAMBLE=1
fi
exec "$server" -m "$model" -c 4096 --parallel 1 -ngl 99 \
    --n-cpu-moe 40 --moe-cache-cpu-share 0.94 -ts 12,15,9,15 --moe-cache-mib 52224 \
    -md "$draft" --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0.55 \
    --spec-draft-device CUDA2 --spec-draft-ngl 99 -fa on --jinja \
    -t 20 --cpu-range 0-19 --cpu-strict 1 -tb 20 --cpu-range-batch 0-19 --cpu-strict-batch 1 \
    --timeout 7200 -b 256 -ub 24 --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 0 \
    --no-context-shift --host 127.0.0.1 --port 18098 --alias ds41-turbo -lv 4
