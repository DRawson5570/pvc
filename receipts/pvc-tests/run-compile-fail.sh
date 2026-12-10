#!/usr/bin/env bash
# Chunk-compile failure test with THROWAWAY fault-injected builds (inject-old = series before this
# round, inject-new = this round). Neither binary is shipped; see README.
set -uo pipefail
B=~/pvc-fix2-20261209; R=$B/receipts/compile-fail
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf
mkdir -p $R; cd $R
{ date -Is
  for arm in old new; do
    C=$B/inject-$arm/bin; P=$([ $arm = old ] && echo 18971 || echo 18972)
    echo "== arm $arm ($(git -C $B/src-inject-$arm log -1 --format=%h) + injection)"; git -C $B/src-inject-$arm diff | sed 's/^/   /'
    rm -rf store-$arm; install -d -m 700 store-$arm
    LLAMA_PVC_DIR=$R/store-$arm LLAMA_PVC_PREALLOC_CELLS=8192 LLAMA_PVC_CHUNK_SIZE=256 \
      timeout 1500 $C/llama-server -m $M --host 127.0.0.1 --port $P -c 1024 -np 1 -t 20 > server-$arm.log 2>&1 &
    SP=$!; echo "server pid $SP"
    for i in $(seq 900); do curl -sf http://127.0.0.1:$P/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
    python3 $B/compile_fail.py http://127.0.0.1:$P $SP $R/result-$arm.json
    if kill -0 $SP 2>/dev/null; then kill -TERM $SP; fi
    wait $SP; echo "server exit $?"
    grep -E "PVC chunk|could not allocate|GGML_ASSERT|batch_rendered|PVC saved|PVC save|release|abort" server-$arm.log | cut -c1-260 | head -20
    ls -la store-$arm | sed "s#$HOME#~#"
  done
  date -Is; echo CFDONE; } > run.log 2>&1
