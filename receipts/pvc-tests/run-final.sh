#!/usr/bin/env bash
# PVC fix round 2: functional checks with the CPU build (see README)
set -uo pipefail
B=~/pvc-fix2-20261209; R=$B/receipts/final; T=$B/tools; C=$B/final-cpu/bin
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf
mkdir -p $R; cd $R
{ date -Is; git -C $B/src-final log -1 --format="source commit %H tree %T"
  sha256sum $C/llama-server $C/libllama.so.0.* $C/libllama-server-impl.so | sed "s#$HOME#~#"
  echo "== restart example"
  rm -rf store-restart; install -d -m 700 store-restart
  LLAMA_PVC_DIR=$R/store-restart LLAMA_PVC_PREALLOC_CELLS=8192 python3 $T/base_model_check.py restart --bin $C --model $M \
      --out $R/restart --port 18961 -c 4096 -np 1 -t 20; echo "restart exit $?"; ls -l store-restart | sed "s#$HOME#~#"
  echo "== one server: session paths, /pvc arguments, malformed pages, symlinked sidecar"
  rm -rf store-main; install -d -m 700 store-main
  LLAMA_PVC_DIR=$R/store-main LLAMA_PVC_PREALLOC_CELLS=8192 $C/llama-server -m $M --host 127.0.0.1 --port 18962 \
      -c 4096 -np 1 -t 20 > main-server.log 2>&1 &
  SP=$!; echo "server pid $SP"
  for i in $(seq 900); do curl -sf http://127.0.0.1:18962/health > /dev/null && break; sleep 1; done
  python3 $T/check_session_paths.py --store $R/store-main --url http://127.0.0.1:18962 > paths.log 2>&1; echo "paths exit $?"; tail -1 paths.log
  python3 $B/tests.py http://127.0.0.1:18962 $R/store-main $SP $R/main-server.log $R > tests.log 2>&1; echo "tests exit $?"; cat tests.log
  ls -la store-main | sed "s#$HOME#~#"
  kill -TERM $SP; wait $SP; echo "server exit $?"
  date -Is; echo RUNDONE; } > run.log 2>&1
