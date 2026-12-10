#!/usr/bin/env bash
# Robustness checks with the release CPU build (same tests as the fix round, plus a non-string name)
set -uo pipefail
R5=~/pvc-release-build-20261209/r5; R=$R5/pvc-tests/out; T=$R5/pvc/tools; C=$R5/cpu/bin
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf
mkdir -p $R; cd $R
{ date -Is; git -C $R5/pvc/src/llama.cpp log -1 --format="source (materialized) commit %H tree %T"
  sha256sum $C/llama-server $C/libllama.so.0.* $C/libllama-server-impl.so | sed "s#$HOME#~#"
  echo "== one server: session paths, /pvc arguments, malformed pages, symlinked sidecar"
  rm -rf store-main; install -d -m 700 store-main
  LLAMA_PVC_DIR=$R/store-main LLAMA_PVC_PREALLOC_CELLS=8192 $C/llama-server -m $M --host 127.0.0.1 --port 18962 \
      -c 4096 -np 1 -t 20 > main-server.log 2>&1 &
  SP=$!; echo "server pid $SP"
  for i in $(seq 900); do curl -sf http://127.0.0.1:18962/health > /dev/null && break; sleep 1; done
  python3 $T/check_session_paths.py --store $R/store-main --url http://127.0.0.1:18962 > paths.log 2>&1; echo "paths exit $?"; tail -1 paths.log
  python3 $R5/pvc-tests/tests.py http://127.0.0.1:18962 $R/store-main $SP $R/main-server.log $R > tests.log 2>&1; echo "tests exit $?"; cat tests.log
  echo "== non-string name"
  for b in "{\"name\": 5}" "{\"name\": [\"a\"]}" "{\"name\": null}"; do echo "save $b -> $(curl -s -o /dev/null -w %{http_code} -X POST http://127.0.0.1:18962/pvc/save -H Content-Type:application/json -d "$b")"; echo "load $b -> $(curl -s -o /dev/null -w %{http_code} -X POST http://127.0.0.1:18962/pvc/load -H Content-Type:application/json -d "$b")"; done
  echo "health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18962/health)"
  ls -la store-main | sed "s#$HOME#~#"
  kill -TERM $SP; wait $SP; echo "server exit $?"
  date -Is; echo RUNDONE; } > run.log 2>&1
