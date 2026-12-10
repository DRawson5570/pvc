#!/usr/bin/env bash
# README "Run: restart and recall" on the CPU-only build (no GPU available): the README command without GPU flags.
set -uo pipefail
R=~/pvc-release-build-20261209/r6; cd $R/out
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf; BIN=$R/cpu/bin
rm -rf ex-cpu && mkdir ex-cpu && cd ex-cpu
step(){ echo; echo "### $(date -Is) $*"; }
install -d -m 700 "$PWD/pvc-store"
start(){ LLAMA_PVC_DIR="$PWD/pvc-store" LLAMA_PVC_PREALLOC_CELLS=16384 setsid $BIN/llama-server \
  -m $M -c 4096 -np 1 -t 20 --host 127.0.0.1 --port 8080 > server-$1.log 2>&1 & SP=$!
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; kill -0 $SP || { echo "server died"; tail server-$1.log; exit 1; }; done; echo "server $1 healthy pid $SP"; }
step "start (README command, CPU)"; start run1
step "python3 tools/session_example.py remember"; python3 $R/pvc/tools/session_example.py remember; echo "rc=$?"; until grep -q "PVC saved" server-run1.log; do sleep 1; done
step "stop (SIGINT) and start again"; kill -INT $SP; wait $SP 2>/dev/null; ls -l pvc-store | sed "s#$HOME#~#"; start run2
step "python3 tools/session_example.py recall"; python3 $R/pvc/tools/session_example.py recall; echo "rc=$?"
step "check_session_paths"; python3 $R/pvc/tools/check_session_paths.py --store "$PWD/pvc-store" --url http://127.0.0.1:8080; echo "rc=$?"
ls -l pvc-store | sed "s#$HOME#~#"; kill -INT $SP; wait $SP 2>/dev/null
step "PVC lines, run 2"; grep PVC server-run2.log | cut -c1-240
echo EXAMPLE DONE
