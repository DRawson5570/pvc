#!/usr/bin/env bash
# Stranger-pass build (fresh clone, README build) on the RTX 3080. README "Run: restart and recall", with the official ggml-org Q4_K_M (first split file) on the RTX 3080.
set -uo pipefail
W=/data/pvc-release-b4-20261209; cd $W
export LD_LIBRARY_PATH=$W/stranger-b:$W/cuda118
M=/data/models/qwen4-35b-a3b-ggmlorg/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
rm -rf ex-stranger-b && mkdir ex-stranger-b && cd ex-stranger-b
step(){ echo; echo "### $(date -Is) $*"; }
install -d -m 700 "$PWD/pvc-store"
start(){ LLAMA_PVC_DIR="$PWD/pvc-store" LLAMA_PVC_PREALLOC_CELLS=16384 setsid $W/stranger-b/llama-server \
  -m $M -c 4096 -np 1 --host 127.0.0.1 --port 8080 > server-$1.log 2>&1 & SP=$!
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; kill -0 $SP || { echo "server died"; tail server-$1.log; exit 1; }; done; echo "server $1 healthy pid $SP"; }
step "start (README command)"; start run1
step "python3 tools/session_example.py remember"; python3 $W/session_example.py remember; echo "rc=$?"; until grep -q "PVC saved" server-run1.log; do sleep 1; done
step "stop (SIGINT) and start again"; kill -INT $SP; wait $SP 2>/dev/null; ls -l pvc-store; start run2
step "python3 tools/session_example.py recall"; python3 $W/session_example.py recall; echo "rc=$?"
step "check_session_paths"; python3 $W/check_session_paths.py --store "$PWD/pvc-store" --url http://127.0.0.1:8080; echo "rc=$?"
ls -l pvc-store; kill -INT $SP; wait $SP 2>/dev/null
step "PVC lines, run 2"; /usr/bin/grep PVC server-run2.log | cut -c1-240
/usr/bin/grep -E "model params|file size|general.name|split" server-run1.log | head -8
echo EXAMPLE DONE
