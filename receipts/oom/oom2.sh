#!/usr/bin/env bash
# Page store larger than the GPU, both failure points, release build (PVC_BIN), official model, RTX 3080 10 GB.
#  1) save path: LLAMA_PVC_PREALLOC_CELLS=2000000, the short README example turn.
#  2) compile path: same store size, a ~6,000-token prompt with LLAMA_PVC_CHUNK_SIZE=1024 so the prompt is compiled into
#     the page in chunks; the first chunk capture fails to allocate.
# Expect: an error naming LLAMA_PVC_PREALLOC_CELLS, no abort, the server keeps answering.
set -uo pipefail
W=/data/pvc-release-b4-20261209; cd $W
export LD_LIBRARY_PATH=$PVC_BIN:$W/cuda118
M=/data/models/qwen4-35b-a3b-ggmlorg/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
rm -rf oom2 && mkdir oom2 && cd oom2 && install -d -m 700 "$PWD/pvc-store"
echo "### $(date -Is) binary $(sha256sum $PVC_BIN/llama-server $PVC_BIN/libllama.so.0.3.0 $PVC_BIN/libllama-server-impl.so | awk "{print \$1}" | paste -sd" ")"
LLAMA_PVC_DIR="$PWD/pvc-store" LLAMA_PVC_PREALLOC_CELLS=2000000 LLAMA_PVC_CHUNK_SIZE=1024 setsid $PVC_BIN/llama-server \
  -m $M -c 4096 -np 1 --host 127.0.0.1 --port 8080 > server.log 2>&1 & SP=$!
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; kill -0 $SP || { echo "server died at start"; exit 1; }; done; echo "healthy pid $SP"
echo "### 1) save path: session_example.py remember"; python3 $W/session_example.py remember; echo "rc=$?"
sleep 3; kill -0 $SP && echo "server still running" || echo "SERVER DIED"
echo "### 2) compile path: a ~6,000-token prompt with a session id"
python3 - <<"PY"
import json, urllib.request
text = " ".join(f"Entry {i}: workers in the warehouse counted {i % 97} boxes." for i in range(450))
body = {"messages": [{"role": "user", "content": text + "\nHow many entries are there? Answer with a number."}],
        "max_tokens": 16, "temperature": 0, "session_id": "oom-compile-check"}
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=900) as r: print("HTTP", r.status, r.read()[:300])
except urllib.error.HTTPError as e: print("HTTP", e.code, e.read()[:400])
PY
sleep 2; kill -0 $SP && echo "server still running" || echo "SERVER DIED"
echo "### a plain request without a session id afterwards"
curl -s -m 300 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the word OK.\"}],\"max_tokens\":200,\"temperature\":0}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(\"reply:\", d[\"choices\"][0][\"message\"].get(\"content\"))"
kill -0 $SP && echo "server still running" || echo "SERVER DIED"
ls -la pvc-store
kill -INT $SP; wait $SP 2>/dev/null; echo "server exit $?"
echo "### server log: PVC errors, asserts"
/usr/bin/grep -a -n -E "could not allocate|does not fit|SAVE FAILED|save failed|send_error|GGML_ASSERT|abort" server.log | cut -c1-260 | head -20
echo OOM2 DONE
