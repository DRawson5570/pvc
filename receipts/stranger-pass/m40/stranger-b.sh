#!/usr/bin/env bash
# Stranger pass (final tree): clone the staging repo into a new directory and follow README.md.
set -uo pipefail
D=~/pvc-stranger-pass-20261209b
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf
LOG=~/pvc-release-build-20261209/stranger-b.log
exec > $LOG 2>&1
step(){ echo; echo "### $(date -Is) $*"; }
step "clone from the staging bundle"
git clone -q -b main ~/pvc-release-build-20261209/pvc-r5.bundle $D && cd $D && git log --oneline -3 || exit 1
# README: "If nvcc is not on your PATH, add the toolkit bin directory ... lib64 to LD_LIBRARY_PATH"
export PATH=/usr/local/cuda-11.8/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64
step "README Build step 1: bash tools/materialize.sh src/llama.cpp"
bash tools/materialize.sh src/llama.cpp || exit 1
git -C src/llama.cpp log --format="%h %an | %s" | head -18
step "README Build step 2: cmake (CUDA archs 52;86, M40 note: CUDA host compiler g++-11)"
cmake -S src/llama.cpp -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="52;86" -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_CUDA_HOST_COMPILER=g++-11 > cmake-configure.log 2>&1; echo "configure rc=$?"; tail -3 cmake-configure.log
step "README Build step 3: cmake --build build --parallel 8 --target llama-server"
nice cmake --build build --parallel 8 --target llama-server > cmake-build.log 2>&1; rc=$?; echo "build rc=$rc"; tail -3 cmake-build.log
[ $rc = 0 ] || exit 1
step "artifacts"
nm -D build/bin/libllama.so | grep " T llama_pvc_capture_chunk$"
( cd build/bin && sha256sum llama-server lib*.so* | sort -k2 )
step "README Run: install -d -m 700 pvc-store; start server (M40 note: -ngl 99 --n-cpu-moe 40)"
install -d -m 700 "$PWD/pvc-store"
start(){ LLAMA_PVC_DIR="$PWD/pvc-store" LLAMA_PVC_PREALLOC_CELLS=16384 setsid ./build/bin/llama-server \
  -m $M -c 4096 -np 1 --host 127.0.0.1 --port 8080 -ngl 99 --n-cpu-moe 40 > server-$1.log 2>&1 & SP=$!;
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; kill -0 $SP || { echo "server died"; tail server-$1.log; exit 1; }; done; echo "server $1 healthy pid $SP"; }
start run1
step "python3 tools/session_example.py remember"
python3 tools/session_example.py remember; echo "rc=$?"
step "README: wait until the server log shows PVC saved"
until grep -q "PVC saved" server-run1.log; do sleep 1; done; grep "PVC saved" server-run1.log | cut -c1-200
step "stop the server (Ctrl-C = SIGINT) and start it again"
kill -INT $SP; wait $SP 2>/dev/null; echo "stopped"
ls -la pvc-store
start run2
step "python3 tools/session_example.py recall"
python3 tools/session_example.py recall; echo "rc=$?"
step "python3 tools/check_session_paths.py --store pvc-store (README: session ids)"
python3 tools/check_session_paths.py --store "$PWD/pvc-store" --url http://127.0.0.1:8080; echo "rc=$?"
ls -la pvc-store
kill -INT $SP; wait $SP 2>/dev/null
step "server log, second run: PVC lines"
grep "PVC" server-run2.log | cut -c1-240
echo "STRANGER PASS DONE"
