#!/usr/bin/env bash
# usage: build.sh <src> <outdir> <cpu|cuda>
set -uo pipefail
src=$1; out=$2; kind=$3
rm -rf "$out"; mkdir -p "$out"
if [ "$kind" = cuda ]; then
  export PATH=/usr/local/cuda-11.8/bin:$PATH CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-11
  export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  flags=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=52;86")
else
  flags=(-DGGML_NATIVE=ON)
fi
{
  date -Is
  nice -n 19 cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF "${flags[@]}"
  nice -n 19 cmake --build "$out" -j 24 --target llama-server test-backend-ops
  echo "exit $?"
  date -Is
} > "$out.log" 2>&1
grep -c "warning:" "$out.log" > "$out.warncount"
