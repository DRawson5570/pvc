#!/usr/bin/env bash
# Cold build from a fresh upstream clone + the patch series, CUDA, Release.
# Usage: tools/cold_build.sh WORKDIR [CUDA_ARCHITECTURES]   (default 52;86)
set -euo pipefail
release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=${1:?usage: cold_build.sh WORKDIR [CUDA_ARCHITECTURES]}
archs=${2:-"52;86"}
mkdir -p "$work"
bash "$release/tools/materialize.sh" "$work/llama.cpp"
cmake -S "$work/llama.cpp" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_CUDA_ARCHITECTURES="$archs" \
    -DGGML_NATIVE=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$work/build" --parallel "${PVC_BUILD_JOBS:-8}" --target llama-server test-backend-ops
nm -D "$work/build/bin/libllama.so" | grep ' T llama_pvc_capture_chunk$' > /dev/null
( cd "$work/build/bin" && sha256sum llama-server lib*.so* test-backend-ops | sort -k2 )
echo "cold build OK: $(git -C "$work/llama.cpp" rev-parse HEAD)"
