#!/usr/bin/env bash
set -uo pipefail
cd ~/pvc-release-build-20261209/r5
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf
G=~/pvc-release-build-20261209/r5/cuda/bin; C=~/pvc-release-build-20261209/r5/cpu/bin
{ date -Is; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
  echo "== binaries"; sha256sum $G/llama-server $G/lib*.so.0* $G/test-backend-ops $C/llama-server $C/lib*.so.0* 2>/dev/null | sort -k2 -u
  git -C ~/pvc-release-build-20261209/r5/pvc/src/llama.cpp log -1 --format="source (materialized from the published patches) commit %H tree %T"
  rm -rf gpu-store; install -d -m 700 gpu-store
  echo "== GPU restart"; LLAMA_PVC_DIR=$PWD/gpu-store LLAMA_PVC_PREALLOC_CELLS=16384 python3 pvc/tools/base_model_check.py restart --bin $G --model $M --out gpu-restart -c 4096 -np 1 -ngl 99 --n-cpu-moe 40 -t 20; echo "gpu restart exit $?"; ls -l gpu-store
  echo "== profile"; python3 pvc/tools/base_model_check.py profile --bin $G --model $M --out profile -c 4096 -np 1 -ngl 99 --n-cpu-moe 40 -t 20; echo "profile exit $?"
  P="GGML_CUDA_GRAPHS_BELOW_AMPERE=1 GGML_CUDA_MMVQ_SMALLK_ITERS=2 GGML_CUDA_MMVQ_FUSE_OLD=1 LLAMA_QWEN4_FUSE_SPLIT=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1 GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1 GGML_CUDA_MMVF_MULTI_ROW=2"
  for arm in default m40-profile; do for op in MUL_MAT MUL_MAT_ID GET_ROWS TOP_K ARGSORT RMS_NORM FLASH_ATTN_EXT; do
    if [ $arm = default ]; then e=""; else e="$P"; fi; echo "== $arm $op"
    env $e nice $G/test-backend-ops test -b CUDA0 -o $op 2>&1 | grep -E "Device|tests passed|Backend .*(OK|FAIL)|FAIL" | tail -4; done; done > ops.log 2>&1; echo "ops done"
  rm -rf cpu-store; install -d -m 700 cpu-store
  echo "== CPU restart"; LLAMA_PVC_DIR=$PWD/cpu-store LLAMA_PVC_PREALLOC_CELLS=8192 python3 pvc/tools/base_model_check.py restart --bin $C --model $M --out cpu-restart -c 4096 -np 1 -t 20; echo "cpu restart exit $?"; ls -l cpu-store
  rm -rf ctl-store; install -d -m 700 ctl-store
  echo "== CPU control, PVC on, one server"; LLAMA_PVC_DIR=$PWD/ctl-store LLAMA_PVC_PREALLOC_CELLS=8192 python3 control.py $C ctl-pvc.log 1
  echo "== CPU control, no session"; python3 control.py $C ctl-nopvc.log 0
  date -Is; echo RUNDONE; } > run.log 2>&1
