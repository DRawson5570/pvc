#!/usr/bin/env bash
# Continues native200k_retry.sh (stopped after it started the native phases): when the native -ub 128 phases end, run the
# PVC 200k phases again at -ub 128 with a 204,800-cell store (the -ub 256 / 212,992-cell run ran out of GPU memory when
# the CUDA graph was instantiated after the compile), then mark the 3080 free.
W=/data/pvc-release-speed-20261209; cd $W
while pgrep -f "run_speed.sh final-native200k-ub128" > /dev/null; do sleep 10; done
export PVC_BIN=$W/release-bin
mkdir -p final-pvc200k-ub128
EXTRA="--ubatch 128 --pvc-cells 204800" ./run_speed.sh final-pvc200k-ub128 200000 B1 B2 > final-pvc200k-ub128/run.log 2>&1
while pgrep -x llama-server > /dev/null; do sleep 5; done
rm -rf /dev/shm/pvc-rel-speed-*
echo "3080 FREE $(date -Is)" > $W/3080_FREE
