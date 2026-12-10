#!/usr/bin/env bash
# Native 200k at -ub 256 ran out of GPU memory during the prompt (CUDA error: out of memory, cuMemCreate). After the main run
# ends, run the native 200k phases again at -ub 128, then mark the 3080 free.
W=/data/pvc-release-speed-20261209; cd $W
until grep -q SPEEDDONE final/run.log; do sleep 30; done
export PVC_BIN=/data/pvc-release-speed-20261209/release-bin
mkdir -p final-native200k-ub128
EXTRA="--ubatch 128" ./run_speed.sh final-native200k-ub128 200000 A1 A3 > final-native200k-ub128/run.log 2>&1
while pgrep -x llama-server > /dev/null; do sleep 5; done
rm -rf /dev/shm/pvc-rel-speed-*
echo "3080 FREE $(date -Is)" > $W/3080_FREE
