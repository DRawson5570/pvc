#!/usr/bin/env bash
# Clean speed run, release build, official ggml-org Q4_K_M, RTX 3080. One phase (one server) at a time.
# -ub 256 for every phase: at -ub 512 the native arm does not fit 200,704 cells on the 10 GB card with this file (fit/).
cd /data/pvc-release-speed-20261209
export PVC_BIN=/data/pvc-release-speed-20261209/release-bin
{ date -Is; nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; uptime
  sha256sum $PVC_BIN/llama-server $PVC_BIN/lib*.so.0.* $PVC_BIN/libllama-server-impl.so | sort -k2 -u
  sha256sum s_run_release.py run_speed.sh harness/diagnostic-100k/* harness/diagnostic-200k/*; } > final/env.txt 2>&1
rm -rf /dev/shm/pvc-rel-speed-*
EXTRA="--ubatch 256 --pvc-cells 131072" ./run_speed.sh final 100000 A1 A3 B1 B2
rm -rf /dev/shm/pvc-rel-speed-*
EXTRA="--ubatch 256 --pvc-cells 212992" ./run_speed.sh final 200000 A1 A3 B1 B2
rm -rf /dev/shm/pvc-rel-speed-*
echo SPEEDDONE
