#!/usr/bin/env bash
# usage: PVC_BIN=<release build dir> run_speed.sh <outdir> <length> <phase>...   one fresh llama-server per phase, one at a time.
# The host is shared with other work that is not part of this run (a text-to-speech service and a video-rendering batch
# with headless browsers and ffmpeg ran throughout). A gated run waited 50 minutes without a quiet window
# (run_speed_gated.sh, final-attempt*/). So each phase runs once, as soon as the GPU is free and no other llama-server
# runs; a sampler records the 1-minute load, ffmpeg and headless-browser processes every 5 s for the record.
set -u
W=/data/pvc-release-speed-20261209; cd $W
OUT=$1; shift; L=$1; shift; K=$((L/1000))k
for P in "$@"; do
  arm=${P:0:1}
  if [[ $P != ?1 && -e "$OUT/$K/$arm/FAILED-${arm}1" ]]; then echo "skip $P: ${arm}1 failed"; continue; fi
  while pgrep -x llama-server > /dev/null; do sleep 10; done
  echo "=== $(date +%T) $K $P load: $(cut -d" " -f1-3 /proc/loadavg) gpu: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  S=$OUT/load-$K-$P.txt; ( while true; do echo "$(date +%T) $(cut -d" " -f1 /proc/loadavg) ffmpeg=$(pgrep -c -x ffmpeg) browser=$(pgrep -c -f ms-playwright)"; sleep 5; done ) > $S & SPID=$!
  python3 -u $W/s_run_release.py $P --length $L --out $OUT ${EXTRA:-} > $OUT/log-$K-$P.out 2>&1
  rc=$?; kill $SPID; wait $SPID 2>/dev/null
  echo "=== $(date +%T) $K $P exit $rc load mean $(awk '{s+=$2; n++} END {printf "%.1f", s/n}' $S) samples-with-ffmpeg $(grep -c -v 'ffmpeg=0' $S) samples-with-browser $(grep -c -v 'browser=0' $S) of $(wc -l < $S)"
  if [[ $rc -ne 0 && $P == ?1 ]]; then mkdir -p "$OUT/$K/$arm"; touch "$OUT/$K/$arm/FAILED-${arm}1"; fi
done
