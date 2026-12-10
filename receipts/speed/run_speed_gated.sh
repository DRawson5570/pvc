#!/usr/bin/env bash
# usage: PVC_BIN=<release build dir> run_speed.sh <outdir> <length> <phase>...   one fresh llama-server per phase, one at a time.
# The host is shared (a resident text-to-speech service uses about 40% of one core all the time). Before each phase: wait
# until no ffmpeg and no headless browser (playwright) runs and the 1-minute load is below 3. During each phase a sampler
# records load, ffmpeg and headless browsers every 5 s; a phase that saw either, or a load above 16, is run again
# (at most 6 attempts; every attempt is kept). The 12 server threads alone give a load of about 12.
set -u
W=/data/pvc-release-speed-20261209; cd $W
OUT=$1; shift; L=$1; shift; K=$((L/1000))k
busy() { pgrep -x ffmpeg > /dev/null || pgrep -f ms-playwright > /dev/null; }
quiet() { while busy || awk "{exit !(\$1 >= 3)}" /proc/loadavg; do sleep 20; done; }
for P in "$@"; do
  arm=${P:0:1}
  if [[ $P != ?1 && -e "$OUT/$K/$arm/FAILED-${arm}1" ]]; then echo "skip $P: ${arm}1 failed"; continue; fi
  for try in 1 2 3 4 5 6; do
    quiet
    echo "=== $(date +%T) $K $P try $try load: $(cut -d" " -f1-3 /proc/loadavg) gpu: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) other llama-server: $(pgrep -c -x llama-server)"
    S=$OUT/load-$K-$P-try$try.txt; ( while true; do echo "$(date +%T) $(cut -d" " -f1 /proc/loadavg) ffmpeg=$(pgrep -c -x ffmpeg) browser=$(pgrep -c -f ms-playwright)"; sleep 5; done ) > $S & SPID=$!
    if [[ $P == ?1 && $try -gt 1 && -d "$OUT/$K/$arm" ]]; then mv "$OUT/$K/$arm" "$OUT/$K/$arm.try$((try-1))"; fi
    python3 -u $W/s_run_release.py $P --length $L --out $OUT ${EXTRA:-} > $OUT/log-$K-$P-try$try.out 2>&1
    rc=$?; kill $SPID; wait $SPID 2>/dev/null
    bad=$(awk "{split(\$3,a,\"=\"); split(\$4,b,\"=\"); if (\$2+0 > 16 || a[2]+0 > 0 || b[2]+0 > 0) n++} END {print n+0}" $S)
    echo "=== $(date +%T) $K $P try $try exit $rc contended-samples $bad"
    [[ $bad -eq 0 || $rc -ne 0 ]] && break
  done
  if [[ $rc -ne 0 && $P == ?1 ]]; then mkdir -p "$OUT/$K/$arm"; touch "$OUT/$K/$arm/FAILED-${arm}1"; fi
done
