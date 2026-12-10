#!/usr/bin/env bash
# Usage: EXTRA="--host-store" run_s.sh <outdir> <length> <phase>...   (derived from Measurement M's run_length.sh)
# Each phase is one fresh llama-server lifetime, recorded with `script`.
set -u
W=/data/measure_all_20261209
OUT=$1; shift
L=$1; shift
K=$((L/1000))k
mkdir -p "$OUT/recordings"
for P in "$@"; do
  arm=${P:0:1}
  if [[ $P != ?1 && -e "$OUT/$K/$arm/FAILED-${arm}1" ]]; then echo "skip $P: ${arm}1 failed"; continue; fi
  rec="$OUT/recordings/${K}-${P}"
  echo "=== $(date +%T) $K $P EXTRA=${EXTRA:-} ==="
  script -q -e -T "$rec.timing" -O "$rec.typescript" \
    -c "stty cols 150 rows 45; python3 -u $W/s_run.py $P --length $L --out $OUT ${EXTRA:-}" < /dev/null
  rc=$?
  echo "=== $(date +%T) $K $P exit $rc ==="
  if [[ $rc -ne 0 && $P == ?1 ]]; then mkdir -p "$OUT/$K/$arm"; touch "$OUT/$K/$arm/FAILED-${arm}1"; fi
done
