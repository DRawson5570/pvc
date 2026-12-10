#!/usr/bin/env bash
# host queue (prepared 2026-12-09, not run by its author). Usage, from the kit directory on host:
#   ./run_p.sh <outdir> <length> <phase>...        e.g. ./run_p.sh results 200000 B1 B2 A1 A3
# Each phase = one fresh llama-server lifetime (p_run.py), recorded with `script` for b-roll.
set -u
W=$(cd "$(dirname "$0")" && pwd)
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
    -c "stty cols 150 rows 45; python3 -u $W/p_run.py $P --length $L --out $OUT ${EXTRA:-}" < /dev/null
  rc=$?
  echo "=== $(date +%T) $K $P exit $rc ==="
  if [[ $rc -ne 0 && $P == ?1 ]]; then mkdir -p "$OUT/$K/$arm"; touch "$OUT/$K/$arm/FAILED-${arm}1"; fi
done
