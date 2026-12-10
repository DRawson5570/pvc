#!/usr/bin/env bash
cd /data/pvc-release-b4-20261209
for P in A1 A3 B1 B2; do echo "=== $(date +%T) $P load: $(cut -d" " -f1-3 /proc/loadavg) ffmpeg: $(pgrep -c ffmpeg)"; python3 -u m_run_release.py $P --length 50000 --out results > m50k-$P.out 2>&1; echo "=== $(date +%T) $P exit $?"; done
echo M50KDONE
