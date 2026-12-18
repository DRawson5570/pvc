#!/usr/bin/env python3
"""Verify a single pipeline server log offline. Never submit a prompt or modify a page."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


def check(lines):
    weights = Counter()
    tails = Counter()
    stages = set()
    restores = passes = 0
    for line in lines:
        if any(x in line for x in ('CUDA error:', 'WRENPIPE failed', 'out of memory', 'GGML_ASSERT(')):
            raise ValueError('GPU or pipeline error. Inspect the server log.')
        weight = re.search(r'\bR22W\s+\d+\s+\d+\s+\d+\s+\d+\s+(\S+)', line)
        if weight:
            weights[weight[1]] += 1
        tail = re.search(r'R22 persistent tail tokens=([234])\b', line)
        if tail:
            tails[tail[1]] += 1
        stage = re.search(r'WRENPIPE ok .*?stages=(\d+)', line)
        if stage:
            stages.add(int(stage[1]))
            passes += 1
        if 'PVC41: restored ' in line:
            restores += 1
    if any(n > 1 for n in weights.values()):
        raise ValueError('Repeated R22 allocation. Check for multiple process lifetimes in this log.')
    if not weights or sum(tails.values()) < 2 or stages != {4} or restores < 2:
        raise ValueError('Insufficient coverage. Need R22, two short tails, four stages and two restores.')
    return dict(replicated_weights=len(weights), observed_tail_sizes=dict(tails),
                pipeline_passes=passes, restores=restores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='Log for one server start, with WREN_PREFILL_PIPE_LOG=1')
    args = parser.parse_args()
    try:
        with args.log.open(errors='replace') as log:
            print(json.dumps(check(log), sort_keys=True))
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
