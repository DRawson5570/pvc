#!/usr/bin/env python3
"""B5: kernel names per case from an nvprof --print-gpu-trace --csv log.
usage: b5kern.py TRACE.csv [N_CASE_LINES]
A case segment starts at a host-to-device copy that follows any other event (each harness case uploads its
inputs first). If the number of segments equals N_CASE_LINES, one line per case is printed; otherwise only the
whole-run kernel table is printed (and the segment count)."""
import csv, re, sys
from collections import Counter, OrderedDict
rows = []
with open(sys.argv[1], errors='replace') as f:
    lines = [l for l in f if not l.startswith('==')]
rdr = csv.reader(lines)
hdr = None
for r in rdr:
    if not r:
        continue
    if hdr is None:
        if 'Name' in r:
            hdr = r; ni = r.index('Name')
        continue
    if len(r) <= ni or r[0] in ('s', 'ms', 'us', 'ns'):
        continue
    rows.append(r[ni])
def short(n):
    n = re.sub(r'\(.*\)$', '', n) if not n.startswith('void ') else n
    n = n.replace('void ', '')
    n = re.sub(r'\((?:[^()]|\([^()]*\))*\)\s*$', '', n)   # drop the argument list, keep template args
    return n.strip()
segs = []
cur = None
prev = None
for name in rows:
    if name == '[CUDA memcpy HtoD]':
        if prev != 'HtoD':
            cur = Counter(); segs.append(cur)
        prev = 'HtoD'
        continue
    prev = 'other'
    if name.startswith('[CUDA'):
        continue
    if cur is None:
        cur = Counter(); segs.append(cur)
    cur[short(name)] += 1
total = Counter()
for s in segs:
    total.update(s)
print('whole-run kernels (launches):')
for k, v in sorted(total.items()):
    print(f'  {v:6d}  {k}')
want = int(sys.argv[2]) if len(sys.argv) > 2 else -1
segs_k = [s for s in segs]
print(f'segments: {len(segs_k)}; case lines: {want}')
if want == len(segs_k):
    for i, s in enumerate(segs_k):
        print(f'case {i:3d}: ' + ' | '.join(f'{k} x{v}' for k, v in sorted(s.items())))
