#!/usr/bin/env python3
"""B5: compare harness outputs of two or more arms line by line.
usage: b5cmp.py NAME=FILE NAME=FILE ...   (first arm is the reference)
A case line is any line carrying a 16-hex-digit hash (name=xxxxxxxxxxxxxxxx). Its shape key is the line with the
hash and timing fields removed; keys must agree across arms. Prints one row per case and a final SAME / DIFFERENT."""
import os, re, sys
HASH = re.compile(r'(\w+)=([0-9a-f]{16})\b')
TIMING = [re.compile(p) for p in (r'\bus fused=\s*[\d.]+ split=\s*[\d.]+', r'(?<![\w/])(us|us/op|us/graph|weightGBs|GB/s)=\s*[-\d.naif]+')]
arms = [a.split('=', 1) for a in sys.argv[1:]]
data = {}
for name, path in arms:
    rows = []
    for line in open(path, errors='replace'):
        line = line.rstrip('\n')
        hs = HASH.findall(line)
        if not hs:
            continue
        key = line
        for t in TIMING:
            key = t.sub('', key)
        key = HASH.sub(lambda m: m.group(1) + '=*', key)
        if os.environ.get('KEYDROP'):   # fields that differ between arms by design (e.g. graph form, node count)
            key = re.sub(os.environ['KEYDROP'], '', key)
        key = re.sub(r'\s+', ' ', key).strip()
        rows.append((key, tuple(h for _, h in hs), line))
    data[name] = rows
ref = arms[0][0]
n = len(data[ref])
ok = n > 0
bad_flags = 0
print(f"{'#':>3}  {'case (hash and timing fields removed)':<100}  " + '  '.join(f'{nm:<17}' for nm, _ in arms) + '  verdict')
for i in range(n):
    key = data[ref][i][0]
    vals = []
    same = True
    for nm, _ in arms:
        if i >= len(data[nm]) or data[nm][i][0] != key:
            same = False; vals.append('MISSING/KEY-DIFF'); continue
        vals.append(','.join(data[nm][i][1]))
        if data[nm][i][1] != data[ref][i][1]:
            same = False
        if re.search(r'\b(rerun|ref)=BAD\b', data[nm][i][2]):
            bad_flags += 1
    ok &= same
    print(f"{i:>3}  {key[:100]:<100}  " + '  '.join(f'{v:<17}' for v in vals) + ('  SAME' if same else '  DIFFERENT'))
for nm, _ in arms:
    if len(data[nm]) != n:
        ok = False
        print(f'arm {nm}: {len(data[nm])} case lines, reference has {n}')
print(f'cases: {n}; arms: {len(arms)}; rerun/ref BAD flags: {bad_flags}')
print('SAME' if ok and bad_flags == 0 else 'DIFFERENT')
