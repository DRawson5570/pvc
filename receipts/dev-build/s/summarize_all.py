"""Tables from <root>/<len>/<arm>/result.json (s_run.py / p_run.py). Scores printed here are the two automatic
helpers (m_run first-occurrence, rescore any-occurrence); the reported score is the hand reading (RESULTS.md)."""
import json, re, sys
from pathlib import Path
ANS = {"ferry": "K64DD7E78", "courier": "M7P2Q9", "3035": "delivery shed counted stock labels",
       "7787": "front desk checked return notices", "14639": "repair bay updated return notices"}
KEYS = ('ferry', 'courier', '3035', '7787', '14639', '\n')
norm = lambda s: re.sub(r'[^a-z0-9 ]+', ' ', s.lower())
def anyocc(r):
    def segs(key):
        for m in re.finditer(re.escape(key), r):
            seg = r[m.start():]; cut = min([j for k in KEYS if (j := seg.find(k, len(key))) > 0] + [len(seg)]); yield seg[:cut]
    out = {k: any(ANS[k] in s for s in segs(k)) for k in ('ferry', 'courier')}
    for k in ('3035', '7787', '14639'):
        w = ANS[k].split(); out[k] = any(' '.join(w[:2]) in norm(s) and ' '.join(w[2:]) in norm(s) for s in segs(k))
    return out
def compile_s(receipts):
    for l in receipts or []:
        m = re.search(r'PVC turn phases:.*compile ([\d.]+)s', l)
        if m: return float(m.group(1))
def g(d, *k):
    try:
        for x in k: d = d[x]
        return d
    except (KeyError, TypeError, IndexError):
        return None
f = lambda v, n=2: '-' if v is None else (f'{v:,.{n}f}' if isinstance(v, float) else f'{v:,}' if isinstance(v, int) else str(v))
for root in map(Path, sys.argv[1:]):
    print(f'\n## {root}\n')
    curve = []
    for L in sorted((p for p in root.iterdir() if p.is_dir() and p.name.endswith('k')), key=lambda p: int(p.name[:-1])):
        ph = {a: json.loads((L / a / 'result.json').read_text())['phases'] for a in 'AB' if (L / a / 'result.json').exists()}
        A, B = ph.get('A', {}), ph.get('B', {})
        print(f'### {L.name}\n\n| | native | PVC |\n|---|---:|---:|')
        print(f'| cold TTFT s | {f(g(A,"A1","cold","first_token_seconds"),1)} | {f(g(B,"B1","cold","first_token_seconds"),1)} |')
        print(f'| prompt_n / prompt tok/s | {f(g(A,"A1","cold","timings","prompt_n"))} / {f(g(A,"A1","cold","timings","prompt_per_second"),1)} | {f(g(B,"B1","cold","timings","prompt_n"))} / {f(g(B,"B1","cold","timings","prompt_per_second"),1)}; page compile {f(compile_s(g(B,"B1","cold","receipts")),1)} s |')
        print(f'| decode tok/s (n) | {f(g(A,"A1","cold","timings","predicted_per_second"))} ({f(g(A,"A1","cold","timings","predicted_n"))}) | {f(g(B,"B1","cold","timings","predicted_per_second"))} ({f(g(B,"B1","cold","timings","predicted_n"))}) |')
        print(f'| warm TTFT s / prompt_n | {f(g(A,"A1","warm","first_token_seconds"))} / {f(g(A,"A1","warm","timings","prompt_n"))} | {f(g(B,"B1","warm","first_token_seconds"))} / {f(g(B,"B1","warm","timings","prompt_n"))} |')
        print(f'| restart next turn TTFT s [total] | plain {f(g(A,"A2","restart","first_token_seconds"))} [{f(g(A,"A2","restart","seconds_restart_to_first_token"),1)}]; slot restore {f(g(A,"A3","restart","first_token_seconds"))} [{f(g(A,"A3","restart","seconds_restart_to_first_token"),1)}] | {f(g(B,"B2","restart","first_token_seconds"))} [{f(g(B,"B2","restart","seconds_restart_to_first_token"),1)}] |')
        ss = g(A, 'A1', 'slot_save'); sr = g(A, 'A3', 'slot_restore')
        print(f'| slot save ms / GiB / restore ms | {f(g(ss,"response","timings","save_ms"),0)} / {f(ss["file_bytes"]/2**30 if ss else None)} / {f(g(sr,"response","timings","restore_ms"),0)} | page {", ".join(f"{Path(k).name.split(".",1)[1]} {v/2**30:.2f} GiB" for k,v in (g(B,"B1","pvc_files") or {}).items())} |')
        print(f'| peak GPU MiB (B1/A1) | {f(g(A,"A1","gpu_memory_peak_mib"))} | {f(g(B,"B1","gpu_memory_peak_mib"))} |')
        for arm, p in (('native', g(A, 'A1', 'cold', 'response')), ('PVC', g(B, 'B1', 'cold', 'response'))):
            if p: print(f'| auto-score {arm} any-occurrence | {sum(anyocc(p).values())}/5 {anyocc(p)} |')
        for a, d in ph.items():
            for k, v in sorted(d.items()):
                if v.get('status') != 'ok': print(f'| FAILED {k} | {str(v.get("error"))[:200]} |')
                if 'restart' in v: print(f'| {k} restart answer | {v["restart"]["response"][:120]!r} |')
        print()
