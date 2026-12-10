"""Print the Measurement M table per length from results/<len>/<arm>/result.json."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
for L in sorted((p for p in R.iterdir() if p.is_dir() and p.name.endswith('k')), key=lambda p: int(p.name[:-1])):
    rows = {}
    for arm in 'AB':
        f = L / arm / 'result.json'
        if f.exists():
            rows[arm] = json.loads(f.read_text())['phases']
    if not rows:
        continue
    def g(arm, ph, *keys):
        try:
            v = rows[arm][ph]
            for k in keys:
                v = v[k]
            return v
        except (KeyError, TypeError):
            return None
    def f(v, d=2):
        return '-' if v is None else (f'{v:,.{d}f}' if isinstance(v, float) else f'{v:,}' if isinstance(v, int) else str(v))
    print(f'\n### {L.name} tokens\n')
    print('| Row | Native (PVC disabled) | PVC, 4,096 ring |')
    print('|---|---:|---:|')
    print(f'| 1. Cold first read: time to first token (s) | {f(g("A","A1","cold","first_token_seconds"),1)} | {f(g("B","B1","cold","first_token_seconds"),1)} |')
    print(f'| 1. prompt_n / prompt tok/s (server) | {f(g("A","A1","cold","timings","prompt_n"))} / {f(g("A","A1","cold","timings","prompt_per_second"),1)} | {f(g("B","B1","cold","timings","prompt_n"))} / {f(g("B","B1","cold","timings","prompt_per_second"),1)} (ring only; page compile in `PVC turn phases`) |')
    print(f'| 2. Decode tok/s (384 tokens) | {f(g("A","A1","cold","timings","predicted_per_second"))} | {f(g("B","B1","cold","timings","predicted_per_second"))} |')
    print(f'| 3. Warm next turn: TTFT (s) / prompt_n | {f(g("A","A1","warm","first_token_seconds"))} / {f(g("A","A1","warm","timings","prompt_n"))} | {f(g("B","B1","warm","first_token_seconds"))} / {f(g("B","B1","warm","timings","prompt_n"))} |')
    print(f'| 4. Restart, next turn: TTFT (s) [load + restore + TTFT] | plain: {f(g("A","A2","restart","first_token_seconds"))} [{f(g("A","A2","restart","seconds_restart_to_first_token"),1)}]; slot restore: {f(g("A","A3","restart","first_token_seconds"))} [{f(g("A","A3","restart","seconds_restart_to_first_token"),1)}] | {f(g("B","B2","restart","first_token_seconds"))} [{f(g("B","B2","restart","seconds_restart_to_first_token"),1)}] |')
    print(f'| 4. Restart, warm request re-sent (runbook wording): TTFT (s) / prompt_n | slot restore: {f(g("A","A4","restart","first_token_seconds"))} / {f(g("A","A4","restart","timings","prompt_n"))} | {f(g("B","B3","restart","first_token_seconds"))} / {f(g("B","B3","restart","timings","prompt_n"))} |')
    ss = g('A', 'A1', 'slot_save')
    sr = g('A', 'A3', 'slot_restore')
    if ss:
        print(f'| Slot save: save ms / file GiB / restore ms | {f(ss["response"]["timings"]["save_ms"],0)} / {ss["file_bytes"]/2**30:.2f} / {f(sr["response"]["timings"]["restore_ms"],0) if sr else "-"} | page files: {", ".join(f"{Path(k).name} {v/2**30:.2f} GiB" for k, v in (g("B","B1","pvc_files") or {}).items())} |')
    print(f'| 5. Score (five frozen records) | {f(g("A","A1","cold","score","score"))}/5 | {f(g("B","B1","cold","score","score"))}/5 |')
    print(f'| GPU memory after load | {g("A","A1","gpu_memory_after_load")} | {g("B","B1","gpu_memory_after_load")} |')
    for arm in rows:
        for ph, v in sorted(rows[arm].items()):
            if v.get('status') != 'ok':
                print(f'\nFAILED {L.name} {ph}: {v.get("error")}')
