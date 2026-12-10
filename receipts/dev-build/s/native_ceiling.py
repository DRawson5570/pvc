"""Largest native -c that loads on the 3080 with config S's exact native flags (s_run.py A arm, -ub 512): binary search
in steps of 4096 between 200704 (loads, measured) and 301056. 'Loads' = /health ok (KV + compute buffers reserved at
load). Each try is a fresh process; the error line is recorded for each failure. Output: native_ceiling.json."""
import json, os, subprocess, time
from urllib.request import urlopen
SERVER = '~/build-pvc-host-g6/bin/llama-server'
LIB = ('/data/models/pvc-trials/qwen4-35b-4k/speed-3080-20261208/rank:~/lab/archive/qwen4-35b-4k/bin:'
       '~/build-pvc-host-g6/bin:/usr/local/cuda-11.8/lib64')
env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_'))}; env['LD_LIBRARY_PATH'] = LIB
out = '/data/measure_all_20261209/native_ceiling'; os.makedirs(out, exist_ok=True)
def tries(c):
    argv = [SERVER, '-m', '/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf', '-c', str(c), '-np', '1', '-ngl', '99',
            '--n-cpu-moe', '40', '--fit', 'off', '-b', '2048', '-ub', '512', '-t', '12', '-fa', 'on', '--no-context-shift',
            '--host', '127.0.0.1', '--port', '18331', '--alias', 'qwen4-base', '-lv', '4']
    log = f'{out}/c{c}.log'
    smi = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader'], text=True).strip()
    with open(log, 'wb') as f:
        p = subprocess.Popen(argv, env=env, stdout=f, stderr=subprocess.STDOUT)
    ok = False
    while p.poll() is None:
        try:
            if json.load(urlopen('http://127.0.0.1:18331/health', timeout=3)).get('status') == 'ok':
                ok = True; break
        except Exception:
            pass
        time.sleep(1)
    used = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader'], text=True).strip()
    if p.poll() is None:
        p.terminate(); p.wait(60)
    err = [l.strip() for l in open(log, errors='replace') if 'out of memory' in l or 'failed' in l.lower()]
    return dict(ctx=c, loads=ok, gpu_used_before=smi, gpu_used_loaded=used if ok else None, errors=err[:4], argv=argv)
res = [tries(c) for c in (200704,)]
lo, hi = 200704, 301056
while hi - lo > 4096:
    mid = (lo + hi) // 2 // 4096 * 4096
    r = tries(mid); res.append(r); print(r['ctx'], r['loads'], r['errors'][:1], flush=True)
    lo, hi = (mid, hi) if r['loads'] else (lo, mid)
r = tries(301056); res.append(r)
json.dump(dict(largest_loading_ctx=lo, smallest_failing_ctx=hi, tries=res), open(f'{out}/native_ceiling.json', 'w'), indent=2)
print('largest loading', lo, 'smallest failing', hi)
