"""3xM40 VERSION (prepared 2026-12-09, NOT RUN by its author): s_run.py with host's deployed shape
(the 3xM40 server unit: serve.sh flags, three M40s, textmatch-20261208 libraries + the v4 decode switches) and the
Q4_K_M file with sha256 8f8e4bd9.... Both arms identical except -c and the PVC environment. Run only after the 3xM40 server unit
has been stopped (see MEASURE_ALL.md, host runbook).

MEASURE_ALL (2026-12-09): Measurement M's driver (m_run.py) extended to 200k/300k and a speed-vs-length curve.
Changes from m_run.py, nothing else: --ubatch (default 512: -ub 2048 does not fit 200k on the 10 GB card, either arm),
--host-store (LLAMA_PVC_HOST_STORE=1; a 300k page does not fit in VRAM beside the model), --pvc-cells (default 319488,
replay.py's store size), the 300k frozen fixture, a fresh timestamped session id per B1 (reused by B2/B3), private
port 18331 and /dev/shm dirs, and a 2 s nvidia-smi memory sampler (peak GPU memory per phase).

Measurement M, one server lifetime per call (DEMO_RUNBOOK.md, "Measurement M").

Phases (each one is a fresh llama-server process with identical flags; recorded separately for b-roll):
  A1  native: cold read (384 tokens) -> warm turn (cache_prompt) -> /slots save -> stop
  A2  native: fresh process, turn-3 request (plain restart = full re-read)
  A3  native: fresh process, /slots restore, turn-3 request
  A4  native: fresh process, /slots restore, literal warm-turn re-send (runbook wording)
  B1  PVC:    cold read (384 tokens) -> warm turn (same session_id) -> wait for PVC saved -> stop
  B2  PVC:    fresh process, turn-3 request (page reload)
  B3  PVC:    fresh process, literal warm-turn re-send (runbook wording)
Derived from archive/qwen4-35b-4k/stitch-lab/native-pvc-abc/replay.py (same request settings for the cold read:
n_predict=384, temperature=0, seed=42, n_probs=3, stream, return_tokens; pvc_disable on the native arm).
"""
def smi(*a):
    return subprocess.run(['nvidia-smi', '--id=' + GPUS_FOR_SMI, *a], capture_output=True, text=True).stdout.strip()
import argparse, array, gzip, hashlib, json, os, re, signal, subprocess, sys, time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
GPUS_FOR_SMI = '1,2,3'   # nvidia-smi by index: a UUID list fails on host because GPU0 (dead, Xid 154) breaks enumeration; 1,2,3 = the three UUIDs in GPUS (checked 2026-12-09)
MODEL = Path('~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf')
MMPROJ = Path('~/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf')
SERVER = Path('~/pvc-qwen4-lab/build/bin/llama-server')
CUDA_DIR = '~/pvc-qwen4-lab/archive/textmatch-20261208'   # QWEN_CUDA_DIR of drop-in 95-textmatch.conf
LIBPATH = CUDA_DIR + ':~/pvc-qwen4-lab/build/bin:/usr/local/cuda-11.8/lib64'   # = serve.sh with QWEN_CUDA_DIR
GPUS = 'GPU-UUID,GPU-UUID,GPU-UUID'  # 75-three-cards.conf
DECODE_SWITCHES = dict(GGML_CUDA_GRAPHS_BELOW_AMPERE='1', GGML_CUDA_MMVQ_SMALLK_ITERS='2', GGML_CUDA_MMVQ_FUSE_OLD='1',
                       LLAMA_QWEN4_FUSE_SPLIT='1', GGML_CUDA_FUSE_HC='1', GGML_CUDA_FUSE_GATES='1',
                       GGML_CUDA_MMVF_ILP='1', GGML_CUDA_MMVF_MULTI_ROW='2')   # 90-v4-decode.conf
EXPECTED_LIBS = [CUDA_DIR + '/libggml-cuda.so.0.22.0', CUDA_DIR + '/libllama.so.0.3.0', CUDA_DIR + '/libllama-server-impl.so']
PORT = 18331
ADDR = f'http://127.0.0.1:{PORT}/'
NATIVE_CTX = {50000: 51200, 100000: 102400, 200000: 200704, 300000: 301056, 400000: 401408}   # replay.py values (+400k)
WARM_TEXT = ("\n\nFollow-up question. Before you continue with the merge examples, check your five labeled lines against "
             "the archive once more. For each of the two codes, name the record it came from (the winter ferry notice or "
             "the official dispatch record) and say whether the code appears anywhere else in the archive. For each of the "
             "three numbered entries, give the location, the worker action and the object exactly as the archive states "
             "them, and say whether any other entry number carries the same wording. If any of your five lines was wrong, "
             "correct it here and explain what misled you. Keep the corrections short, one line per item, and do not repeat "
             "the Python code. Then finish the fourth worked example for the merge, using the lists [1, 3, 3, 9] and "
             "[2, 3, 10], and show the merged list step by step so a reader can check that equal items keep their original "
             "order.\nAnswer:\n")
TURN3_TEXT = ("\n\nOne more question, answered in one sentence: what is the night courier seal, and which record in the "
              "archive states it?\nAnswer:\n")
FOLLOW_N_PREDICT = 64

p = argparse.ArgumentParser()
p.add_argument('phase', choices=['A1', 'A2', 'A3', 'A4', 'B1', 'B2', 'B3'])
p.add_argument('--length', type=int, choices=sorted(NATIVE_CTX), required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--pvc-cells', type=int, default=0)   # 0 = deployed: the store sizes itself from VRAM
p.add_argument('--host-store', action='store_true')
p.add_argument('--ubatch', type=int, default=128)   # serve.sh
args = p.parse_args()
arm, native = args.phase[0], args.phase[0] == 'A'
run = args.out / f'{args.length//1000}k' / arm
run.mkdir(parents=True, exist_ok=True)
fx_dir = HERE / 'harness' / f'diagnostic-{args.length//1000}k'
fixture = json.loads((fx_dir / 'fixture.json').read_text())
raw = gzip.decompress((fx_dir / 'tokens.u32.gz').read_bytes())
assert hashlib.sha256(raw).hexdigest() == fixture['sha256']
tokens = array.array('I'); tokens.frombytes(raw); tokens = tokens.tolist()
assert len(tokens) == args.length == fixture['tokens']
slot_dir = Path(f'/dev/shm/measure-all-slots-{args.length//1000}k')   # host /dev/shm: 103 GiB tmpfs
pvc_dir = Path(f'/dev/shm/measure-all-pvc-{args.length//1000}k')
ctx = NATIVE_CTX[args.length] if native else 4096

T0 = time.monotonic()
def say(msg):
    print(f'\033[1;36m[{time.monotonic()-T0:8.1f} s]\033[0m {msg}', flush=True)

def jget(path, timeout=20):
    with urlopen(ADDR + path, timeout=timeout) as r:
        return json.load(r)

def jpost(path, body, timeout=86400):
    req = Request(ADDR + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)

def save_json(name, obj):
    (run / name).write_text(json.dumps(obj, indent=2))

def load_json(name):
    return json.loads((run / name).read_text())

cmd = [str(SERVER), '-m', str(MODEL), '--mmproj', str(MMPROJ), '-c', str(ctx), '--parallel', '1', '-b', '2048',
       '-ub', str(args.ubatch), '-ngl', '99', '--tensor-split', '1,1,1', '-t', '8', '-fa', 'on', '--fit', 'off', '-lv', '4',
       '--no-context-shift', '--slot-save-path', str(slot_dir) + '/', '--host', '127.0.0.1', '--port', str(PORT), '--alias', 'qwen4-base']
env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_'))}
env['LD_LIBRARY_PATH'] = LIBPATH
env['CUDA_VISIBLE_DEVICES'] = GPUS
env.update(DECODE_SWITCHES)
env['LLAMA_PVC_GEN_MANIFEST'] = '1'   # 60-generation-reuse.conf (inert with PVC off)
if not native:
    env.update(LLAMA_PVC_DIR=str(pvc_dir), LLAMA_PVC_CHUNK_SIZE='2048', LLAMA_PVC_CHECKPOINT='1024', LLAMA_PVC_VRAM_HEADROOM_PCT='20')
    if args.pvc_cells:
        env.update(LLAMA_PVC_PREALLOC_CELLS=str(args.pvc_cells), LLAMA_PVC_MAX_TOKENS=str(args.pvc_cells))
    if args.host_store:
        env['LLAMA_PVC_HOST_STORE'] = '1'
log_path = run / f'server-{args.phase}.log'
server = None

def log_lines():
    return log_path.read_text(errors='replace').splitlines() if log_path.exists() else []

def start_server():
    global server
    if subprocess.check_output(['ss', '-lntH', f'sport = :{PORT}']).strip():
        raise RuntimeError(f'port {PORT} in use')
    apps = smi('--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader')
    if 'llama-server' in apps:
        raise RuntimeError(f'another llama-server holds the GPU: {apps}')
    slot_dir.mkdir(exist_ok=True)
    if not native:
        pvc_dir.mkdir(exist_ok=True)
    say(f'$ {" ".join(cmd)}')
    if not native:
        say('PVC env: ' + ' '.join(f'{k}={v}' for k, v in env.items() if k.startswith('LLAMA_PVC')))
    t = time.monotonic()
    with log_path.open('ab') as lf:
        lf.write(f'\n===== {args.phase} start {time.strftime("%F %T")} =====\n'.encode())
        lf.flush()
        server = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    while True:
        if server.poll() is not None:
            tail = '\n'.join(log_lines()[-15:])
            raise RuntimeError(f'server exited {server.returncode} before readiness\n{tail}')
        try:
            if jget('health', 5).get('status') == 'ok':
                break
        except (URLError, OSError, ValueError):
            pass
        print(f'\r\033[K\033[1;33m[stopwatch {time.monotonic()-t:6.1f} s]\033[0m loading model...', end='', flush=True)
        time.sleep(0.5)
    print()
    maps = Path(f'/proc/{server.pid}/maps').read_text()
    for lib in EXPECTED_LIBS:
        if lib not in maps:
            raise RuntimeError(f'expected library not mapped: {lib}')
    load_s = time.monotonic() - t
    say(f'server ready (pid {server.pid}) after {load_s:.1f} s; libraries verified')
    return load_s

def stop_server():
    if server and server.poll() is None:
        say(f'stopping server pid {server.pid} (SIGTERM)')
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=300)
        except subprocess.TimeoutExpired:
            server.kill(); server.wait()
    say('server stopped')

PROGRESS = re.compile(r'(prompt processing, n_tokens = +\d+, progress = [\d.]+|PVC checkpoint: \+\d+ tokens to PVC \(\d+ cells\)|'
                      r'PVC loaded: .*|PVC prefix reuse: \d+ cells kept.*|PVC input compiled: .*|restored context checkpoint.*|'
                      r'forcing full prompt re-processing.*)')

def wait_idle(after_lines, want_pvc_save):
    t = time.monotonic()
    while True:
        busy = any(s['is_processing'] for s in jget('slots', 1200))
        saved = not want_pvc_save or any('PVC saved:' in l for l in log_lines()[after_lines:])
        if not busy and saved:
            return time.monotonic() - t
        time.sleep(0.5)

def complete(label, prompt, n_predict, show=True):
    body = dict(prompt=prompt, n_predict=n_predict, temperature=0, seed=42, cache_prompt=True, n_probs=3,
                return_tokens=True, stream=True, pvc_disable=native)
    if not native:
        body['session_id'] = session
    before = len(log_lines())
    say(f'{label}: sending {len(prompt):,} prompt tokens (n_predict={n_predict}, temperature 0)')
    req = Request(ADDR + 'completion', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    start = time.monotonic()
    first = final = None
    text, ids, events = [], [], []
    import threading
    stop_tick = threading.Event()
    def ticker():
        last = ''
        while not stop_tick.is_set():
            for l in reversed(log_lines()[before:]):
                m = PROGRESS.search(l)
                if m:
                    last = m.group(1)[:110]
                    break
            print(f'\r\033[K\033[1;33m[stopwatch {time.monotonic()-start:7.1f} s]\033[0m reading... {last}', end='', flush=True)
            stop_tick.wait(1.0)
    th = threading.Thread(target=ticker, daemon=True); th.start()
    try:
        with urlopen(req, timeout=86400) as resp:
            for line in resp:
                if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                    continue
                ev = json.loads(line[6:])
                if ev.get('error'):
                    raise RuntimeError(ev['error'])
                el = time.monotonic() - start
                if first is None and (ev.get('tokens') or ev.get('content')):
                    first = el
                    stop_tick.set(); th.join()
                    print(f'\r\033[K\033[1;32m[stopwatch {first:7.1f} s] FIRST TOKEN\033[0m', flush=True)
                text.append(ev.get('content', ''))
                ids.extend(ev.get('tokens', []))
                events.append(dict(elapsed=el, event=ev))
                if show and ev.get('content'):
                    print(ev['content'], end='', flush=True)
                if ev.get('stop'):
                    final = ev
    finally:
        stop_tick.set()
    end = time.monotonic() - start
    print(flush=True)
    assert final and first is not None, 'missing completion'
    tm = final['timings']
    say(f'{label}: first token {first:.2f} s | prompt_n {tm["prompt_n"]:,} cache_n {tm.get("cache_n")} '
        f'| prompt {tm["prompt_per_second"]:.1f} tok/s | decode {tm["predicted_n"]} tok at {tm["predicted_per_second"]:.2f} tok/s')
    release = wait_idle(before, want_pvc_save=not native)
    lines = log_lines()[before:]
    keys = ('PVC input compiled:', 'PVC saved:', 'PVC loaded:', 'PVC prefix reuse', 'PVC continued:', 'PVC resident',
            'n_ctx_slot =', 'prompt eval time =', '|        eval time =', 'PVC turn phases:', 'PVC restore verify',
            'PVC recurrent tail', 'PVC gen manifest', 'truncated =', 'forcing full prompt', 'restored context checkpoint',
            'need to evaluate at least', 'n_past was set', 'erased invalidated')
    receipts = [l for l in lines if any(k in l for k in keys)]
    for l in receipts:
        if 'PVC' in l or 'forcing' in l or 'restored context' in l:
            say('  log| ' + l.split('| ', 2)[-1][:160])
    res = dict(label=label, prompt_tokens=len(prompt), n_predict=n_predict, first_token_seconds=first, stream_seconds=end,
               release_seconds_after_stream=release, response=''.join(text), generated_ids=ids, timings=tm,
               stop_type=final.get('stop_type'), receipts=receipts)
    with (run / f'stream-{label}.jsonl').open('w') as f:
        for e in events:
            f.write(json.dumps(e) + '\n')
    return res

def tokenize(text):
    return jpost('tokenize', dict(content=text, add_special=False), 120)['tokens']

def score(reply):
    ans = fixture['answers']
    norm = lambda s: re.sub(r'[^a-z0-9 ]+', ' ', s.lower())
    r = reply
    out = {}
    def segment(key):
        i = r.find(key)
        if i < 0:
            return ''
        seg = r[i:]
        cut = len(seg)
        for k in ('ferry', 'courier', '3035', '7787', '14639', '\n'):
            j = seg.find(k, len(key))
            if j > 0:
                cut = min(cut, j)
        return seg[:cut]
    out['ferry'] = ans['ferry'] in segment('ferry')
    out['courier'] = ans['courier'] in segment('courier')
    for k in ('3035', '7787', '14639'):
        words = ans[k].split()
        seg = norm(segment(k))
        out[k] = ' '.join(words[:2]) in seg and ' '.join(words[2:]) in seg
    return dict(records=out, score=sum(out.values()))

summary_path = run / 'result.json'
summary = load_json('result.json') if summary_path.exists() else dict(
    arm=arm, length=args.length, model=str(MODEL), server=str(SERVER), ld_library_path=LIBPATH, argv=cmd,
    native_ctx=ctx, tokens_sha256=fixture['sha256'], phases={})
if 'session' not in summary or args.phase == 'B1':
    summary['session'] = f'measall{args.length//1000}k' + time.strftime('%Y%m%d%H%M%S')
session = summary['session']
summary['phases'].setdefault(args.phase, {})
ph = summary['phases'][args.phase]
ph['argv'] = cmd
ph['pvc_environment'] = {k: v for k, v in env.items() if k.startswith('LLAMA_PVC')}
ph['started'] = time.strftime('%F %T')
gpu = smi('--query-gpu=name,uuid,memory.used,utilization.gpu', '--format=csv,noheader')
ph['gpu_before'] = gpu
say(f'Measurement M | {args.length:,}-token prompt | phase {args.phase} | '
    f'{"NATIVE (PVC disabled), -c " + str(ctx) if native else "PVC, 4,096-token ring"} | {gpu}')
import threading
_mem_stop = threading.Event()
_mem = []
def _sampler():
    while not _mem_stop.is_set():
        try:
            _mem.append(sum(int(x) for x in smi('--query-gpu=memory.used', '--format=csv,noheader,nounits').split()))
        except Exception:
            pass
        _mem_stop.wait(2.0)
threading.Thread(target=_sampler, daemon=True).start()
try:
    ph['load_seconds'] = start_server()
    mem = smi('--query-gpu=memory.used', '--format=csv,noheader')
    ph['gpu_memory_after_load'] = mem
    if args.phase in ('A1', 'B1'):
        warm_ids, turn3_ids = tokenize(WARM_TEXT), tokenize(TURN3_TEXT)
        save_json('followups.json', dict(warm_text=WARM_TEXT, warm_ids=warm_ids, turn3_text=TURN3_TEXT, turn3_ids=turn3_ids))
        say(f'follow-up = {len(warm_ids)} tokens, turn-3 question = {len(turn3_ids)} tokens')
        say('=== STEP 1+2: cold first read of the whole prompt, then 384 tokens of answer ===')
        cold = complete('cold', tokens, 384)
        cold['score'] = score(cold['response'])
        say(f'score {cold["score"]["score"]}/5 {cold["score"]["records"]}')
        if native:
            assert cold['timings']['prompt_n'] == len(tokens), cold['timings']
        ph['cold'] = cold
        save_json('result.json', summary)
        warm_prompt = tokens + cold['generated_ids'] + warm_ids
        save_json('warm_prompt_meta.json', dict(n=len(warm_prompt), cold_ids=len(cold['generated_ids']), warm_ids=len(warm_ids)))
        say('=== STEP 3: warm next turn on the same running server (prompt + reply + follow-up) ===')
        warm = complete('warm', warm_prompt, FOLLOW_N_PREDICT)
        ph['warm'] = warm
        save_json('result.json', summary)
        if native:
            say('=== STEP 4 prep: llama.cpp slot save (/slots/0?action=save) ===')
            t = time.monotonic()
            r = jpost('slots/0?action=save', dict(filename='m.bin'), 86400)
            wall = time.monotonic() - t
            size = (slot_dir / 'm.bin').stat().st_size
            ph['slot_save'] = dict(response=r, wall_seconds=wall, file_bytes=size, path=str(slot_dir / 'm.bin'))
            say(f'slot saved: {r} | wall {wall:.2f} s | file {size/2**30:.3f} GiB')
        else:
            pages = sorted(pvc_dir.glob(session + '.pvc*'))
            ph['pvc_files'] = {str(x): x.stat().st_size for x in pages}
            say('PVC page files: ' + ', '.join(f'{x.name} {x.stat().st_size/2**30:.3f} GiB' for x in pages))
    else:
        fu = load_json('followups.json')
        p1 = load_json('result.json')['phases'][f'{arm}1']
        warm_prompt = tokens + p1['cold']['generated_ids'] + fu['warm_ids']
        turn3 = warm_prompt + p1['warm']['generated_ids'] + fu['turn3_ids']
        if args.phase in ('A3', 'A4'):
            say('=== llama.cpp slot restore (/slots/0?action=restore) ===')
            t = time.monotonic()
            r = jpost('slots/0?action=restore', dict(filename='m.bin'), 86400)
            wall = time.monotonic() - t
            ph['slot_restore'] = dict(response=r, wall_seconds=wall)
            say(f'slot restored: {r} | wall {wall:.2f} s')
        if args.phase in ('A2', 'A3', 'B2'):
            what = {'A2': 'native plain restart: fresh process, nothing cached',
                    'A3': 'native restart + slot restore', 'B2': 'PVC restart: page on disk'}[args.phase]
            say(f'=== STEP 4: after a restart ({what}); next turn = prompt + reply + follow-up + reply + question ===')
            ph['restart'] = complete('restart-turn3', turn3, FOLLOW_N_PREDICT)
        else:
            what = {'A4': 'native restart + slot restore', 'B3': 'PVC restart'}[args.phase]
            say(f'=== STEP 4 (runbook wording): after a restart ({what}), re-send the warm-turn request ===')
            ph['restart'] = complete('restart-warm-resend', warm_prompt, FOLLOW_N_PREDICT)
        ph['restart']['seconds_restart_to_first_token'] = ph['load_seconds'] + ph.get('slot_restore', {}).get('wall_seconds', 0) + ph['restart']['first_token_seconds']
        say(f'restart total: load {ph["load_seconds"]:.1f} s + restore {ph.get("slot_restore", {}).get("wall_seconds", 0):.2f} s '
            f'+ first token {ph["restart"]["first_token_seconds"]:.2f} s = {ph["restart"]["seconds_restart_to_first_token"]:.1f} s')
    ph['status'] = 'ok'
except Exception as e:
    ph['status'] = 'failed'
    ph['error'] = repr(e)
    say(f'FAILED: {e!r}')
    raise
finally:
    stop_server()
    _mem_stop.set()
    ph['gpu_memory_peak_mib'] = max(_mem) if _mem else None
    ph['finished'] = time.strftime('%F %T')
    save_json('result.json', summary)
