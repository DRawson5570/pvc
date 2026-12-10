"""PVC robustness checks against a running server (args, malformed pages, symlinked sidecar)."""
import hashlib, json, os, shutil, struct, sys, time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

url, store, pid, log, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
res = {}

def req(method, path, body=None, raw=None, timeout=900):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    r = Request(url + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urlopen(r, timeout=timeout) as f:
            return f.status, f.read().decode(errors="replace")
    except HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except (URLError, OSError) as e:
        return -1, repr(e)

def rss_kb():
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS:") or l.startswith("VmHWM:"):
                yield l.split()[0], int(l.split()[1])
    except FileNotFoundError:
        return

def mem():
    return dict(rss_kb())

def alive():
    return os.path.exists(f"/proc/{pid}") and req("GET", "/health")[0] == 200

def chat(sid, text, n=16):
    return req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "session_id": sid,
               "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})

def log_lines(since, *keys):
    lines = log.read_text(errors="replace").splitlines()[since:]
    return [l for l in lines if any(k in l for k in keys)]

def log_len():
    return len(log.read_text(errors="replace").splitlines())

def wait_log(since, key, secs=300):
    for _ in range(secs * 2):
        if log_lines(since, key):
            return True
        time.sleep(0.5)
    return False

# 1. /pvc argument checks
bad = [
    ("POST", "/pvc/capture", {"start": -100000, "end": 5, "total_n": 10}),
    ("POST", "/pvc/capture", {"start": 0, "end": 10, "pvc_offset": -5000, "total_n": 10}),
    ("POST", "/pvc/capture", {"start": 10, "end": 5, "total_n": 10}),
    ("POST", "/pvc/capture", {"start": 0, "end": 10, "total_n": 2000000000}),
    ("POST", "/pvc/capture", {"start": 0, "end": 100000, "total_n": 100000}),
    ("POST", "/pvc/capture", {"start": 0, "end": 10, "pvc_offset": 5000, "total_n": 5010}),
    ("POST", "/pvc/capture", {"start": "0", "end": 10}),
    ("POST", "/pvc/capture", {"end": 10}),
    ("POST", "/pvc/capture", {"start": 0, "end": 18446744073709551615, "total_n": 1}),
    ("POST", "/pvc/checkpoint", {"gen_start": 0, "n_decoded": -1}),
    ("POST", "/pvc/checkpoint", {"gen_start": -1, "n_decoded": 4}),
    ("POST", "/pvc/checkpoint", {"gen_start": 0, "n_decoded": 99999999}),
    ("POST", "/pvc/capture", None, b"this is not json"),
    ("POST", "/pvc/save", {"name": "victim.pvc.tok"}),
    ("POST", "/pvc/save", {"name": "victim.pvc.last.tok"}),
    ("POST", "/pvc/save", {"name": "victim.pvc.d3"}),
    ("POST", "/pvc/save", {"name": "victim.pvc.tmp"}),
    ("POST", "/pvc/load", {"name": "victim.pvc.seed.tok"}),
]
args = []
for item in bad:
    method, path, body = item[0], item[1], item[2]
    raw = item[3] if len(item) > 3 else None
    code, text = req(method, path, body, raw)
    args.append({"request": f"{method} {path} {body if raw is None else raw.decode()}", "http": code, "body": text[:300]})
ok_codes = [req("GET", "/pvc/info"), req("GET", "/pvc/cells"), req("POST", "/pvc/save", {"name": "args-check-ok.pvc"})]
res["args"] = {"bad_requests": args, "all_400": all(a["http"] == 400 for a in args),
               "info": ok_codes[0], "cells": ok_codes[1], "save_valid_name_on_empty_page": ok_codes[2],
               "server_up_after": alive()}
print("args: all 400 =", res["args"]["all_400"], "| up =", res["args"]["server_up_after"], flush=True)

# 2. malformed pages: start from a real page written by this server
code, _ = chat("real-page", "Remember: the locker code is 4417. Reply with one short sentence.")
since = log_len()
real = store / "real-page.pvc"
for _ in range(600):
    if real.exists() and log_lines(0, "real-page.pvc (save"):
        break
    time.sleep(0.5)
time.sleep(1)
blob = real.read_bytes()
ver, n = struct.unpack_from("<II", blob, 4)
off_nl = 16 if ver >= 3 else 12
klen_off = off_nl + 4 + 4
cases = {}
cases["trunc"] = blob[: len(blob) // 2]
b = bytearray(blob); struct.pack_into("<Q", b, klen_off, 1 << 40); cases["klen-huge"] = bytes(b)
b = bytearray(blob); struct.pack_into("<I", b, 8, 0x7ffffff0); cases["ncells-huge"] = bytes(b)
b = bytearray(blob); struct.pack_into("<Q", b, klen_off, struct.unpack_from("<Q", blob, klen_off)[0] - 64); cases["klen-short"] = bytes(b)
mal = {"source_page": {"bytes": len(blob), "version": ver, "n_cells": n, "first_klen_offset": klen_off,
                       "first_klen": struct.unpack_from("<Q", blob, klen_off)[0]}, "cases": []}
for name, data in cases.items():
    sid = f"bad-{name}"
    (store / f"{sid}.pvc").write_bytes(data)
    os.chmod(store / f"{sid}.pvc", 0o600)
    m0 = mem(); since = log_len()
    code, text = chat(sid, "What is the locker code? Reply with just the number.")
    time.sleep(2)
    m1 = mem()
    try:
        content = json.loads(text)["choices"][0]["message"]["content"]
    except Exception:
        content = text[:200]
    mal["cases"].append({"case": name, "file_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                         "http": code, "reply": content, "rss_kb_before": m0.get("VmRSS:"), "rss_kb_after": m1.get("VmRSS:"),
                         "peak_rss_kb_after": m1.get("VmHWM:"), "server_up": alive(),
                         "log": log_lines(since, "malformed", "could not be loaded", "different model", "PVC loaded", "llama_pvc_load", "exception")[:8]})
    print("malformed", name, "http", code, "up", mal["cases"][-1]["server_up"], flush=True)
res["malformed"] = mal

# 3. symlinked sidecar
outside = out / "outside.txt"
outside.write_text("this file is outside the page store and must not change\n")
h0 = hashlib.sha256(outside.read_bytes()).hexdigest()
link = store / "sym-test.pvc.last.tok"
if link.exists() or link.is_symlink():
    link.unlink()
os.symlink(outside, link)
since = log_len()
code, text = chat("sym-test", "Say hello in three words.")
wait_log(since, "sym-test.pvc", 300)
time.sleep(3)
res["symlink"] = {"http": code, "outside_sha256_before": h0, "outside_sha256_after": hashlib.sha256(outside.read_bytes()).hexdigest(),
                  "outside_content_after": outside.read_text(), "link_still_present": link.is_symlink(),
                  "log": log_lines(since, "sym-test", "PVC save failed", "PVC saved", "cannot create")[:12]}
res["symlink"]["outside_untouched"] = res["symlink"]["outside_sha256_before"] == res["symlink"]["outside_sha256_after"]
res["symlink"]["logged_failure_not_saved"] = any("PVC save failed for" in l for l in res["symlink"]["log"]) and \
    not any("PVC saved" in l and "sym-test" in l for l in res["symlink"]["log"])
print("symlink: untouched", res["symlink"]["outside_untouched"], "| failure logged, no 'PVC saved':",
      res["symlink"]["logged_failure_not_saved"], flush=True)
res["server_up_at_end"] = alive()
(out / "tests.json").write_text(json.dumps(res, indent=1) + "\n")
print("server up at end:", res["server_up_at_end"])
