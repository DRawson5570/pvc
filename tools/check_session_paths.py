"""Check that a running PVC server keeps session files inside LLAMA_PVC_DIR (patch 0018).

Start the server with LLAMA_PVC_DIR=STORE and -np 1, then run:
    python3 tools/check_session_paths.py --store STORE [--url http://127.0.0.1:8080]
"""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--store", type=Path, required=True)
args = ap.parse_args()
base = args.url.rstrip("/")


def post(path, body):
    req = Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=600) as r:
            return r.status, json.load(r)
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def chat(session_id):
    return post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Say hi."}], "session_id": session_id,
        "max_tokens": 4, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})


failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


before = set(p.name for p in args.store.iterdir())
for bad in ("../escape", ".hidden", "a/b", "x" * 129):
    code, _ = chat(bad)
    check(f"session_id {bad[:20]!r} refused", code == 400, f"HTTP {code}")
for body in ({"path": "/tmp/pvc-path-check.pvc"}, {"name": "../escape"}, {"name": ""}):
    code, _ = post("/pvc/save", body)
    check(f"/pvc/save {body} refused", code == 400, f"HTTP {code}")
code, _ = post("/pvc/load", {"path": "/etc/hostname"})
check("/pvc/load with a path refused", code == 400, f"HTTP {code}")

good = f"paths-check-{int(time.time())}"
code, _ = chat(good)
check(f"session_id {good!r} accepted", code == 200, f"HTTP {code}")
page = args.store / f"{good}.pvc"
for _ in range(240):  # the page is written after the reply is sent
    if page.exists():
        break
    time.sleep(0.5)
check("its page is inside the store", page.exists(), str(page.name))
time.sleep(2)
code, r = post("/pvc/save", {"name": f"{good}-copy.pvc"})
check("/pvc/save by name", code == 200 and r.get("n_cells", -1) > 0 and (args.store / f"{good}-copy.pvc").exists(),
      f"HTTP {code} {r}")
code, r = post("/pvc/load", {"name": f"{good}-copy.pvc"})
check("/pvc/load by name", code == 200 and r.get("loaded", -1) > 0, f"HTTP {code} {r}")
new = sorted(set(p.name for p in args.store.iterdir()) - before)
check("no other new files outside the expected names", all(n.startswith(good) for n in new), ", ".join(new))
print("ALL PASS" if failures == 0 else f"{failures} FAILED")
sys.exit(1 if failures else 0)
