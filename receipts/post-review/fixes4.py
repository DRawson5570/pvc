"""Tests for the four fixes of the post-review check, against one running server.
usage: fixes4.py URL SERVER_LOG OUT_JSON MODE
  MODE=args      oversized /pvc arguments -> HTTP 400, server stays up
  MODE=queue     two page-changing /pvc requests sent while a reply is generating -> both complete
  MODE=failcap   (fault-injected build: every capture fails) /pvc/capture and /pvc/checkpoint -> HTTP 500;
                 a session turn logs the dropped page, not a failed save"""
import json, sys, threading, time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

url, log, out, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
res = {"mode": mode}

def req(method, path, body=None, timeout=600):
    r = Request(url + path, data=json.dumps(body).encode() if body is not None else None, method=method,
                headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urlopen(r, timeout=timeout) as f:
            return f.status, f.read().decode(errors="replace")[:300], round(time.time() - t0, 2)
    except HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300], round(time.time() - t0, 2)
    except (URLError, OSError) as e:
        return -1, repr(e), round(time.time() - t0, 2)

def chat(text, n, sid=None):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False}}
    if sid:
        b["session_id"] = sid
    return req("POST", "/v1/chat/completions", b, timeout=1800)

def health():
    return req("GET", "/health", timeout=10)[0]

BIG = 2**63 - 1
if mode == "args":
    cases = [
        ("/pvc/capture", {"start": -1, "end": BIG, "total_n": 10}),
        ("/pvc/capture", {"start": 0, "end": BIG, "pvc_offset": 0, "total_n": 10}),
        ("/pvc/capture", {"start": 2**31, "end": 2**31 + 4, "total_n": 10}),
        ("/pvc/capture", {"start": 0, "end": 4, "pvc_offset": BIG, "total_n": 10}),
        ("/pvc/capture", {"start": 0, "end": 4, "pvc_offset": 0, "total_n": BIG}),
        ("/pvc/capture", {"start": -(2**63), "end": BIG, "total_n": BIG}),
        ("/pvc/checkpoint", {"gen_start": 0, "n_decoded": BIG, "pvc_offset": BIG}),
        ("/pvc/checkpoint", {"gen_start": BIG, "n_decoded": 4, "pvc_offset": 0}),
        ("/pvc/checkpoint", {"gen_start": 0, "n_decoded": 4, "pvc_offset": BIG - 2}),
        ("/pvc/checkpoint", {"gen_start": -(2**63), "n_decoded": BIG, "pvc_offset": 0}),
    ]
    res["cases"] = []
    for p, b in cases:
        st, rep, _ = req("POST", p, b)
        res["cases"].append({"path": p, "body": b, "status": st, "reply": rep})
    res["health_after"] = health()
    res["pass"] = all(c["status"] == 400 for c in res["cases"]) and res["health_after"] == 200
elif mode == "queue":
    gen = {}
    t = threading.Thread(target=lambda: gen.update(r=chat("Count from 1 to 200, separated by commas.", 120)))
    t.start()
    time.sleep(8)          # the reply is generating
    got = {}
    def call(k, p):
        got[k] = req("POST", p, {}, timeout=240)
    ts = [threading.Thread(target=call, args=(k, p)) for k, p in (("first", "/pvc/clear"), ("second", "/pvc/clear-attn"), ("third", "/pvc/clear"))]
    t_sent = time.time()
    for x in ts:
        x.start(); time.sleep(0.3)
    t.join()
    t_gen_done = time.time()
    for x in ts:
        x.join()
    res["generation"] = gen.get("r", [None])[0]
    res["seconds_generation_left_after_send"] = round(t_gen_done - t_sent, 1)
    res["pvc_requests"] = {k: {"status": v[0], "seconds": v[2], "reply": v[1]} for k, v in got.items()}
    res["health_after"] = health()
    res["pass"] = (res["generation"] == 200 and res["seconds_generation_left_after_send"] > 1
                   and len(got) == 3 and all(v[0] == 200 for v in got.values()))
elif mode == "failcap":
    r0 = chat("Say hello in five words.", 8)
    res["plain_chat"] = r0[0]
    res["capture"] = req("POST", "/pvc/capture", {"start": 0, "end": 8, "pvc_offset": 0, "total_n": 8})[:2]
    res["checkpoint"] = req("POST", "/pvc/checkpoint", {"gen_start": 0, "n_decoded": 8, "pvc_offset": 0})[:2]
    res["health_after_routes"] = health()
    n0 = len(open(log, errors="replace").read().splitlines())
    res["session_turn"] = chat("Remember the word LANTERN.", 8, sid="failcap-1")[0]
    time.sleep(3)
    lines = open(log, errors="replace").read().splitlines()[n0:]
    res["log_after_session_turn"] = [l[:240] for l in lines if "PVC" in l and ("drop" in l or "save" in l or "fit" in l)]
    res["health_after"] = health()
    res["pass"] = (res["capture"][0] == 500 and res["checkpoint"][0] == 500 and res["session_turn"] == 200
                   and any("the page was dropped" in l for l in res["log_after_session_turn"])
                   and not any("PVC save failed" in l or "PVC saved" in l for l in res["log_after_session_turn"])
                   and res["health_after"] == 200)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1)[:3000])
print("PASS" if res["pass"] else "FAIL")
