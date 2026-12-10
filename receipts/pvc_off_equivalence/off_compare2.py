"""Reviewer-2 PVC-off comparison. Usage: off_compare2.py LIBDIR_OR_BINDIR MODEL OUT_JSON PORT [extra env K=V ...] -- [server args]
Starts llama-server with no LLAMA_*/GGML_* env (except extra env given), sends a fixed request set at temperature 0,
records text, top probs, prompt_n/cache_n, slot id, route status codes."""
import json, os, subprocess, sys, time, urllib.error
from urllib.request import Request, urlopen

bin_dir, model, out, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rest = sys.argv[5:]
sep = rest.index("--") if "--" in rest else len(rest)
extra_env = dict(kv.split("=", 1) for kv in rest[:sep])
args = rest[sep + 1:]
url = f"http://127.0.0.1:{port}"
env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
env.update(extra_env)
log_path = out.replace(".json", ".log")
cmd = [os.path.join(bin_dir, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(port), *args]
p = subprocess.Popen(cmd, env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(300):
    if p.poll() is not None:
        sys.exit("server exited")
    try:
        if urlopen(url + "/health", timeout=5).status == 200:
            break
    except Exception:
        pass
    time.sleep(1)


def post(path, body, timeout=600):
    try:
        r = urlopen(Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}),
                    timeout=timeout)
        return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]


def get(path):
    try:
        r = urlopen(url + path, timeout=60)
        return r.status, r.read().decode(errors="replace")[:300]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]


def chat(msgs, extra=None, n=40):
    body = {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1, "n_probs": 2}
    body.update(extra or {})
    code, r = post("/v1/chat/completions", body)
    if code != 200:
        return {"status": code, "err": r}
    t = r.get("timings", {})
    lp = r["choices"][0].get("logprobs") or {}
    probs = [[(c.get("token"), round(c.get("logprob", 0), 4)) for c in (x.get("top_logprobs") or [])]
             for x in (lp.get("content") or [])][:8]
    return {"text": r["choices"][0]["message"]["content"], "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "predicted_n": t.get("predicted_n"), "top": probs}


res = {"argv": cmd, "extra_env": extra_env}
sysmsg = {"role": "system", "content": "You are a concise assistant. Answer in plain English."}
res["system"] = chat([sysmsg, {"role": "user", "content": "Give two facts about the moon."}])
# six conversations interleaved, more than the 4 default slots, 3 turns each
topics = ["owls", "volcanoes", "bridges", "tea", "glaciers", "violins"]
convs = {t: [sysmsg, {"role": "user", "content": f"One fact about {t}."}] for t in topics}
inter = []
for step in range(3):
    for t in topics:
        if step > 0:
            convs[t].append({"role": "user", "content": "Another, shorter." if step == 1 else "One more, about history."})
        r = chat(convs[t]); r["conv"] = t; r["step"] = step + 1; inter.append(r)
        convs[t].append({"role": "assistant", "content": r.get("text", "")})
res["interleaved6"] = inter
# /completion with cache_prompt, twice (second should hit the cache)
comp = []
for _ in range(2):
    code, r = post("/completion", {"prompt": "The capital of France is", "n_predict": 12, "temperature": 0,
                                   "cache_prompt": True, "n_probs": 2})
    comp.append({"status": code, "content": r.get("content") if code == 200 else r,
                 "prompt_n": r.get("timings", {}).get("prompt_n") if code == 200 else None,
                 "cache_n": r.get("timings", {}).get("cache_n") if code == 200 else None})
res["completion"] = comp
# PVC-looking request fields must be ignored with PVC off
res["pvc_fields"] = chat([{"role": "user", "content": "Say hello in five words."}],
                         {"session_id": "../../etc/x", "pvc_readonly": True, "pvc_disable": False})
# streaming
body = {"messages": [{"role": "user", "content": "Count from one to five in words."}], "max_tokens": 24,
        "temperature": 0, "seed": 1, "stream": True}
r = urlopen(Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"}), timeout=600)
txt = ""
for line in r:
    line = line.decode().strip()
    if line.startswith("data: ") and line != "data: [DONE]":
        d = json.loads(line[6:])
        for c in d.get("choices", []):
            txt += (c.get("delta") or {}).get("content") or ""
res["stream"] = txt
# routes
res["routes"] = {pth: get(pth)[0] for pth in ["/pvc/info", "/pvc/cells", "/slots", "/props"]}
res["routes_post"] = {pth: post(pth, {"name": "x"})[0] for pth in ["/pvc/save", "/pvc/load", "/pvc/clear"]}
# slot save / restore if --slot-save-path given
if "--slot-save-path" in args:
    res["slot_save"] = post("/slots/0?action=save", {"filename": "rv2.bin"})[0]
    res["slot_restore"] = post("/slots/0?action=restore", {"filename": "rv2.bin"})[0]
    res["after_restore"] = chat([sysmsg, {"role": "user", "content": "Give two facts about the moon."}])
p.terminate()
try:
    p.wait(timeout=60)
except subprocess.TimeoutExpired:
    p.kill(); p.wait()
log = open(log_path, errors="replace").read()
res["log_counts"] = {k: log.count(k) for k in ["selected slot by LCP similarity", "selected slot by LRU",
                                               "PVC", "kv_unified = 'true'", "kv_unified = 'false'", "n_slots = "]}
json.dump(res, open(out, "w"), indent=1)
print(out, "done")
