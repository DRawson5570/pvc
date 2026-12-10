"""PVC-off equivalence: start a llama-server binary with no LLAMA_*/GGML_* variables, send a fixed set of
chat requests at temperature 0, record replies and prompt/cache token counts.
Usage: pvc_off_compare.py BIN_DIR MODEL OUT_JSON [server args...]"""
import json, os, subprocess, sys, time
from urllib.request import Request, urlopen

bin_dir, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
port = 18950
url = f"http://127.0.0.1:{port}"
env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
log_path = out.replace(".json", ".log")
cmd = [os.path.join(bin_dir, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(port), *extra]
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

def chat(msgs, extra_body=None, n=48):
    body = {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1}
    body.update(extra_body or {})
    r = json.load(urlopen(Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"}), timeout=600))
    t = r.get("timings", {})
    return {"text": r["choices"][0]["message"]["content"], "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "predicted_n": t.get("predicted_n")}

res = {"argv": cmd}
sysmsg = {"role": "system", "content": "You are a concise assistant. Answer in plain English."}
res["plain"] = chat([{"role": "user", "content": "Name three primary colors and say one fact about each."}])
res["system"] = chat([sysmsg, {"role": "user", "content": "Name three primary colors and say one fact about each."}])
# one conversation, four turns, the whole conversation resent each turn
conv, turns = [sysmsg], []
for q in ["Write two sentences about lighthouses.", "Now one sentence about ferries.",
          "Which of the two is older as an idea? One sentence.", "Summarize our chat in one line."]:
    conv.append({"role": "user", "content": q}); r = chat(conv); turns.append(r)
    conv.append({"role": "assistant", "content": r["text"]})
res["conversation"] = turns
# two conversations interleaved: A1 B1 A2 B2 A3 B3
convs = {"A": [{"role": "user", "content": "Tell me a fact about owls."}],
         "B": [{"role": "user", "content": "Tell me a fact about volcanoes."}]}
follow = {"A": ["Another one, shorter.", "And one about their eyes."], "B": ["Another one, shorter.", "And one about lava."]}
inter = []
for step in range(3):
    for k in ("A", "B"):
        if step > 0:
            convs[k].append({"role": "user", "content": follow[k][step - 1]})
        r = chat(convs[k]); r["conv"] = k; r["step"] = step + 1; inter.append(r)
        convs[k].append({"role": "assistant", "content": r["text"]})
res["interleaved"] = inter
# a request that carries a session_id (PVC request field); with PVC off it must be ignored like any unknown field
res["with_session_id"] = chat([{"role": "user", "content": "Say hello in five words."}], {"session_id": "equiv-check"})
p.terminate()
try:
    p.wait(timeout=60)
except subprocess.TimeoutExpired:
    p.kill(); p.wait()
log = open(log_path, errors="replace").read()
res["log_slot_selection"] = {k: log.count(k) for k in ["selected slot by LCP similarity", "selected slot by LRU",
                                                      "PVC lane", "non-PVC slot", "PVC"]}
json.dump(res, open(out, "w"), indent=1)
print(out, "done")
