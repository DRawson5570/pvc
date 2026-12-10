"""Chunk-compile failure: the first capture at a non-zero page offset fails (fault-injected build)."""
import json, os, sys, time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
url, pid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
lines = [f"Box {i}: the code for box {i} is K{i * 37 % 1000:03d}-{(i * 91) % 97:02d}." for i in range(1, 161)]
prompt = "\n".join(lines) + "\n\nWhat is the code for box 7? Reply with just the code."
def chat(sid):
    body = {"messages": [{"role": "user", "content": prompt}], "session_id": sid, "max_tokens": 16,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(r, timeout=1800) as f:
            return f.status, f.read().decode(errors="replace")[:400]
    except HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:400]
    except (URLError, OSError) as e:
        return -1, repr(e)
def health():
    try:
        with urlopen(url + "/health", timeout=10) as f:
            return f.status
    except Exception as e:
        return repr(e)
res = {}
res["first"] = chat("compile-fail")
time.sleep(2)
res["alive_after_first"] = os.path.exists(f"/proc/{pid}")
res["health_after_first"] = health()
if res["alive_after_first"]:
    res["second"] = chat("compile-fail")
    time.sleep(2)
    res["alive_after_second"] = os.path.exists(f"/proc/{pid}")
    res["health_after_second"] = health()
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
