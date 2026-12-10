"""Two turns in ONE server (no restart). argv: BIN_DIR OUT_LOG use_session(0/1)"""
import json, os, subprocess, sys, time
from urllib.request import Request, urlopen
bin_dir, out, use_s = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
M = os.path.expanduser("~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf")
url = "http://127.0.0.1:18932"
p = subprocess.Popen([bin_dir + "/llama-server", "-m", M, "--host", "127.0.0.1", "--port", "18932", "-c", "4096", "-np", "1", "-t", "20"],
                     stdout=open(out, "w"), stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(900):
    try:
        if urlopen(url + "/health", timeout=5).status == 200: break
    except Exception: pass
    time.sleep(1)
msgs, sid = [], "control-" + str(int(time.time()))
for q in ("The booking reference for my winter ferry trip is LILAC-20820. Reply with one short sentence.",
          "What is the booking reference for my winter ferry trip? Reply with just the reference."):
    msgs.append({"role": "user", "content": q})
    body = {"messages": msgs, "max_tokens": 128, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if use_s: body["session_id"] = sid
    r = json.load(urlopen(Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=1800))
    a = r["choices"][0]["message"]["content"]; msgs.append({"role": "assistant", "content": a})
    print(repr(a), flush=True)
p.terminate(); p.wait(timeout=120)
