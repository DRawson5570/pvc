"""Functional and decode checks of a built PVC server on one GPU.

restart: two chat turns in one session with a server restart between them;
         the second turn must load the saved page and answer from it.
profile: greedy decode with the M40 switch profile off and on; token ids and
         top-5 probabilities must be identical; reports decode tokens/s.

Usage: python3 base_model_check.py {restart|profile} --bin BUILD/bin --model MODEL.gguf --out DIR [server args...]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

M40_PROFILE = {
    "GGML_CUDA_GRAPHS_BELOW_AMPERE": "1", "GGML_CUDA_MMVQ_SMALLK_ITERS": "2",
    "GGML_CUDA_MMVQ_FUSE_OLD": "1", "LLAMA_QWEN4_FUSE_SPLIT": "1", "GGML_CUDA_FUSE_HC": "1",
    "GGML_CUDA_FUSE_GATES": "1", "GGML_CUDA_MMVF_SHORT_ROWS": "1", "GGML_CUDA_MMVF_ILP": "1",
    "GGML_CUDA_MMVF_MULTI_ROW": "2",
}
PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list. Explain it briefly.",
    "prose": "Describe how a lighthouse keeper might spend a stormy night, in a few short paragraphs.",
    "edit": "Rewrite this sentence in plain words: 'The utilization of the aforementioned methodology "
            "facilitated an enhancement of operational throughput.' Then give two more versions.",
}

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("restart", "profile"))
ap.add_argument("--bin", required=True, type=Path)
ap.add_argument("--model", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--port", type=int, default=18931)
ap.add_argument("--n-predict", type=int, default=128)
ap.add_argument("--rounds", type=int, default=3)
args, server_args = ap.parse_known_args()
args.out.mkdir(parents=True, exist_ok=True)
url = f"http://127.0.0.1:{args.port}"


def post(path, body, timeout=1800):
    req = Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)


def start(tag, extra_env):
    env = {k: v for k, v in os.environ.items() if k not in M40_PROFILE}  # the off arm runs with every switch off
    env.update(extra_env)
    log = open(args.out / f"server-{tag}.log", "w")
    cmd = [str(args.bin / "llama-server"), "-m", str(args.model), "--host", "127.0.0.1",
           "--port", str(args.port), *server_args]
    (args.out / f"server-{tag}.cmd").write_text(
        " ".join(f"{k}={v}" for k, v in sorted(extra_env.items())) + " " + " ".join(cmd) + "\n")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(1800):
        if p.poll() is not None:
            sys.exit(f"server {tag} exited with {p.returncode}; see server-{tag}.log")
        try:
            with urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return p
        except (URLError, OSError):
            pass
        time.sleep(1)
    stop(p)
    sys.exit(f"server {tag} did not become healthy")


def stop(p):
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def chat(session, prompt):
    session["messages"].append({"role": "user", "content": prompt})
    body = {"messages": session["messages"], "session_id": session["id"], "max_tokens": 128,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    reply = post("/v1/chat/completions", body)["choices"][0]["message"]
    session["messages"].append({"role": "assistant", "content": reply["content"]})
    return reply["content"]


if args.mode == "restart":
    store = Path(os.environ["LLAMA_PVC_DIR"])
    session = {"id": "restart-check-" + str(int(time.time())), "messages": []}
    p = start("turn1", {})
    a1 = chat(session, "The booking reference for my winter ferry trip is LILAC-20820. Reply with one short sentence.")
    # The page is written after the reply is sent: wait for the save to finish before stopping the server.
    for _ in range(600):
        t1 = (args.out / "server-turn1.log").read_text(errors="replace")
        if "PVC saved" in t1 or "PVC save failed" in t1 or "SAVE FAILED" in t1:
            break
        time.sleep(0.2)
    stop(p)
    files = sorted(f.name for f in store.iterdir() if f.name.startswith(session["id"]))
    p = start("turn2", {})
    a2 = chat(session, "What is the booking reference for my winter ferry trip? Reply with just the reference.")
    stop(p)
    t2 = (args.out / "server-turn2.log").read_text(errors="replace")
    pvc_lines = [l for l in t2.splitlines() if "PVC" in l]
    result = {"session_id": session["id"], "turn1_reply": a1, "files_after_turn1": files,
              "turn2_reply": a2, "answer_correct": "LILAC-20820" in a2,
              "turn2_pvc_log_lines": pvc_lines[:40]}
    (args.out / "restart.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("files_after_turn1", "turn2_reply", "answer_correct")}))
    for l in pvc_lines[:12]:
        print("  |", l[:220])
    sys.exit(0 if result["answer_correct"] else 1)

runs = []
for rnd in range(args.rounds):
    for arm, env in (("off", {}), ("on", M40_PROFILE)):
        tag = f"{arm}-r{rnd}"
        p = start(tag, env)
        try:
            post("/completion", {"prompt": "Hello.", "n_predict": 8, "temperature": 0, "cache_prompt": False})
            for name, prompt in PROMPTS.items():
                r = post("/completion", {"prompt": prompt, "n_predict": args.n_predict, "temperature": 0,
                                         "top_k": 1, "n_probs": 5, "cache_prompt": False, "ignore_eos": True})
                probs = [[(c.get("id"), round(c.get("prob", c.get("logprob", 0.0)), 7))
                          for c in t.get("top_probs", t.get("top_logprobs", []))]
                         for t in r.get("completion_probabilities", [])]
                toks = [t.get("id") for t in r.get("completion_probabilities", [])]
                runs.append({"arm": arm, "round": rnd, "prompt": name, "tokens": toks, "top5": probs,
                             "tok_s": r["timings"]["predicted_per_second"], "n": r["timings"]["predicted_n"],
                             "content": r["content"]})
                print(f"{tag:7} {name:6} n={r['timings']['predicted_n']:4} {r['timings']['predicted_per_second']:7.2f} tok/s",
                      flush=True)
        finally:
            stop(p)
(args.out / "profile-runs.json").write_text(json.dumps(runs, indent=1) + "\n")
ref = {}
verdict = True
lines = []
for r in runs:
    key = r["prompt"]
    if key not in ref:
        ref[key] = r
        continue
    same_t = r["tokens"] == ref[key]["tokens"]
    same_p = r["top5"] == ref[key]["top5"]
    verdict &= same_t and same_p
    lines.append(f"{r['arm']}-r{r['round']} {key:6} tokens {'SAME' if same_t else 'DIFFERENT'} ({len(r['tokens'])}) "
                 f"| top-5 {'SAME' if same_p else 'DIFFERENT'} vs off-r0")
for arm in ("off", "on"):
    for name in PROMPTS:
        v = sorted(r["tok_s"] for r in runs if r["arm"] == arm and r["prompt"] == name)
        lines.append(f"{arm:3} {name:6} median {v[len(v) // 2]:.2f} tok/s over {len(v)} runs: "
                     + ", ".join(f"{x:.2f}" for x in v))
lines.append("VERDICT: " + ("IDENTICAL" if verdict else "DIFFERENT"))
(args.out / "profile-compare.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if verdict else 1)
