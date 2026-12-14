#!/usr/bin/env python3
"""Test prompt-sensitive sampling on three paths with synthetic token IDs."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request


def check(condition, detail):
    if not condition:
        raise RuntimeError(detail)


@contextlib.contextmanager
def server(args, root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_PVC_")}
    env.update(LLAMA_PVC_DIR=str(root), LLAMA_PVC_PREALLOC_CELLS="2048",
               LLAMA_PVC_CHUNK_SIZE="256", LLAMA_PVC_GEN_MANIFEST="1")
    if args.host_store:
        env["LLAMA_PVC_HOST_STORE"] = "1"
    command = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
               "-np", "1", "-c", "512", "-b", "512", "-ub", "128", "-t", "4",
               "-ngl", "0", "--no-warmup", "--cache-ram", "0", "-lv", "4"]
    if getattr(args, "swa_full", False):
        command.extend(["--swa-full", "-fa", "on", "-ctk", "f16", "-ctv", "f16"])
    log = root / "server.log"

    def call(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)

    def run(sid, prompt):
        offset = log.stat().st_size
        # Prefer A by 50. Seeing A in the prompt reverses this preference.
        out = call("completion", dict(session_id=sid, prompt=prompt, n_predict=1,
                                      return_tokens=True, ignore_eos=True, temperature=0,
                                      presence_penalty=150, repeat_penalty=1, repeat_last_n=16,
                                      logit_bias=[[68, 300], [69, 250]]))
        for _ in range(500):
            if not any(x["is_processing"] for x in call("slots")):
                break
            time.sleep(.05)
        text = log.read_bytes()[offset:].decode(errors="replace")
        path = ("continued" if "PVC continued:" in text else
                "compiled" if "PVC input compiled:" in text else "ordinary")
        return path, text.count("init sampler, took"), out["tokens"]

    with log.open("ab") as out:
        proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                check(proc.poll() is None, "server exited during startup")
                try:
                    if call("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError("server startup timeout")
            yield run
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def exercise(args, root):
    seed = [71] * 26 + [68] * 12
    with server(args, root) as run:
        rows = [
            ("ordinary", run("simple", seed)),
            ("continued", run("simple", seed + [75] * 8 + [68] * 12)),
            ("compiled", run("long", [71] * 532 + [68] * 12)),
        ]
    for path, row in rows:
        print(path, row)
    check(all(row == (path, 1, [69]) for path, row in rows),
          "expected one initialization and the alternate token on all paths")
    print("PASS: prompt history applied on ordinary, continued and compiled requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--host-store", action="store_true")
    parser.add_argument("--swa-full", action="store_true", help="test full sliding-window allocation with F16 KV")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pvc-boundary-") as temp:
        folder = Path(temp)
        try:
            exercise(options, folder)
        except Exception:
            if (folder / "server.log").exists():
                print((folder / "server.log").read_text(errors="replace")[-3500:])
            raise
