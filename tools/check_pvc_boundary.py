#!/usr/bin/env python3
"""Check PVC across a cold restart and the ring boundary using synthetic token IDs."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import socket
import struct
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
        call("completion", dict(session_id=sid, prompt=prompt, n_predict=3,
                                temperature=0, ignore_eos=True, logit_bias=[[68, 500]],
                                pvc_base_min=300))
        for _ in range(200):
            if not any(s["is_processing"] for s in call("slots")):
                break
            time.sleep(.05)
        text = log.read_bytes()[offset:].decode(errors="replace")
        check("PVC saved:" in text, "page was not saved")
        compiled = re.findall(r"PVC input compiled: (\d+) tokens to PVC \((\d+) cells", text)
        if len(prompt) >= 512:
            check(compiled and all(t == n for t, n in compiled), f"page counts differ: {compiled}")
        return text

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
    seed = [55 + i % 47 for i in range(380)]
    prompt = seed + [121] * 164
    with server(args, root) as run:
        for sid in ("unchanged", "changed", "wrongsize"):
            check("base promoted" in run(sid, seed), "seed was not promoted")
    # Alter only the test fixture's last-turn state. Reject both missing state
    # for a hybrid and nonempty state for an attention-only model.
    p = root / "wrongsize.pvc.last.tok"
    data = p.read_bytes()
    magic, version, count = struct.unpack_from("<III", data)
    check((magic, version) == (0x50564354, 3), "unexpected sidecar format")
    offset = 12 + 4 * count + 8
    size, = struct.unpack_from("<Q", data, offset)
    check(len(data) == offset + 8 + size, "bad test fixture")
    state = b"" if size else b"x"
    p.write_bytes(data[:offset] + struct.pack("<Q", len(state)) + state)
    with server(args, root) as run:
        text = run("unchanged", prompt)
        check("PVC loaded:" in text and "cells kept" in text and "PVC rebuild:" not in text,
              "matching prefix was not reused on cold load")
        if size:
            check(f"PVC restore verify differ=0 of {size}" in text, "recurrent restore differs")
        text = run("unchanged", prompt + [112] * 44)
        check("cells kept" in text and "PVC rebuild:" not in text, "second prefix was not reused")
        changed = prompt.copy()
        changed[310] += 1
        for sid, ids, why in (("changed", changed, "token mismatch"),
                              ("wrongsize", prompt, "sidecar SSM size mismatch")):
            text = run(sid, ids)
            check(why in text and "compiling from token 300" in text and "cells kept" not in text,
                  f"{sid}: stale prefix or duplicate seed")
    print(f"PASS: state bytes={size}, cold reuse, continuation, changed history, invalid state, cell counts")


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
