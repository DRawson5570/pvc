"""Use one idle slot on a disposable local DeepSeek server. No tools are executed."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import uuid

SYSTEM = "You are a coding assistant. Use Python 3.11 and keep the implementation readable. Only use the tool if needed."
TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Read a library reference.",
    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
}}]
RECEIPTS = Path(__file__).resolve().parents[2] / "receipts" / "deepseek41"


def query(base, prompt, session):
    with urllib.request.urlopen(base + "/slots", timeout=5) as response:
        slots = json.load(response)
    if len(slots) != 1 or slots[0]["is_processing"]:
        raise RuntimeError("Expected one idle slot")
    body = dict(model="ds41-turbo", tools=TOOLS, temperature=0, seed=127, stream=False,
                max_tokens=8192, cache_prompt=True, session_id=session,
                messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)])
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    choice = result["choices"][0]
    msg = choice["message"]
    digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()
    print(json.dumps(dict(elapsed=elapsed, finish=choice["finish_reason"], answer=msg.get("content"),
                          digest=digest, timings=result["timings"])), flush=True)
    if choice["finish_reason"] != "stop" or not msg.get("content") or msg.get("tool_calls"):
        raise RuntimeError("Expected a completed answer without tool calls")
    return msg["content"], digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18098)
    parser.add_argument("--disposable", required=True, action="store_true",
                        help="Confirm this is a dedicated test server with an isolated store")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    session = "ses_pvcbench_" + uuid.uuid4().hex
    ready, _ = query(base, "Respond with just the word READY.", session + "_0")
    if ready.strip() != "READY":
        raise RuntimeError("Unexpected warm-up response")
    _, digest = query(base, (RECEIPTS / "prompt.txt").read_text().rstrip(), session + "_1")
    reference = json.loads((RECEIPTS / "coding.json").read_text())["turbo-cold"]["digest"]
    if digest != reference:
        raise SystemExit("Response differs from the lab reference. Review it before comparing speeds.")


if __name__ == "__main__":
    main()
