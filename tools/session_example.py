"""Run two chat turns against a local PVC server, optionally restarting it between turns."""
import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("turn", choices=("remember", "recall"))
parser.add_argument("--url", default="http://127.0.0.1:8080")
parser.add_argument("--state", type=Path, default=Path("pvc-demo-session.json"))
args = parser.parse_args()
if args.turn == "remember":
    if args.state.exists():
        parser.error("Choose a new --state file for a new example session.")
    session = {"id": "ferry-" + uuid4().hex, "messages": []}
    prompt = "The booking reference for my winter ferry trip is LILAC-20820. Reply with one short sentence."
else:
    session = json.loads(args.state.read_text())
    prompt = "What is the booking reference for my winter ferry trip? Reply with just the reference."

messages = session["messages"]
messages.append({"role": "user", "content": prompt})
body = {"messages": messages, "session_id": session["id"], "max_tokens": 128,
        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
req = Request(args.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
              headers={"Content-Type": "application/json"})
with urlopen(req, timeout=300) as response:
    reply = json.load(response)["choices"][0]["message"]
print(session["id"], reply["content"], sep="\n")
if args.turn == "remember":
    messages.append(reply)
    with os.fdopen(os.open(args.state, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(session, f)
