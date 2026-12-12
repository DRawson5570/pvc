#!/usr/bin/env python3
"""Compile, borrow and query immutable Qwen4-35B PVC snapshots on a dedicated local server."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamp(path):
    require(not path.is_symlink() and path.is_file(), f"Expected a regular file: {path}")
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def model_files(path):
    """Detect local weight replacements, including split GGUF files."""
    require(path.is_absolute(), "Start llama-server with an absolute model path")
    split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", path.name)
    files = [path]
    if split:
        count = int(split[2])
        require(count > 0, "Invalid model shard count")
        files = [path.with_name(f"{split[1]}-{i:05}-of-{count:05}.gguf")
                 for i in range(1, count + 1)]
    return [stamp(p.resolve(strict=True)) for p in files]


def manifest(page):
    return page.with_name(page.name + ".last.tok")


def snapshot(page, vocab):
    """Read complete, unshifted, indexed FP16 pages only. Compare state in bounded blocks."""
    side = manifest(page)
    before = [stamp(page), stamp(side)]
    for p in page.parent.iterdir():
        if not p.name.startswith(page.name + "."):
            continue
        stamp(p)
        require(p.name in (side.name, page.name + ".tok"), f"Unexpected sidecar: {p}")
    with page.open("rb") as src, side.open("rb") as record:
        magic, version, cells, flags, layers = struct.unpack("<4s4I", src.read(20))
        require((magic, version, flags, layers) == (b"PVCP", 3, 32, 10) and 0 < cells <= 2**24,
                f"Expected a Qwen4-35B indexed FP16 page: {page}")
        for layer in range(3, 40, 4):
            require(struct.unpack("<I", src.read(4))[0] == layer, "Unexpected layer")
            for width in (1024, 1024, 256):
                size, = struct.unpack("<Q", src.read(8))
                require(size == cells * width, "Unexpected tensor size")
                src.seek(size, 1)
        state, = struct.unpack("<Q", src.read(8))
        require(state and src.tell() + state == before[0][2], "Incomplete page or state")
        require(struct.unpack("<III", record.read(12)) == (0x50564354, 3, cells)
                and before[1][2] == 28 + 4 * cells + state,
                "Need a complete v3 token record. Compile text with LLAMA_PVC_CUE_HOLD=0")
        ids = list(struct.unpack(f"<{cells}i", record.read(4 * cells)))
        require(min(ids) >= 0 and max(ids) < vocab, "Token outside the model vocabulary")
        require(struct.unpack("<IIQ", record.read(16)) == (0, 0, state),
                "Cannot stitch a partial or seeded record")
        for offset in range(0, state, 1 << 20):
            n = min(state - offset, 1 << 20)
            require(src.read(n) == record.read(n), "Page and token record disagree on final state")
    require(before == [stamp(page), stamp(side)], "Snapshot changed during validation")
    return ids, before


def copy_private(source, dest):
    with source.open("rb") as src, dest.open("xb") as out:
        shutil.copyfileobj(src, out, 4 << 20)


def receipt(stream, page, cells, prefix=0, reading=False, timeout=600):
    """Correlate the server's post-response save with the task that reused this page."""
    task = None
    reused = False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = stream.readline()
        if not line:
            time.sleep(0.05)
            continue
        match = re.search(r"task (\d+) \| PVC (.*)", line)
        if not match:
            continue
        number, event = match.groups()
        expected = prefix or cells
        if event in (f"loaded: {expected} cells from {page}",
                     f"resident: {expected} cells already loaded from {page} (reload skipped)"):
            if reading:
                return
            task = number
        if "save failed" in event or "could not be loaded" in event:
            raise ValueError(event)
        if number == task and event.startswith((f"prefix reuse: {prefix} cells kept (0 preamble)",
                                                f"continued: {prefix} cells reused (0 preamble")):
            reused = True
        if not reading and event.startswith(f"saved: {cells} cells to {page} ("):
            require(not prefix or (number == task and reused), "Could not confirm full reference reuse")
            return
        if not reading and event.startswith("saved:"):
            raise ValueError(f"Expected {cells} cells at {page}. Check store and capacity. {event}")
    raise ValueError(f"Missing server receipt for {page.name}. Check --log and --store")


class Library:
    def __init__(self, store, port, log):
        self.store = store
        self.log = log
        self.url = f"http://127.0.0.1:{port}"
        self.http = build_opener(ProxyHandler({}))
        props = self.call("/props")
        require(props["total_slots"] == 1 and self.call("/pvc/info")["model_loaded"],
                "Use a dedicated single-slot PVC server")
        self.ring = props["default_generation_settings"]["n_ctx"]
        self.model = model_files(Path(props["model_path"]))
        info = self.call("/v1/models")["data"][0]["meta"]
        self.vocab = info["n_vocab"]
        require((self.vocab, info["n_embd"]) == (248320, 2048),
                "Expected Qwen4-35B vocabulary and embedding dimensions")

    def call(self, route, data=None):
        headers = {"Content-Type": "application/json"}
        if os.getenv("LLAMA_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["LLAMA_API_KEY"]
        request = Request(self.url + route, None if data is None else json.dumps(data).encode(), headers)
        with self.http.open(request, timeout=86400) as response:
            return json.load(response)

    def open_page(self, name):
        meta = self.store / (name + ".library.json")
        stamp(meta)
        entry = json.loads(meta.read_text())
        sid = entry["session_id"]
        require(entry["name"] == name and re.fullmatch(r"cart_[a-f0-9]{32}", sid), "Invalid library entry")
        page = self.store / (sid + ".pvc")
        require(entry["model"] == self.model, "Different local model files. Rebuild the snapshot")
        ids, files = snapshot(page, self.vocab)
        require(files == entry["files"], "Snapshot has changed since registration")
        return page, ids

    def complete(self, page, prompt, prefix=0, question=False, limit=1):
        stamp(self.log)
        with self.log.open(errors="replace") as stream:
            stream.seek(0, 2)
            result = self.call("/completion", dict(session_id=page.stem, prompt=prompt,
                               pvc_readonly=question, cache_prompt=False, temperature=0,
                               n_predict=limit, stop=["<|im_end|>"] if question else []))
            require(not result.get("truncated"), "Prompt was truncated")
            if not question:
                require(result["tokens_predicted"] == 1, "Incomplete compile")
            receipt(stream, page, len(prompt), prefix, question, timeout=10 if question else 600)
        return result

    def create(self, args):
        name = args.name
        meta = self.store / (name + ".library.json")
        # Never send a user-selected destination name to the server. A mistaken
        # --store must not overwrite an unrelated session on the other end.
        page = self.store / ("cart_" + secrets.token_hex(16) + ".pvc")
        require(not any(self.store.glob(page.name + "*")) and not os.path.lexists(meta),
                "Name already in use. Choose a new snapshot name")
        prefix = 0
        started = time.monotonic()
        if args.action == "import":
            src = args.source
            require(src.suffix == ".pvc", "Import requires a trusted .pvc file")
            ids, files = snapshot(src, self.vocab)
            copy_private(src, page)
            copy_private(manifest(src), manifest(page))
            require(files == [stamp(src), stamp(manifest(src))], "Import source changed")
        elif args.action == "compile":
            text = sys.stdin.read() if args.source == "-" else Path(args.source).read_text(encoding="utf-8")
            require(text.strip(), "Empty source")
            ids = self.call("/tokenize", dict(content=text, add_special=False, parse_special=False))["tokens"]
            require(ids, "No source tokens")
            self.complete(page, ids)
        else:
            reference, head = self.open_page(args.reference)
            _, tail = self.open_page(args.work)
            ids = head + tail
            prefix = len(head)
            # In-ring continuation reads .last.tok. Long prompts use .tok as
            # their checkpoint. The full manifest has the verified state at N.
            checkpoint = manifest(page) if len(ids) < self.ring else page.with_suffix(".pvc.tok")
            copy_private(reference, page)
            copy_private(manifest(reference), checkpoint)
            self.complete(page, ids, prefix)
        actual, files = snapshot(page, self.vocab)
        require(actual == ids, "Saved token sequence differs from the requested input")
        result = dict(name=name, session_id=page.stem, cells=len(ids), operation=args.action)
        if args.action == "stitch":
            result.update(reference=args.reference, work=args.work, reused=prefix, processed=len(ids)-prefix)
        result["seconds"] = round(time.monotonic() - started, 2)
        pending = page.with_suffix(".pending")
        with pending.open("x") as out:
            json.dump(dict(model=self.model, files=files, **result), out)
            out.flush()
            os.fsync(out.fileno())
        os.link(pending, meta)
        pending.unlink()
        return result

    def run(self, args):
        if args.action in ("compile", "import", "stitch"):
            return self.create(args)
        if args.action == "unload":
            self.call("/pvc/clear", {})
            self.call("/pvc/clear-attn", {})
            require(self.call("/pvc/info")["pvc_n_cells"] == 0, "Page still resident")
            return {"resident_cells": 0}
        page, ids = self.open_page(args.name)
        if args.action == "load":
            count = self.call("/pvc/load", {"name": page.name})["loaded"]
            require(count == len(ids), "Incomplete page load")
            return dict(name=args.name, resident_cells=count)
        require(args.question.strip() and 0 < args.limit < self.ring, "Invalid question or answer length")
        cue = f"<|im_start|>user\n{args.question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        tokens = self.call("/tokenize", dict(content=cue, add_special=True, parse_special=True))["tokens"]
        require(len(tokens) + args.limit < self.ring, "Question and answer must fit the live window")
        result = self.complete(page, cue, len(ids), True, args.limit)
        require(self.call("/pvc/info")["pvc_n_cells"] == len(ids), "Page size changed during question")
        return dict(name=args.name, answer=result["content"].strip(), stop=result["stop_type"])


def label(value):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_-]{0,95}", value):
        raise argparse.ArgumentTypeError("Use 1–96 ASCII letters, digits, underscores or hyphens")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path(os.getenv("LLAMA_PVC_DIR") or "pvc-store/library"))
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log", type=Path, help="server log (default STORE/server.log)")
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("compile", "import", "stitch", "load", "ask"):
        cmd = commands.add_parser(action)
        if action == "stitch":
            cmd.add_argument("reference", type=label)
            cmd.add_argument("work", type=label)
        cmd.add_argument("name", type=label)
        if action == "compile":
            cmd.add_argument("source", help="UTF-8 text file or - for stdin")
        if action == "import":
            cmd.add_argument("source", type=Path, help="immutable .pvc from these exact weights and settings")
        if action == "ask":
            cmd.add_argument("question")
            cmd.add_argument("--limit", type=int, default=256)
    commands.add_parser("unload")
    commands.add_parser("list")
    args = parser.parse_args()
    os.umask(0o077)
    store = args.store.resolve(strict=True)
    require(store.is_dir() and store.stat().st_mode & 0o077 == 0, "Use a private store (mode 700)")
    with os.fdopen(os.open(store / ".library.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "list":
            result = []
            for path in sorted(store.glob("*.library.json")):
                stamp(path)
                item = json.loads(path.read_text())
                result.append({k: item[k] for k in ("name", "operation", "cells")})
        else:
            result = Library(store, args.port, args.log or store / "server.log").run(args)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, struct.error) as error:
        sys.exit(f"PVC library error: {error}")
