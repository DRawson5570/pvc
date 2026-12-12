# PVC library and stitching

Keep the reference on the left. Put the work that depends on it on the right.

```text
manual + work orders  →  dispatch
  saved once             new, independent page
```

The server reuses the reference and processes the work tokens with that reference available. Each work token can depend on earlier reference material. A big manual and a small work order are a good fit. Reversing them changes the context and makes the server process the manual again.

This experimental local tool works with standalone Qwen4-35B indexed FP16 text pages. It makes a separate snapshot. You can ask it read-only questions and go back to the original work page. Each question starts from the same snapshot. A running chat client won't automatically see these pages.

## Start a dedicated server

Use the [public build](../README.md#build), Python 3.9+ on Linux, and a private directory on durable local storage. Keep this server exclusively for the library. Unload clears the entire server’s current page and attention state. Other clients do not take the library lock. Use a different port and store from your chat service.

In the repo root, replace the model path with an absolute filename. For a split model, use the first shard. Keep the same model, page settings and server build when restarting.

```bash
umask 077
export LLAMA_PVC_DIR="$PWD/pvc-store/library"
install -d -m 700 "$LLAMA_PVC_DIR"
export LLAMA_PVC_CUE_HOLD=0 LLAMA_PVC_CHUNK_SIZE=2048
export LLAMA_PVC_CHECKPOINT=1024 LLAMA_PVC_VRAM_HEADROOM_PCT=25
./build/bin/llama-server -m /absolute/path/to/model.gguf \
  --host 127.0.0.1 --port 8080 -np 1 -c 4096 -b 2048 -ub 128 \
  -ngl 99 --n-cpu-moe 40 --fit off -fa on -lv 4 --jinja \
  >>"$LLAMA_PVC_DIR/server.log" 2>&1
```

The example places the experts on the CPU. Confirm you have enough system memory for your weights. Set `LLAMA_PVC_CUE_HOLD=0` only for this text compiler so the token record includes the full input. Keep the log at verbosity 4 and avoid rotating it during a command. The client checks the server’s load, reuse and save messages. If you use `--api-key`, set `LLAMA_API_KEY` in the client environment. Keep the server on loopback and restrict access to trusted users.

## Try a two-page lookup

In a second terminal at the repo root, run the following commands. For a different port or log, put `--port NUMBER` or `--log FILE` before the command name.

```bash
export LLAMA_PVC_DIR="$PWD/pvc-store/library"
printf '%s\n' 'Gate code for the Halvorsen kiln yard: U23-9NNR.' | python3 tools/pvc_library.py compile manual -
printf '%s\n' 'Work order Juniper is assigned to the Halvorsen kiln yard.' | python3 tools/pvc_library.py compile orders -
python3 tools/pvc_library.py list
python3 tools/pvc_library.py stitch manual orders dispatch
python3 tools/pvc_library.py ask dispatch 'For work order Juniper, give the site and its gate code.'
python3 tools/pvc_library.py unload
python3 tools/pvc_library.py load orders
python3 tools/pvc_library.py ask orders 'Which site is work order Juniper assigned to?'
```

Look for Halvorsen kiln yard and `U23-9NNR` in the combined answer. The original orders page only contains the site. `ask NAME` selects the named page itself, so an explicit `load` is optional. `--limit 128` after the question sets the maximum answer length. The question and answer must fit the live window.

Check important answers against the source. The server can verify that it reused a page even when the model gives a wrong answer. [One wording change affected a short lookup](../receipts/stitching/README.md#public-cli-verification).

## Compile a repository overnight

Capture a specific revision and include filenames and line numbers. Run the command on a trusted repository. Review the selected files for secrets first.

```bash
repo=/absolute/path/to/project
rev=$(git -C "$repo" rev-parse --verify HEAD) &&
git -C "$repo" grep -I -n '^' "$rev" -- '*.py' '*.md' >"$LLAMA_PVC_DIR/project-$rev.txt" &&
python3 tools/pvc_library.py compile "project-$rev" "$LLAMA_PVC_DIR/project-$rev.txt"
```

Adjust the path patterns for your codebase. This example includes committed Python and Markdown text only. You can schedule the commands with your usual job runner. The next morning, use `list` and ask the saved page directly or stitch it to a smaller project brief. Check citations against that revision before editing. Large inputs need sufficient disk space, server request size and page capacity. Each stitch stores a full additional page.

## Bring an existing snapshot

```bash
python3 tools/pvc_library.py import reference /absolute/path/to/reference.pvc
```

Import copies the page and its matching `.pvc.last.tok` into the private store. Use only immutable, trusted inputs from the **same weights, tokenizer and page configuration**. The native format lacks a model fingerprint. Import checks structure, token bounds and the final state against the token record. It cannot prove who made the page or which weights produced it. Local file metadata detects later replacements, including changed GGUF shards. It is not a cryptographic signature.

## Operations and recovery

- Names accept 1–96 letters, digits, underscores or hyphens. Use a new name for each revision. The tool refuses to replace a registered name.
- `list` reads the catalog offline. The other commands use the dedicated server. Results are JSON. Errors go to stderr with a nonzero exit status.
- The tool rejects deltas, seeded pages, incomplete token records, unsupported layouts and symbolic links to page files. Ordinary active chat saves may contain partial records. Compile a clean text export for those.
- A verified save creates a `.library.json` entry that points to a randomly named session. A failed or interrupted request can leave unregistered files. Check the server log and let any in-flight save finish before inspecting them. Keep the store and logs private.
- `unload` checks for zero resident cells. Both source snapshots and the combined page stay on disk. The server may retain allocated memory. Reopen a page after a restart using its name.
- Run `python3 tools/test_pvc_library.py` for offline checks. See the [six-order experiment](../receipts/stitching/README.md) for measured results and limits.
