# GPT-OSS 120B and PVC prefix reuse

GPT-OSS 120B can reuse a saved conversation after the prompt grows beyond the live context window. The server checks the saved token sequence and the amount of recurrent state the model requires. GPT-OSS uses attention only, so the correct state length is zero. Hybrid models must still supply the full recurrent state.

The server also counts a matching preamble once when it extends into the part of the prompt that would normally stay in the live cache. If the conversation changes, PVC can keep the matching preamble and process the new text from there. Sliding-window layers now follow the same page storage setting as full-attention layers.

## What we tested on GPT-OSS

We ran GPT-OSS 120B MXFP4 with F16 keys and values, full sliding-window allocation, one Tesla M40 with 12 GiB of VRAM and CPU expert offload. These are development build results. They cover text sessions on this configuration. We have not validated quantized KV caches, other GPT-OSS sizes or the experimental Qwen4 page library with GPT-OSS.

| Check | Observed result |
|---|---|
| Cross a 512-token window with a 590-token prompt | Reused 344 cells, processed 246 tokens and returned the exact random code from the earlier turn |
| Extend to 615 tokens | Reused the prefix and returned the same code |
| Replace the code after a shared 300-token preamble | Rejected the stale conversation, retained the preamble and returned the new code |
| Restart with an 8,192-token window and a saved page of 10,233 cells | Reused all 10,233 cells on an exact prefix match and processed a 15-token suffix |

The restart check used a copy of an existing page. The server generated 72 tokens at 12.64 tokens/s on that request. This measures generation only. Loading, processing the prompt and saving the page take additional time. A client that reformats earlier messages may reuse a shorter prefix.

### Settings to try

Use a dedicated directory for each model and compatible set of cache settings. Give each conversation a stable `session_id`. Start with F16 K/V and `--swa-full`. Keep the page on the GPU if it fits. With CPU expert offload, leave room for the live cache, page and compute buffers.

```bash
mkdir -p ./oss-pages
LLAMA_PVC_DIR="$PWD/oss-pages" LLAMA_PVC_GEN_MANIFEST=1 \
LLAMA_PVC_CHECKPOINT=1024 LLAMA_PVC_CHUNK_SIZE=4096 \
LLAMA_PVC_KEEP_LAST=128 LLAMA_PVC_PREALLOC_CELLS=90112 \
  ./build/bin/llama-server -m "$MODEL" -ngl 99 -ncmoe 35 \
  -ctk f16 -ctv f16 -c 8192 -np 1 -b 4096 -ub 256 -t 18 -tb 20 \
  -fa on --swa-full --fit off --no-repack --no-warmup --cache-ram 0 \
  --host 127.0.0.1 --port 8080 --jinja
```

This example assumes a local MXFP4 GGUF in `MODEL` and ample system RAM. The model file alone is about 59 GiB. At 72 KiB per cell, 90,112 F16 page cells take about 6.19 GiB before overhead. Adjust the allocation to fit your hardware. `LLAMA_PVC_HOST_STORE=1` moves the page to host memory and can cost substantial generation speed. See [switches](../../docs/SWITCHES.md) for capacity and eviction behavior.

## CPU regression checks

[check_pvc_boundary.py](../../tools/check_pvc_boundary.py) starts a local CPU server with a fresh temporary store. It tests a cold restart, a continuation, a changed token after the preamble and an invalid state length. It compares the compiled token count with the cell count and checks the byte-for-byte restore diagnostic on hybrid models. These tests check cache behavior independently of response quality.

```bash
python3 tools/check_pvc_boundary.py ./build/bin/llama-server "$MODEL"
python3 tools/check_pvc_boundary.py ./build/bin/llama-server "$MODEL" --host-store
```

Both runs passed on this patch series with the following models.

| CPU fixture | Expected state | Invalid record tested |
|---|---:|---|
| Llama stories15M Q4_0 | 0 bytes | Unexpected byte rejected |
| Qwen3.5 0.8B F16 checkpoint | 20,201,472 bytes | Missing state rejected |

The attention-only fixture was [stories15M-q4_0.gguf](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q4_0.gguf), SHA-256 `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04`. The hybrid test uses synthetic token IDs and does not depend on a particular fine-tune.

## Sliding-window capture

A small append used to copy the entire preallocated key and value tensors for every sliding-window layer to the host and back. PVC now gathers contiguous runs of keys together and writes only the updated key and value rows. This reduces the time between the end of generation and the next request. It does not change the page format.

We replayed the same two requests on a development build with GPT-OSS 120B MXFP4, four 24 GiB Tesla M40 cards, F16 keys and values, full sliding-window allocation, and 1,056,768 preallocated cells. These are single observations from the server log. Each interval starts at the end of generation and ends when the page write finishes. It includes capture and disk I/O.

| Saved page | Previous | Updated |
|---|---:|---:|
| First turn, 108 cells | 44.10 s | 0.45 s |
| Follow-up, 144 cells | 62.97 s | 0.14 s |

The follow-up reused 76 cells and returned the exact random code. The final 10,617,576-byte page and 416-byte token record matched the previous build byte for byte. The updated server also loaded an existing 5,640-cell page and reused 5,313 cells on a longer prompt.

### Repeat the CPU checks

[check_swa_capture.py](../../tools/check_swa_capture.py) generates a small untrained fixture with alternating attention layers, four attention heads, and two KV heads. It checks both default and host storage. Use NumPy and the GGUF Python package from the materialized llama.cpp source tree. For example, from the repository root run

```sh
PYTHONPATH=src/llama.cpp/gguf-py python3 tools/check_swa_capture.py ./build/bin/llama-server
```

A separate synthetic configuration with two attention heads and one KV head crashed during CPU inference after a cold reload on both the original and updated builds. That configuration remains unverified.
