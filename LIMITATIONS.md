# Limitations

## Use and safety

- Run the server for trusted clients only. Bind it to `127.0.0.1` or a private network.
- PVC is on only when `LLAMA_PVC_DIR` names a directory. Without it the server behaves like upstream llama.cpp: a request's `session_id` is ignored, no page is written and the `/pvc/*` endpoints answer with an error.
- A request's `session_id` becomes a file name in the page store. Patch 0018 accepts only plain names (letters, digits, `.`, `_`, `-`, at most 128 characters, no leading `.`). `/pvc/save` and `/pvc/load` take such a name inside `LLAMA_PVC_DIR`, never a path. `tools/check_session_paths.py` sends bad names and paths to a running server, expects HTTP 400 for each, and checks that the store holds only the expected files. It does not search the rest of the file system.
- Any client that can reach the port can still read and change any session whose id it knows.
- Pages hold the conversation. Saved K/V tensors and token sidecars can reveal what was said. Page files are created with mode 0600 on POSIX systems (on Windows the default file permissions apply); keep the directory private too (`install -d -m 700`) and on durable storage. PVC never writes through a symbolic link: a link at the page path is replaced by the new page (its target is left alone), and a link at a temporary or sidecar path makes that save fail (see [docs/SWITCHES.md](docs/SWITCHES.md)).
- Pages are large. In the restart example a 68-cell page is 67.7 MB, plus a 66 MB recurrent-state sidecar (`.last.tok`). A 100,000-token page of Qwen4-35B-A3B is about 2.2 GiB.
- The `/pvc/*` endpoints are registered whenever PVC is on. Use `--api-key` if anyone else can reach the port.
- Load only pages you created. The loader checks the sizes it reads from a page against the file and the model before it allocates anything, but a page is not signed: a page written by someone else can still hold wrong state.
- Apply the whole series. Patch 0018 closes a session-id path traversal that exists in the intermediate patches 0005-0017.
- A page is written after the reply has been sent. Before you stop the server, wait for `PVC saved` in its log; on a slow disk the first save can take several seconds.

## Costs

The bullet points below summarize measurements taken with the development build of the same engine on an RTX 3080 10 GB, model experts on the CPU ([receipts/dev-build/](receipts/dev-build/README.md)). They were not measured again with this exact series. The model file was a Q4_K_M GGUF whose metadata names Qwen4-35B-A3B (sha256 `8f8e4bd9...`); its download source is not traceable.

In a separate December 9 test with the release build and the official ggml-org file on the same card ([receipts/speed/](receipts/speed/README.md)), the warm turn took 23.0 s with PVC and 2.1 s on the plain path at 100,000 tokens (26.1 s and 2.4 s at 200,000), and the next turn after a restart took 31.4 s with the page reload and 3.5 s with slot restore (30.6 s and 4.3 s at 200,000). [Reviewed recall](receipts/recall-review.md) was 5/5 on both paths at 100,000 tokens. At 200,000 it was 5/5 plain and 4/5 with PVC.

- **A warm turn re-reads the live window.** On a running server, the next turn of a 100,000-token conversation took 8.4 s to the first token with PVC and 1.5 s on the plain path (50,000 tokens: 4.9 s and 1.8 s). Plain llama.cpp processes only the new 195 tokens; PVC processes its 2,044-token window again. `LLAMA_PVC_GEN_MANIFEST=1` lets the window be reused (on three Tesla M40s at 200,000 tokens: 6.3 s with PVC, 5.9 s plain).
- **llama.cpp's slot restore is faster on restart when the next request extends the saved conversation.** After a restart, slot restore answered the next turn in 0.6-0.7 s on the RTX 3080 and 1.7 s on three M40s; the PVC page reload took 6.2-16 s on the RTX 3080 and 44 s on three M40s. Slot restore needs an explicit save call and the whole cache in GPU memory. When the saved request is re-sent unchanged, slot restore cannot rewind this model's recurrent state and re-reads the whole prompt (55 s at 50,000 tokens), while PVC answered from the page in 5.3 s.
- **Decode speed falls as the page grows**: 28.8, 26.9 and 22.5 tokens/s at 50k, 100k and 200k tokens with the page in GPU memory, and 0.56 tokens/s at 300k with the page in host memory. The plain path fell faster (20.8, 15.7, 10.9) and did not fit past about 210k tokens on 10 GB.
- **Recall at 200,000 tokens was 4/5 or 5/5 on both paths, depending on settings.** PVC scored 4/5 with `-ub 512` and 5/5 with `-ub 128` on the RTX 3080; the plain path scored 5/5 there and 4/5 on three M40s, where PVC scored 5/5. At 300k with the page in host memory PVC scored 3/5.
- **A page store that does not fit in GPU memory** made the development build abort (`GGML_ASSERT(buf != NULL && "tensor buffer not set")`) at 300k cells on 10 GB. This series reports it instead: in a test with a 2,000,000-cell store on the 10 GB card the save failed with an error naming `LLAMA_PVC_PREALLOC_CELLS`, no page was written and the server kept running ([receipts/oom/](receipts/oom/README.md)). The same failure while a long prompt is compiled into the page returned HTTP 500 with the same advice to that request, and the server kept answering.

## What a page depends on

- Reload a page only with the same weights, chat template, cache types and attention layout. With other combinations the page may be refused or give wrong answers.
- Keep a page and its sidecars (`.tok`, `.last.tok`, `.gen.tok`, `.seed.tok`, delta files `.d1` to `.d16`) together.
- Resend the whole conversation on every chat turn, with the assistant's actual replies. The server matches the resent tokens against the page record.
- Hybrid models (recurrent plus attention layers) also need the recurrent-state snapshot. A page joined from separately compiled parts cannot recreate every state a continuous prefill would produce.

## Scope

- One parallel slot (`-np 1`) is the supported setting. With PVC on and more than one slot, the server uses the unified KV cache and keeps slot 0 for PVC requests.
- With PVC on, a chat request that starts with a system message renders that message once more on its own.
- Speculative decoding with Qwen4's MTP layers is not supported in this build, with or without PVC.
- Model hooks exist for the qwen35, qwen35moe and qwen4exp graphs. [GPT-OSS 120B text sessions](receipts/gpt-oss-120b/README.md) were tested on a development build with MXFP4 weights, F16 keys and values, and `--swa-full`. Other GPT-OSS variants and quantized KV caches remain unverified.
- CUDA is the main tested backend. A CPU-only build passed the restart example; its speed and long pages on CPU were not measured.
- Without a GPU the page sizes itself to nothing and no page is written. Set `LLAMA_PVC_PREALLOC_CELLS` on CPU-only builds.
- Patches 0009-0011 change three CUDA kernels with no switch. They act on any NVIDIA GPU (and are compiled into HIP and MUSA builds) when narrow conditions match: a single-column F32 gather (0009); the tile flash-attention kernel at head size 256 with one query and at least 32,768 masked key positions (0010; on newer GPUs other kernels are usually chosen); top-k with k = 2,051 over long rows, only in builds whose CUB has no top-k of its own (0011). Their outputs were byte-identical to the stock kernels in the op tests in [receipts/op-identity/](receipts/op-identity/), which ran on a Tesla M40 (sm_52) only. Patches 0012-0017 are off unless their switches are set. They were tested on a Tesla M40 (sm_52) only.
- Patch 0019 automatically skips fully masked tiles for the four-query shape described in [SWITCHES.md](docs/SWITCHES.md). The saved outputs matched in one M40 development comparison. Other GPUs and models may select a different kernel.
- The optional switches in 0020 and 0021 apply process-wide, including requests without PVC. Extra graph padding still costs memory. Measure peak use on each GPU. The [million-cell test](receipts/compile-speed/README.md) used a synthetic prefix, a smaller microbatch and a fixed page allocation. It measured capacity and restart only.
- `GGML_CUDA_MMVDQ` is opt-in and is not bit-identical.
- Page capacity and recall are different things. A stored cell count shows capacity. Only a correct answer about a fact at a known position shows recall there.

## Not measured with this series

- Decode speed on a 300k-cell page with and without patches 0009-0011.
- The text-match path (patch 0008) on a forced token re-split.
- The M40 profile on a server with all experts on GPUs.
- The Docker image on a GPU (it was built only).

### Sliding-window test coverage

The [sliding-window capture checks](receipts/gpt-oss-120b/README.md#sliding-window-capture) cover a development run on GPT-OSS 120B and a synthetic CPU fixture with two KV heads. A separate synthetic single-KV-head configuration crashed on CPU after cold reload. Avoid relying on that configuration.

### Sampler history after PVC reuse

The server feeds the retained text tokens to the sampler before generation.
Tokens stored only in archived cells will be absent from repetition penalties
and other prompt-dependent sampling state. A marker outside the retained
window cannot activate a sampler that depends on seeing it.

To check this behavior on a CPU build, run
`python3 tools/check_pvc_sampler.py /path/to/llama-server /path/to/model.gguf`
with a small model that supports a 512-token context and token IDs through 75.
Repeat with `--host-store` to test host storage. The check uses a controlled
token preference and a presence penalty on ordinary, continued and compiled
prompts. It tests prompt history handling. It does not measure how often a
model repeats itself in free generation.
