# Which engine runs my model?

**PVC is a set of changes to llama.cpp.** A server runs one loaded engine configuration per process. Different configurations can use the same executable with different shared libraries, different weights and different launch settings. A change to one installation reaches another only when that installation loads the changed code.

For example, a machine can run a Qwen4 build with a single RTX card and a second machine can run the same model family with four Tesla cards. The first can use a draft token and the second can split a matrix across four devices. Those are independent optimizations. Neither requires a change to the model weights.

## Choose a source tree

| Workload | Build from this repository | What it provides |
|---|---|---|
| Qwen4, including the 35B-A3B family | [Main patch series](../patches/series) on the [main pin](../pins/llama.cpp) | Hybrid attention and recurrent state, page persistence and model-specific switches. See [switches](SWITCHES.md). |
| GPT-OSS 120B | Same main series | Attention-only reuse across the active window. [Restart evidence](../receipts/gpt-oss-120b/README.md). |
| DeepSeek V4.1 Flash 1214 | [Separate pin](../turbo/deepseek/llama.cpp) and [DeepSeek materializer](../turbo/deepseek/README.md#build) | Choose between session persistence, four-M40 kernels, the combination, or the experimental pipelined combination. |
| NemoChonk Nano 95B A7B Preview (AtomicChat Q4_K_M) | Hardware trial only | The Nano R1 engine described below is a separate build. This repository does not supply a reproducible Nano build. |

The two pins have different upstream code. Apply one series to a clean checkout of its own pin. In particular, do not append the DeepSeek patches to the main series. The [DeepSeek build table](../turbo/deepseek/README.md#build) gives the exact patch order.

## What is shared?

| Layer | What can be reused | What must be checked separately |
|---|---|---|
| Service management | A switcher, health checks and handoff policy code can manage multiple services. | Each service needs its own executable, library search order, working directory, port, hardware reservation and client profile. Local fleet automation is external to this release. |
| Inference engine | A compatible binary bundle can be installed on more than one host. | Match the server, server implementation, llama, ggml, CPU, CUDA and any extra kernel libraries. The same executable name or hash alone is insufficient. |
| Hardware tuning | A tested kernel may apply to several configurations. | Check architecture, model shapes, precision, available VRAM, draft placement and the logical order of devices. A layer split, tensor split and cache budget have different effects. |
| Model and draft | Compatible runs can read the same immutable weights. | Match quantization, tokenizer, chat template, optional projector and draft. Qwen MTP and DeepSeek DSpark use different draft paths. |
| Saved context | The same model and compatible configuration can restore a matching conversation prefix. | Provide separate private stores per profile. A changed prompt can shorten the reusable prefix. A changed model or launch configuration can invalidate the page entirely. |
| Handoff | A client can write notes, open another chat and read them back. | The client owns the trigger and checks the destination chat. A handoff starts a new history. It does not increase the model's native window or convert a page to another architecture. |

## Reference installations

Observed December 18, 2026. These are deployment examples. Only the build paths in the first table are distributed here. Cell counts are configured limits, not evidence of accuracy at those lengths.

| Model and host | Execution and memory | Native setting / PVC capacity | Evidence and limits |
|---|---|---|---|
| Deali, Qwen4 35B-A3B Q4_K_M on one 10 GB RTX 3080 | Q8 KV, GPU page store, sparse attention rows, one Q4_K_M MTP draft token, host expert offload | 8,192 / 188,416 | Live agent work with successive handoffs. The private RTX build adds changes beyond the main patch series. |
| Deali Q8_0 on a mixed M40 host | Four selected cards out of five. Equal tensor split, host-memory PVC. | 8,192 / 1,048,576 | The installed host bundle matches the host-memory fallback below. Full-depth throughput on the mixed host is unverified. |
| Deali Q8_0 on four 24 GB M40s | Equal tensor split with GPU-sharded PVC. A separate host-memory fallback uses a different ggml base library. | 8,192 / 1,048,576 | Both use the same server executable. Inspect the libraries to distinguish them. |
| Nano Q4_K_M on mixed M40s | Four 12 GB cards and one 24 GB card, layer split weights 15,12,24,14,17 in device order. F16 KV, GPU indexer, sparse path and CUDA graphs disabled. | 4,096 / 131,072 | R1 restored 131,072 cells and generated 256 tokens at 16.62 tokens/s. The answer matched the reference prefix. The longer completion was not tested in that run. |
| Nano Q4_K_M on four 24 GB M40s | Same R1 executable and libraries, equal split, separate local store. | 4,096 / 131,072 | Files checked. The mixed-host speed does not establish performance here. |
| Wren, DeepSeek V4.1 Flash 1214 IQ2_XXS on four 24 GB M40s | [C6 pipeline](../turbo/deepseek/PIPELINE.md) with Q8_0 DSpark on logical GPU 2, four prefill stages and one generation slot. | 4,096 / 1,048,576 | A development server restored 193,487 tokens, generated 1,448 at 10.63 tokens/s and then restored 195,440. The packaged build needs its own tests on the target hardware. |

A page file and the memory used during inference are separate. A file can live on disk or tmpfs while the active state is held in GPU memory or host RAM. Contents of tmpfs disappear at reboot unless a separate restore procedure copies them back. Keeping a one-million-cell capacity does not require a client to wait that long before handing off. The example PowerEdge Qwen clients request a handoff at 700,000 tokens and aim for 800,000. The DeepSeek client uses 300,000 and 350,000. The RTX task requests one at 131,072. These are external client policies, independent of the server flags.

## Identify a running build on Linux

Run as the account that owns the server. Select the actual inference process. A service manager may report a shell or Python supervisor as its main PID.

```bash
nvidia-smi --query-compute-apps=pid,process_name --format=csv
python3 tools/inspect-engine.py PID
```

Replace `PID` with the number for the server. The inspector reports the executable and mapped inference libraries with SHA-256 hashes. It reads no prompts, arguments, environment, weights or page contents. Hashes identify files on this host. For each build also record the upstream pin, patch order, compiler, CUDA target, model checksums, logical device order, launch settings and client template revision. Check for stale library paths after a rollout. Keep inventories containing local paths private.

## Move an optimization to another build

1. Identify the changed layer. For a CUDA kernel check the tensor types, widths, device capability, buffer ownership and batch sizes. For a PVC change check the model's attention and recurrent state, page layout and session identity rules.
2. Keep the old bundle and store intact. Materialize a separate tree and build into a new directory. Record the exact source diff. Use an unused port, a new private page directory and a reserved GPU. Do not mix individual shared libraries from unrelated builds.
3. Compare against the previous build on the same hardware with the same weights, prompt tokens, sampling settings, cache state and output budget. Run native, fresh PVC, resumed PVC and restart cases. Check tokens, recall, tool calls and prompt edits. A matching speed alone cannot establish correctness.
4. Record new prompt tokens/s, reused tokens, time to first token, generation tokens/s, draft acceptance and minimum free VRAM per card separately. Repeat cold and warm runs. Exercise short tails and long contexts over many turns. Verify memory stops falling after warm-up.
5. Switch only when idle. Verify the new PID, mapped files, health endpoint and saved-prefix behavior. Keep an independent rollback path to the old launch configuration and matching store. Reject an incompatible page and rebuild from the conversation if necessary. Never edit page identity bytes to force a restore.

A faster prefill shortens the wait for new input. A faster draft or decode kernel can shorten generation. Reusing a preamble avoids reading the matching prefix again. Measure each effect separately.
