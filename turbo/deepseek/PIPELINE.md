# Pipelined prefill for DeepSeek V4.1 Flash 1214

[Choose a build](README.md#build) · [Engine map](../../docs/ENGINES.md) · [Source patch](patches/0005-pipelined-prefill.patch)

This optional four-M40 build overlaps work while the server reads **new prompt tokens**. A PVC restore skips the matching prefix first. One client still owns the generation slot. DSpark still proposes up to three tokens at a time.

## Build and compare

Use the [four-M40 prerequisites](README.md#build) and a separate build directory. To compare against the previous combined engine, build `both` in a second tree and use separate private stores. Run one instance at a time on a dedicated host. Keep the device order fixed.

```bash
bash turbo/deepseek/materialize.sh pipeline src/ds41-pipeline
cmake -S src/ds41-pipeline -B build/ds41-pipeline -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=52 -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build/ds41-pipeline --parallel 8 --target llama-server
umask 077
install -d -m 700 "$PWD/pvc-store/ds41-pipeline"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
  WREN_PREFILL_PIPE=1 WREN_PREFILL_PIPE_LOG=1 \
  bash turbo/deepseek/serve-m40.sh build/ds41-pipeline/bin/llama-server \
  /path/to/first-shard.gguf /path/to/dspark-Q8_0.gguf \
  "$PWD/pvc-store/ds41-pipeline" >pipeline.log 2>&1
```

Use a fresh log for each launch. The diagnostic log can grow quickly. Omit `WREN_PREFILL_PIPE_LOG` after validation. Turning off the scheduler alone leaves compiled changes to expert routing and CUDA kernels in place. Select `both` for the original combined engine.

## Execution path

1. The server checks session identity and the supplied token prefix. It restores a matching page or starts a fresh prefill. Changing the launch command can invalidate a page even when the model filename stays the same.
2. The DSV4 scheduler looks for consecutive, single-sequence, causal microbatches without requested output logits. The reference launch uses a 256-token batch and 24-token microbatches. Unsupported shapes and a short eligible prefix stay on the serial path.
3. Each stage has a FIFO worker. Different microbatches can run on different GPUs at the same time. The scheduler assigns each in-flight microbatch a private graph, a view of the corresponding memory positions and expert-copy state. GPU events and host staging order cross-device transfers. Peer DMA stays off.
4. The CUDA backend can reuse quantized activations, sorted routing IDs and dequantized FP32 expert weights. Cache uploads invalidate affected entries. The pipeline disables CUDA graph capture because stage workers share streams. Prompt rows that produce outputs return to the normal decode path. The draft receives the original row order.
5. **Two to four token tails stay on the persistent worker.** R22 partitions selected matrix products across cards and caches weight replicas by host thread. Temporary workers used to recreate the replicas on later turns, eventually exhausting a GPU. Routing these tails through the persistent worker keeps one set of replicas per process. The guard is in `eligible_ubatch` in `src/llama-prefill-engine.cpp`.

## Memory budget

The reference server uses four 24 GB M40s. The logical device order is the order exposed to CUDA. All numbers below are MiB. Use the same order for the split, cache ceilings and draft device.

| Logical GPU | Split weight | Expert cache ceiling | Extra allocation | Free after five development test turns |
|---|---:|---:|---|---:|
| 0 | 12 | 12,032 | Pipeline and replicas | 1,329 |
| 1 | 15 | 14,336 | Pipeline and replicas | 1,350 |
| 2 | 9 | 8,832 | Pipeline, replicas and 7,535 MiB DSpark model buffer | 1,440 |
| 3 | 15 | 14,976 | Pipeline and replicas | 1,773 |

The launcher retains the original `--moe-cache-mib 52224` upper bound. Per-card ceilings sum to 50,176 MiB. Each device rounds down to whole slots. Unused capacity stays on that device. The cache split alone does not account for model buffers, the draft, CUDA workspaces, KV state or replicas. Measure free memory at runtime.

| Variable | Reference value | Effect |
|---|---|---|
| `WREN_PREFILL_PIPE` | `1` to opt in | Requires a pipeline build. The launcher defaults to off. |
| `WREN_PREFILL_PIPE_SLOTS` | `4` | Two to four in-flight microbatches. Reduce to two for less workspace. |
| `WREN_PREFILL_PIPE_SAFETY_MIB` | `512` | Extra headroom checked on each device before allocating the pipeline pool. This check cannot guarantee that later allocations fit. |
| `WREN_MOE_CEILINGS_MIB` | `12032,14336,8832,14976` | Comma-separated ceilings in logical GPU order. The engine only shrinks each device's original share. |
| `WREN_F32_RESERVE_MIB` | `1792` | Memory left outside the FP32 hot-expert arena at allocation time. Other parts of the engine may use it. |
| `WREN_PREFILL_PIPE_LOG` | `1` for diagnostics | Print stage timings, gate decisions and counters. |

For controlled comparisons, set `WREN_F32_MAX_ENTRIES` to bound the FP32 arena, or set `WREN_NO_F32_CACHE` to disable it. `WREN_NO_SKIP_ZERO` disables the empty-slot shortcut. `WRENPIPE_COPYLOG`, `WRENPIPE_SPLITLOG`, `WRENPIPE_DUMP_SPLITS` and `WRENMMIDLOG` add verbose diagnostics. These presence switches must be unset to disable them.

## Check the fix

Run `python3 turbo/deepseek/test-pipeline.py` for the offline launcher and log-checker tests. These tests require no GPU.

On a disposable instance, run several successive turns with a matching session ID. Use the same complete token history each time and append 505, 505, 503, 504 and 505 new prompt tokens. Keep generated tokens in the history. The exact tail depends on page boundaries and the template. Vary the suffix by a few tokens if no short tails appear. Record the expected answer and inspect it on each turn. Monitor all four cards during the run.

```bash
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv -l 1
# In another terminal, after several turns
python3 turbo/deepseek/check-pipeline.py pipeline.log
```

The offline checker requires two restores, two observed R22 tail decisions, four-stage execution and one allocation per logged weight. It rejects CUDA errors, repeated replicas and insufficient coverage. It cannot prove output quality or long-run memory stability. Compare the answers and token counts independently. Inspect per-card free memory after warm-up. If a server keeps restarting, save its first error, stop retries and return to the previous bundle and its matching store. Do not discard the saved conversation.

## Scope of the measurements

A development server reused the 4,893-token preamble and produced the expected reference at the start of all five answers. The final three turns left minimum free VRAM at 1,329 MiB. Two four-token tails exercised the fix. The same process restored a 193,487-token conversation, read 506 new tokens, produced 1,448 tokens at 10.63 tokens/s, saved 195,440 evaluated tokens and restored them on the next turn. The last emitted token can remain unevaluated until the following request.

These observations cover one deployment with a separate local parser overlay. The package uses the parser from the pinned tree. The [earlier coding measurements](../../receipts/deepseek41/README.md) describe different builds and context lengths. Repeat correctness, memory and throughput measurements on your hardware.
