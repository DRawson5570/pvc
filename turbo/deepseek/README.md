# DeepSeek V4.1 Flash 1214

**Experimental Linux port.** Choose persistent sessions, four-GPU acceleration, or both. This directory uses [llama.cpp at dd6b0fa](https://github.com/ggml-org/llama.cpp/commit/dd6b0fadf77357ac8ddd51b597ae72322e8237b1). The main PVC series uses a different upstream revision. Start from a fresh source directory for each build.

[Measurements and limitations](../../receipts/deepseek41/README.md) · [Source patches](patches/) · [Back to PVC](../../README.md)

## Build

From the root of this repository, choose **one** mode.

| Mode | Patches | Intended use |
|---|---|---|
| `pvc` | 0001–0003 | Session save and restore, startup prefixes, automatic prefix replacement |
| `turbo` | 0004 | Four-M40 kernels and scheduling, upstream context handling |
| `both` | 0001–0004 | The combination used for the development speed tests |
| `pipeline` | 0001–0005 | [Experimental pipelined prefill](PIPELINE.md) with PVC, Turbo, memory ceilings and safe handling of short tails |

For the four-M40 profile, use x86-64 Linux with AVX, shared libraries, CMake, Git and a CUDA toolkit supporting sm_52. The original machine used CUDA 11.8 with GCC 11. We also compiled the package with CUDA 12.4 and GCC 13. Set the host compiler to match your toolkit.

```bash
bash turbo/deepseek/materialize.sh both src/ds41-both
cmake -S src/ds41-both -B build/ds41-both -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=52 -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build/ds41-both --parallel 8 --target llama-server
```

For pipelined prompt processing use the [pipeline build and launch commands](PIPELINE.md#build-and-compare). The new mode requires its own tree and explicit runtime activation.

For acceleration alone substitute `turbo` for `both` throughout the commands. The script fetches the [pinned commit](llama.cpp), checks its identity, applies only the requested patches and refuses an existing destination. Set `LLAMA_UPSTREAM` to a Git mirror if necessary.

### Four-M40 launch

Use a dedicated machine. The [reference launcher](serve-m40.sh) assumes **exactly four visible 24 GB M40s**, a 51 GiB expert cache, CPU workers on cores 0–19 and eight staging threads on logical CPUs 20–27. The lab host had two Xeon E5-2690 v2 CPUs and about 204 GiB of system RAM. The target was DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS in seven GGUF shards with its matching Q8_0 DSpark draft. Supply the first shard and the separate draft file. Weights are external.

```bash
install -d -m 700 "$PWD/pvc-store/ds41"
bash turbo/deepseek/serve-m40.sh build/ds41-both/bin/llama-server \
  /path/to/first-shard.gguf /path/to/dspark-Q8_0.gguf "$PWD/pvc-store/ds41"
```

For the `turbo` build, use its corresponding executable and omit the directory argument. The native context in that launch is 4,096 tokens. The combined profile requests a 1,048,576-token page capacity alongside the 4,096-token live setting. That is a capacity setting. Long-context accuracy and memory requirements at that depth remain unverified here.

The accelerator assumes one model, one slot and matching tensor layouts. It stores model-specific device pointers for the process lifetime. Restart to change models. Unsupported layouts or insufficient VRAM can abort the process. Keep this test server on loopback and isolated from production traffic. The launch does not change drivers or firmware.

### Sessions without Turbo

Use ordinary device placement suitable for your model. This example builds the CPU variant to check compilation. Large models still require sufficient memory and compute.

```bash
bash turbo/deepseek/materialize.sh pvc src/ds41-pvc
cmake -S src/ds41-pvc -B build/ds41-pvc -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build/ds41-pvc --parallel 8 --target llama-server
install -d -m 700 "$PWD/pvc-store/ds41-pvc"
LLAMA_PVC_DIR="$PWD/pvc-store/ds41-pvc" LLAMA_PVC_MAX_TOKENS=8192 \
  LLAMA_PVC_AUTO_PREAMBLE=1 build/ds41-pvc/bin/llama-server \
  -m /path/to/first-shard.gguf -np 1 -c 4096 --cache-ram 0 --no-context-shift \
  --jinja --alias ds41-turbo --host 127.0.0.1 --port 18098
```

## Check session reuse

Both page-enabled examples above accept the following request. In another terminal, run it once, wait for the server to log a save and repeat with a new ID and a new question. Look for a message about recording and then reusing the preamble.

```bash
curl --fail-with-body http://127.0.0.1:18098/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"ds41-turbo","session_id":"ses_example_a","cache_prompt":true,
    "messages":[
      {"role":"system","content":"You answer practical questions about the ocean for a museum. Keep answers short and use plain language."},
      {"role":"user","content":"What makes a lighthouse visible at night?"}
    ],"max_tokens":256
  }'
```

- **Continue the same chat.** Keep the ID and resend the complete conversation. PVC restores fully evaluated positions when token prefixes match. The last sampled token can be part of the next suffix. Check the server’s restored count after a restart.
- **Start a fresh chat.** Automatic prefix reuse works on eligible first turns with a system and user message and a named ID starting with `ses_`. The server renders two synthetic questions to locate the shared prefix and checks it against the incoming tokens. It keeps one rotating main prefix and a separate auxiliary prefix for eligible anonymous requests. Changing the system text, tool order, date or directory can require another first read.
- **Keep pages private.** Use one owner-only directory per process, with separate stores for different builds. Keep the exact startup command, model files and draft stable across restarts. A session ID is a lookup key. Anyone with access to the server could reuse a known ID. The unencrypted files can contain private text, instructions and tools. Never load untrusted pages.
- **Watch memory.** Compressed attention and index rows stay resident. Memory scales with page capacity. Choose a multiple of 256 between the live setting and the model’s trained context. This backend supports a single text slot without adapters, a vision projector or full sliding-window retention. Its files are specific to this port.

## What the accelerator changes

| Area | Implementation |
|---|---|
| Transfers | Reuse pinned host buffers and skip zero expert rows when sending CPU results to the GPU. |
| Expert routing | Mirror frequently used experts in free GPU memory. Run shared expert work while the CPU handles other routes. |
| Computation | Split selected Q5_K matrix rows across four devices. Fuse eligible CUDA operations and vectorize IQ1_M calculations on x86. |
| Repeat work | Reuse compatible execution graphs and views into the attention window. |
| Disk reads | Start target Engram lookups during drafting. Fetch later rows while earlier work runs. |

The included launcher sets the lab switches. Some paths are compiled directly into the binary. Build a separate `pvc` tree for a comparison without any Turbo changes.

## Measure your machine

Run only on a disposable combined server with a fresh store. The client makes a warm-up request followed by a separate coding request with a tool schema. It executes no returned code. It prints the visible answer, timings and a digest of the complete assistant message. Inspect the answer and compare like-for-like token counts, settings and cache state. A different digest requires review.

```bash
python3 turbo/deepseek/benchmark.py --disposable
```

The harness does not evict the host file cache. Record whether the relevant model pages are already resident. The recorded results and their offline validator are [here](../../receipts/deepseek41/README.md).
