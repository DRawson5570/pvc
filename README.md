# PVC: Paged Virtual Context for llama.cpp

PVC saves the work [llama.cpp](https://github.com/ggml-org/llama.cpp) does when it reads a conversation. Restart the server, resend the conversation with the same session ID and PVC can pick up from the matching saved state. Your model weights stay unchanged.

**New · [PVC Turbo for DeepSeek V4.1 Flash](turbo/README.md)**

On four 24 GB Tesla M40s, a development build generated the same 1,008-token coding answer at **15.69 tokens/s** with a cold lookup table and **16.21 tokens/s** with a warm one. The corresponding controls ran at 14.13 and 16.07 tokens/s. [Compare the runs and output checks](receipts/deepseek41/README.md).

[Which engine runs my model?](docs/ENGINES.md) explains how the source trees, GPU libraries, drafts and page stores fit together. It includes an installation matrix and a Linux tool for checking the libraries a running server actually loaded.

## Choose a build

| I want to… | Start here |
|---|---|
| Resume Qwen4 or GPT-OSS sessions after a restart | [Main PVC build](#build) · [Restart example](#run-restart-and-recall) · [GPT-OSS 120B results](receipts/gpt-oss-120b/README.md) |
| Reuse a DeepSeek session or a common chat preamble | [DeepSeek PVC](turbo/deepseek/README.md#build) |
| Overlap DeepSeek prompt processing across four M40s | [Experimental pipeline, memory budget and recovery](turbo/deepseek/PIPELINE.md) |
| Accelerate DeepSeek on four M40s | [PVC Turbo, with or without session storage](turbo/deepseek/README.md#four-m40-launch) |
| Prepare a Qwen4 reference and reuse it across jobs | [Page library and stitching](docs/LIBRARY.md) |

DeepSeek is experimental and uses its own pinned llama.cpp revision. Choose one build path. The instructions below cover the main PVC series.

[Watch the walkthrough (4:12)](https://drawson5570.github.io/pvc/#video) · [Measurements](#measured) · [Limitations](LIMITATIONS.md) · [MIT license](LICENSE)

<details>
<summary>Video chapters</summary>

- [0:00 · Faster generation at 300,000 tokens](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=0)
- [0:20 · Read once and save the work](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=20)
- [0:40 · Persistent sessions after a restart](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=40)
- [0:57 · Reusable pages and shared snapshots](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=57)
- [1:17 · Verifying 60 restores](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=77)
- [1:34 · Long-range recall after four hours](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=94)
- [1:55 · Beyond the native context window](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=115)
- [2:16 · A library of prepared pages](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=136)
- [2:35 · Latest stitching results](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=155)
- [2:55 · How PVC stores keys and values](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=175)
- [3:14 · Building a page one chunk at a time](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=194)
- [3:34 · Attention across the page and live window](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=214)
- [3:52 · Try PVC locally](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=232)

</details>

## Highlights

- **GPT-OSS 120B.** PVC reused all 10,233 saved cells after a restart with an 8,192-token window. The test used MXFP4 weights and F16 KV cache. [Restart results](receipts/gpt-oss-120b/README.md)
- **Recalling the original brief.** About four hours into one agent session, the agent was asked to recite, word for word, the 34-line brief it had read at the start. With **380,575 tokens** in its context it reproduced **all 34 lines exactly**. The session went on to 525,700 tokens and was still writing at 16.8 tokens/s. (Qwen4-35B-A3B Q8_0, three Tesla M40s, development build; [receipt](receipts/agent-session/README.md))
- **2.57× faster prompt compilation on a large page.** With 485,129 cells already saved, compiling 10,000 more tokens took 198.11 seconds, down from 509.17. The page and all four sidecars matched byte for byte. One paired development run on four Tesla M40s, Qwen4-35B-A3B Q8_0. [Measurements and limits](receipts/compile-speed/README.md)
- **Fast at 300,000 tokens.** The first reads finished 4.7 seconds apart. Generating 384 tokens took 22 seconds with PVC and 84 seconds with plain llama.cpp. Decode speed reached **17.33 tokens/s with PVC, 4.58 without**, on four Tesla M40s ([receipt](receipts/m40-300k/README.md)). At 200,000 tokens on three M40s: 19.51 against 6.21 ([receipt](receipts/dev-build/README.md)). Development build, earlier Q4_K_M file.
- **Far past the native window.** In July, Qwen3.6-35B-A3B (huihui build), with a **262k native context window**, held a page of about one million tokens through PVC, and a code planted **990,000 tokens back came back exactly**: 3.8× its native window. A separate set of questions on the k4v4 store scored 6/6 at 262k, 6/7 at 400k and 4/7 at 600k. ([receipt](receipts/july-990k/README.md))
- **Saved every turn, survives restarts.** The page is written at the end of every turn with no save calls; restart the server and the next turn picks the session up from its page ([example](#run-restart-and-recall)).
- **[Stitching](docs/LIBRARY.md).** The library CLI reused all 16,384 reference tokens and replayed 4,096 work tokens in 60.06 seconds on an RTX 3080. The model found [all six codes in both lookup formats](receipts/stitching/README.md).

## What a follow-up costs

On a warm follow-up with 200,000 tokens of history on an RTX 3080, plain llama.cpp started answering in **2.38 seconds** and PVC in **26.05 seconds**. PVC reused 197,956 tokens, compiled 578 more and processed a 2,044-token live window. [Timings](receipts/speed/README.md) · [Server log](receipts/speed/runs/final-pvc200k-ub128/200k/B/server-B1.log#L303)

Compilation took **6.15 seconds** of that 26-second wait. Short follow-ups can skip compilation entirely. In a separate [coding session on four M40s](receipts/restore-checks/server_log_pvc_lines.txt) with our development build, **38 of 60 follow-ups** needed zero new tokens compiled. The model still processed the live window. [See the 60 restore checks at 1:17](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=77).

In a [development run on an RTX 3080](receipts/dev-build/s/rtx3080/results_host/300k/B/server-B1.log#L433-L440) with the page in host RAM, PVC reused 297,956 tokens. Compiling [the previous 384-token reply and a 194-token follow-up](receipts/dev-build/s/rtx3080/results_host/300k/B/warm_prompt_meta.json) took **6.81 seconds**. The [first token arrived after 27.26 seconds](receipts/dev-build/s/rtx3080/results_host/300k/B/result.json#L517-L521).

## What it does

A normal llama.cpp server keeps a conversation's attention state (the KV cache) in memory.
Upstream llama.cpp can already keep that state beyond one request in two ways:
`--cache-ram` keeps recent prompt caches in host memory while the server runs, and
`--slot-save-path` with `POST /slots/{id}?action=save` and `?action=restore` writes a slot to a file and reads it back when a client asks for it.

PVC adds a page store beside the KV cache. It builds the page one small chunk at a time. It saves each chunk’s attention data to the page, then clears the live attention cache for the next chunk. The model can still attend to earlier chunks without encoding them again. On hybrid models, the recurrent state carries across chunks. [Watch how this works at 3:14](https://drawson5570.github.io/pvc/video/pvc.mp4?v=10#t=194) · [Compilation loop](patches/0005-PVC-server-sessions.patch#L2545-L2608)

- Every turn is saved by itself. At the end of a turn the server copies the session's cells into the page and writes it to a file named after the session. Clients send a `session_id`; they make no save or restore calls.
- The page does not have to fit in the live cache. The live window (`-c`) can stay a few thousand cells while the page holds the long history, in GPU memory or, much slower, in host memory.
- Decode holds up better at depth. With this release build on an RTX 3080 (official model file, experts on the CPU), decode ran at 14.89 tokens/s with PVC and 14.87 on the plain path at 100,000 tokens, and at 13.39 and 10.25 at 200,000 tokens. The host was shared with other work, and the 200k plain phase ran under heavier load, so part of that gap may be load ([receipts/speed/](receipts/speed/README.md)).

On the next turn, even after a restart, the server loads the page and matches the resent conversation against the page's token record.
It reuses the matching cells and processes the rest again: the newest part of the conversation, which includes the previous reply and the live window.
In the restart example below the page holds 68 cells and 32 of the 97 prompt tokens are reused.
At 100,000 tokens a warm turn re-reads a 2,044-token window, so a warm turn on a running server is slower than plain llama.cpp's (see [LIMITATIONS.md](LIMITATIONS.md)).
The model attends to the page and the live cache together.
For hybrid models such as Qwen4 the page also holds the recurrent state.

The experimental [page library CLI](docs/LIBRARY.md) can join a saved reference and a work page into a separate Qwen4 snapshot. Attaching that snapshot automatically to an active chat is still planned.

The series also carries CUDA decode work for older NVIDIA GPUs (Tesla M40, sm_52).
Most of it is off unless you turn it on. With the nine switches of the M40 profile on, decoding gave the same tokens and top-5 log-probabilities as with them off (see Measured). `GGML_CUDA_MMVDQ` is not bit-identical and stays opt-in.

## What is in the series

The main patches in [patches/](patches/) apply in order to the commit in [pins/llama.cpp](pins/llama.cpp). The [DeepSeek patches](turbo/deepseek/patches/) use a separate checkout.

| Patches | What they do |
|---|---|
| 0001-0003 | CUDA fixes and switches for older GPUs: separate argsort keys, CUDA graphs below Volta when asked, an opt-in float mat-vec for GPUs without DP4A |
| 0004-0005 | PVC in the engine and in the server |
| 0006-0007 | Qwen4 loading fixes and a long-page fix for its sparse-attention indexer |
| 0008 | Accepts a page record that matches the prompt as text when the tokenizer splits it differently |
| 0009-0011 | CUDA kernels for long pages, written for the Tesla M40 (by Astra). They have no switch: they run on any NVIDIA GPU when their narrow shape conditions match (see [docs/SWITCHES.md](docs/SWITCHES.md#default-on-items-to-review)). Their outputs were byte-identical to the stock kernels in op tests on a Tesla M40 (sm_52); other GPUs were not tested |
| 0012-0017 | Tesla M40 mat-vec and fusion work, mostly behind switches |
| 0018 | Keeps session files inside the page store: plain session ids only, and `/pvc/save` and `/pvc/load` take a name, not a path |
| 0019 | Skip fully masked Flash Attention tiles during four-query prefill at head size 256 on long inputs |
| 0020 | Opt into Maxwell MoE matrix multiplication and CUDA segmented radix sort independently |
| 0021 | Allow graph allocations to grow between microbatches, with up to 8 MiB of padding per tensor when enabled |
| 0022 | Clear new page buffers on their backend before restoring earlier cells |
| 0023 | Optionally save contiguous page data in parallel across devices on POSIX |
| 0024 | Reuse attention-only prefixes across the live window, count the preamble once and honor host storage on sliding-window layers |
| 0025 | Update only captured sliding-window rows in place |
| 0026 | Initialize stateful samplers with retained prompt tokens after a PVC continuation or input compilation |

Every switch is documented in [docs/SWITCHES.md](docs/SWITCHES.md).
Patches 0004 and 0005 are large (about 5,900 and 2,900 lines); they were not split, because the parts depend on each other and splitting them by hand would need each step rebuilt and retested.
Some commit messages quote timings from development runs. Only the numbers in this README, LIMITATIONS.md and docs/SWITCHES.md are backed by files in [receipts/](receipts/).

## Build

For DeepSeek, use the [separate build instructions](turbo/deepseek/README.md#build). For the main series, you need Git, CMake 3.24 or newer, a C++17 compiler, Python 3 for the example scripts and, for NVIDIA GPUs, the CUDA toolkit.
From this directory:

```bash
bash tools/materialize.sh src/llama.cpp
cmake -S src/llama.cpp -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel 8 --target llama-server
```

`materialize.sh` fetches the pinned llama.cpp commit and applies every patch with `git am`.
Set `CMAKE_CUDA_ARCHITECTURES` to your GPU (`52` for a Tesla M40, `86` for an RTX 30-series, `"52;86"` for both).
If `nvcc` is not on your `PATH`, add the toolkit's `bin` directory. If the linker cannot find `libcudart`, add the toolkit's `lib64` directory to `LD_LIBRARY_PATH`.
For a container build: `docker build -t pvc .` (CUDA 12.0, sm_52 and sm_86). The image builds ([receipts/docker/](receipts/docker/README.md)). It was not run on a GPU for this release: no host with the NVIDIA Container Toolkit was available.

## Model

The Qwen4 restart example uses the Q4_K_M GGUF of Qwen/Qwen4-35B-A3B published by ggml-org:
<https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF>. It is split into three files:

| File | sha256 |
|---|---|
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

```bash
for i in 1 2 3; do
  curl -L -O "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf"
done
sha256sum Qwen4-35B-A3B-Q4_K_M-*.gguf
```

Pass the first file to `-m`; llama.cpp loads the other two from the same directory.
The hashes above match the Hugging Face API's LFS hashes for these files ([receipts/official-model/download/](receipts/official-model/download/)).

## Run: restart and recall

Use a private directory on durable storage for the pages.
Pages contain the conversation.
`LLAMA_PVC_PREALLOC_CELLS` fixes the page capacity. Without it the page sizes itself from free GPU memory.

```bash
install -d -m 700 "$PWD/pvc-store"
LLAMA_PVC_DIR="$PWD/pvc-store" LLAMA_PVC_PREALLOC_CELLS=16384 ./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -c 4096 -np 1 \
  --host 127.0.0.1 --port 8080
```

In a second terminal:

```bash
python3 tools/session_example.py remember
```

Wait until the server log shows `PVC saved: ... cells`, then stop the server (Ctrl-C) and start it again with the same command. Then:

```bash
python3 tools/session_example.py recall
```

The example sends a `session_id` with each request and resends the whole conversation, as a chat client does.
On the second run the server log shows `PVC loaded: ... cells` before the answer.
The answer alone does not prove the page was used, because the conversation is resent. Check the log line too.

Session ids must be plain names: letters, digits, `.`, `_` and `-`, at most 128 characters. `tools/check_session_paths.py --store "$PWD/pvc-store"` sends bad session ids and paths to a running server, expects each to be refused, and checks that the store holds only the expected files.

Pages are large: the example's 68-cell page is 67.7 MB plus a 66 MB recurrent-state file. Without `LLAMA_PVC_DIR` PVC is off and the server behaves like upstream llama.cpp for every model upstream can load ([receipts/pvc_off_equivalence/](receipts/pvc_off_equivalence/README.md)); patches 0006-0007 add Qwen4 support that upstream lacks.

Keep one parallel slot (`-np 1`). Read [LIMITATIONS.md](LIMITATIONS.md) before you expose the server to anyone else.

## Supported hardware

This section covers the main series. See the [DeepSeek hardware requirements](turbo/deepseek/README.md#four-m40-launch) for Turbo.

- NVIDIA GPUs with CUDA. Tested on a Tesla M40 (sm_52) and an RTX 3080 (sm_86), built with CUDA 11.8.
- Tesla M40 notes:
  - Build with `-DCMAKE_CUDA_ARCHITECTURES=52`. CUDA 11.8 with gcc 11 is known to work.
    CUDA 11.8 does not accept newer gcc versions. Point it at gcc 11 with `-DCMAKE_CUDA_HOST_COMPILER=g++-11`.
  - A 12 GB M40 cannot hold all of Qwen4-35B-A3B. Keep the experts on the CPU with `--n-cpu-moe 40` and the rest on the GPU with `-ngl 99`.
  - The M40 numbers below were measured with these nine switches, all off by default. Eight have op-level
    byte-identity receipts; `GGML_CUDA_GRAPHS_BELOW_AMPERE` launches the same kernels from a captured graph and has
    none of its own (details in [docs/SWITCHES.md](docs/SWITCHES.md#m40-profile)):

    ```
    GGML_CUDA_GRAPHS_BELOW_AMPERE=1 GGML_CUDA_MMVQ_SMALLK_ITERS=2 GGML_CUDA_MMVQ_FUSE_OLD=1
    LLAMA_QWEN4_FUSE_SPLIT=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1
    GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1 GGML_CUDA_MMVF_MULTI_ROW=2
    ```
- CPU only: builds without CUDA and passed the restart example ([receipts/cpu/](receipts/cpu/README.md)). Set `LLAMA_PVC_PREALLOC_CELLS`, because without a GPU the page has no memory to size itself from. CPU speed was not measured.

## Measured

All numbers below come from files in [receipts/](receipts/). [receipts/BUILDS.md](receipts/BUILDS.md) names the binary behind each run. The five-fact scores include [12 correct answers the original scorer missed across six replies](receipts/recall-review.md).

[Compile and save checks for patches 0019–0023](receipts/compile-speed/README.md) cover a CPU server, allocator boundaries and CUDA compilation for sm_52 and sm_86. The GPU timings in that report come from development builds. The earlier results below describe the series through patch 0018.

The GPU, Tesla M40 and earlier CPU rows ran the release build made just before a last post-review check. That check led to four small fixes in the `/pvc` routes and in how a failed end-of-turn capture is logged, and to one unused export being removed. The 18 post-review patches were verified on a CPU-only build only; the CUDA build was compiled but not run on a GPU ([receipts/post-review/](receipts/post-review/README.md)).

Two model files were used:

- the official ggml-org Q4_K_M (see [Model](#model)) on an RTX 3080 10 GB;
- for the Tesla M40 and CPU runs, an earlier Q4_K_M GGUF whose metadata names Qwen4-35B-A3B (sha256 `8f8e4bd9b97bbfa6eba2c3535ecbccb281ccc8687a80c0cd82e24ed402eb73c5`). Its download source is not traceable, and its metadata differs from the official file (an imatrix quantization; [receipts/official-model/earlier-file/](receipts/official-model/earlier-file/gguf-metadata.txt)).

| What | Model, hardware | Result | Receipt |
|---|---|---|---|
| Stranger's pass | earlier file, Tesla M40; official file, RTX 3080 | A fresh clone of this repository, built and run exactly as this README says: on both cards the restarted server loaded the page (68 cells), reused 32 of 97 tokens and answered `LILAC-20820`; `check_session_paths.py` 13 of 13 | [notes](receipts/stranger-pass/README.md) |
| Speed and recall at 100,000 tokens | official file, RTX 3080, release build | Decode 14.87 tokens/s plain, 14.89 with PVC; cold read 542 s and 539 s; recall 5/5 on both; warm turn 2.1 s plain, 23.0 s with PVC; restart to next turn 3.5 s with slot restore, 31.4 s with the page reload | [notes](receipts/speed/README.md) |
| Speed and recall at 200,000 tokens | official file, RTX 3080, release build, `-ub 128` | Decode 10.25 tokens/s plain, 13.39 with PVC (the plain phase ran under heavier host load); recall 5/5 plain, 4/5 with PVC; warm turn 2.4 s plain, 26.1 s with PVC; restart to next turn 4.3 s and 30.6 s | [notes](receipts/speed/README.md) |
| README example | official file, RTX 3080 | After a restart: `PVC loaded: 68 cells`, 32 of 97 prompt tokens reused, answer `LILAC-20820`; `check_session_paths.py` 13 of 13; page files mode 0600 | [notes](receipts/official-model/README.md) |
| Restart and recall | earlier file, Tesla M40 | `tools/base_model_check.py restart`: page loaded after a restart, answer `LILAC-20820` | [restart.json](receipts/functional/restart/restart.json) |
| Restart and recall, CPU-only build | earlier file, Xeon E5-2680 v2 | Page loaded after a restart (69 cells), answer `LILAC-20820`; replies match one server without a restart | [notes](receipts/cpu/README.md) |
| PVC off equals upstream | Qwen2.5-0.5B-Instruct, RTX 3080 | Without `LLAMA_PVC_DIR`, at the default `-np` and at `-np 1`: multi-turn, interleaved, streaming and `/completion` requests, slot save and restore, `/pvc/*` routes (404): identical text, top-2 log-probabilities, `prompt_n`, `cache_n` and slot choices to upstream llama.cpp at the pin (this repository's script and the second reviewer's) | [notes](receipts/pvc_off_equivalence/README.md) |
| Page store larger than the GPU | official file, RTX 3080 | A 2,000,000-cell store on 10 GB: at a save, the save failed with an error naming `LLAMA_PVC_PREALLOC_CELLS` and no page was written; while compiling a long prompt, that request got HTTP 500 with the same advice; the server kept answering both times | [notes](receipts/oom/README.md) |
| Malformed pages and bad requests | earlier file, Xeon CPU-only build | Four corrupted copies of a real page (truncated, huge lengths, huge cell count, short block) were each refused with a specific reason and the turn ran without them, with peak memory unchanged after the first case; a symlinked sidecar was not followed and the save logged as failed; 18 bad `/pvc` requests and non-string names got HTTP 400; the server stayed up | [notes](receipts/pvc-tests/README.md) |
| Post-review fixes, final patches | earlier file and Qwen2.5-0.5B-Instruct, Xeon CPU-only build | Oversized `/pvc` arguments got HTTP 400; three page-changing `/pvc` requests sent during one reply all completed (the previous build left two waiting); a failed capture made `/pvc/capture` and `/pvc/checkpoint` answer HTTP 500 and the end-of-turn save logged the dropped page; PVC off identical to upstream at the default `-np` and `-np 1`; the README restart example answered `LILAC-20820` after a restart; CUDA build compiled with the same 1 warning, not run | [notes](receipts/post-review/README.md) |
| Compiler warnings | build host, gcc 13, CUDA 11.8 | Same count as upstream: CPU-only 0 and 0, CUDA 1 and 1 (the same upstream warning) | [logs](receipts/warnings/) |
| M40 profile, identity | earlier file, Tesla M40 | All nine switches off vs all nine on, 3 prompts x 128 tokens x 3 rounds, greedy: token ids and top-5 log-probabilities identical | [profile-compare.txt](receipts/functional/profile/profile-compare.txt) |
| M40 profile, speed | earlier file, Tesla M40 | Median decode off -> on: code 16.67 -> 19.19, prose 17.13 -> 19.71, edit 16.48 -> 21.29 tokens/s (+15% to +29%; the host was shared) | [profile-compare.txt](receipts/functional/profile/profile-compare.txt) |
| Backend op tests | Tesla M40 | MUL_MAT 1217, MUL_MAT_ID 884, GET_ROWS 111, TOP_K 517, ARGSORT 98, RMS_NORM 51, FLASH_ATTN_EXT 2936: all passed with all switches off and with the nine-switch profile | [test-backend-ops.log](receipts/functional/ops/test-backend-ops.log) |
| Byte identity, patches 0009-0017 | Tesla M40, op level | Each patch or switch against the stock kernel, both arms recorded, the kernel that ran shown by a GPU trace: all outputs byte-identical | [receipts/op-identity/](receipts/op-identity/INDEX.txt) |
| `GGML_CUDA_MMVDQ` (0003) | Tesla M40, op level | Differs from the stock quantized mat-vec by about 4e-3 relative L2 (3.4e-3 to 1.1e-2); against an exact reference it is 5e-7 to 3e-5 off, the stock kernel about 3.8e-3 | [0003-mmvdq-difference.txt](receipts/op-identity/0003-mmvdq-difference.txt) |
| Short-rows mat-vec (0012), timing | Tesla M40, synthetic weights | BF16 256 x 8192: 79.3 -> 45.2 us | [off](receipts/m40-v3/exact-off.txt) · [on](receipts/m40-v3/exact-on.txt) |
| ILP mat-vec (0017), timing | Tesla M40, synthetic weights | BF16 256 x 8192: 31.69 -> 21.17 us | [op-mmvf-ilp-multirow.txt](receipts/m40-v4/op-mmvf-ilp-multirow.txt) |
| Argsort fix (0001) | Tesla M40 | Top-2051 at widths 4,096 and 196,864, 1 and 3 rows, matches a CPU sort | [sort.log](receipts/argsort/sort.log) |

The two timing rows and the argsort row were recorded during development with the same kernel code.
Long-context costs measured with the development build are in [LIMITATIONS.md](LIMITATIONS.md#costs).

### Reusing the previous reply

In one development run on three Tesla M40s, we sent the same follow-up after each server answered the same 200,000-token prompt. Each retained its own reply. With `LLAMA_PVC_GEN_MANIFEST=1`, PVC [reused 200,383 tokens](receipts/dev-build/p/results/200k/B/server-B1.log#L361-L369) and compiled zero new tokens. Both servers processed 195 live tokens.

| Warm follow-up | [Plain llama.cpp](receipts/dev-build/p/results/200k/A/result.json#L513-L598) | [PVC with reuse](receipts/dev-build/p/results/200k/B/result.json#L520-L605) |
|---|---:|---:|
| First token | 5.92 s | 6.32 s |
| Generation speed | 6.21 tokens/s | 19.96 tokens/s |
| 64 tokens delivered | 16.09 s | 9.47 s |
| Server ready again | 16.09 s | 18.82 s |

Elapsed times start when the client sends the request. The [test](receipts/dev-build/p/p_run.py#L207-L245) capped each reply at 64 tokens. PVC delivered those tokens **6.62 seconds sooner**, then spent another 9.35 seconds saving and releasing the slot. Generation speed alone does not measure how soon the server can accept the next turn.

## Page library and stitching

[Start a dedicated server and try the two-page example](docs/LIBRARY.md). Compile a reference once, then pair it with different work orders. Put the reference first. PVC processes the work tokens again with that reference available. The combined snapshot gets its own name. Both source pages stay intact.

```bash
python3 tools/pvc_library.py compile manual manual.txt
python3 tools/pvc_library.py compile orders orders.txt
python3 tools/pvc_library.py stitch manual orders dispatch
python3 tools/pvc_library.py ask dispatch 'Which gate code does work order Juniper need?'
python3 tools/pvc_library.py unload
```

The experimental Linux CLI uses the PVC server and standalone Qwen4-35B indexed FP16 text pages. It supports read-only questions, saved snapshots and [overnight compilation from Git](docs/LIBRARY.md#compile-a-repository-overnight). [See the measured results](receipts/stitching/README.md).

## Future work

Automatic attachment to an active chat and remote compilation are still planned. We want to validate a 300,000-token document alongside a live conversation and compare recall against reading the document alone.

## License

MIT, like llama.cpp. [License](LICENSE) · [llama.cpp license](licenses/llama.cpp.txt) · [Credits](CREDITS.md)
