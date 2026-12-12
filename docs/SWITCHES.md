# Environment switches and PVC request fields

This file lists every environment variable that the patch series reads, plus the
PVC fields the server accepts in a request body and the `/pvc/*` HTTP endpoints.

Scope: the series is 23 commits on top of upstream llama.cpp. All 47 variables
below are new in the series. None of them is read by the upstream base tree.
The series reads every one of them with plain `getenv`.

File references name the file in the patched tree. Search it for the variable name
to find the line.

How values are parsed (used in the tables):

- **"1" only**: on only when the first character is `1`.
- **!= "0"**: on unless the first character is `0`. Unset means on.
- **atoi**: parsed as an integer with `atoi`/`atoll`. Unset or empty gives the default shown.
- **not "0"**: on when set, not empty, and the first character is not `0`.

"Read at" says when the value is taken. Most switches are cached in a function-local
`static` the first time the code runs, so changing them later in the process has no
effect. The ones read again each time say so.

---

## Default-on items to review

No debug or diagnostic switch is on by default, and no switch that writes dump files
is on by default. These are on by default, or happen without any switch being set:

**Switches that are on unless turned off**

All of these act only when PVC is in use (a page is attached). With the server,
that needs `LLAMA_PVC_DIR` set.

| Name | Default behaviour | Note |
|---|---|---|
| `LLAMA_PVC_BLK_CACHE` | on | Qwen4 sparse attention: caches the page's pooled indexer keys across tokens. The code comment says the cached keys are bit-identical. `=0` rebuilds them every token. Only matters when a page is attached. |
| `LLAMA_PVC_DELTA` | on | When a session only appended since the last save, the save writes a delta file `<page>.d1` ... `<page>.d16` instead of rewriting the whole page. A full save removes the chain. `=0` always writes a full page. |
| `LLAMA_PVC_JOIN` | on | PVC attention under flash attention: page and ring are read as one joined view instead of a concat copy. `=0` uses the concat path. |
| `LLAMA_PVC_FA_PAD` | on | Pads the page width to a multiple of 256 cells so the CUDA flash-attention fast kernels run. `=0` turns the pad off. |
| `LLAMA_PVC_NOCONCAT` | on | For non-flash-attention qwen35/qwen35moe graphs with a page of at least `LLAMA_PVC_NOCONCAT_MIN` cells, attends the page in place. `=0` uses the concat path. |
| `LLAMA_PVC_SEQ_MASK` | on | Sequence-aware ring mask when a page is attached (keeps other slots' cells out). `=0` uses the older position-only mask. |
| `LLAMA_PVC_QSPLIT_MB` | 1024 | Memory budget for splitting the query block on non-flash-attention page attention. |

**Kernel changes with no switch**

Patches 0009, 0010 and 0011 have no switch. They are not limited to one GPU
generation: they run on any NVIDIA GPU when the conditions below match (0009 and 0010
are also compiled into HIP and MUSA builds). Each receipt compares the full tree with the
same tree where only that patch is reverted, on a Tesla M40 (sm_52). No other GPU was tested.

| Patch | When it runs | Receipt |
|---|---|---|
| 0009 get_rows | A contiguous single-column F32 table gathered with a 1-D int32 index vector: one thread per output row. Other shapes, strides and types keep the stock path. | [0009-getrows.txt](../receipts/op-identity/0009-getrows.txt): 13 cases (1 to 306,433 rows, plus strided, two-column, 2-D index and F16 controls), output bytes SAME. |
| 0010 tile flash attention | Head size 256, a single query, at least 32,768 key positions, with a mask, in the tile kernel. Tiles where every position is masked are skipped. | [0010-fattn-tile-masked.txt](../receipts/op-identity/0010-fattn-tile-masked.txt): 45 cases (32,512 to 306,432 key positions, several head ratios, nine mask patterns from all visible to all masked), output hashes SAME. |
| 0011 top-k | CUDA builds that use CUB where CUB's own top-k is not available: one row, k = 2,051, width at least 131,072 and divisible by 8. | [0011-topk.txt](../receipts/op-identity/0011-topk.txt): 48 cases (widths 131,072 to 1,048,576 plus the fallback shapes, six score patterns including ties, signed zeros and all negative infinity), ranked ids SAME. |

Patch 0019 also runs automatically in the tile kernel with a mask, at least
32,768 keys, 256-wide keys and values, four query columns and eight heads per
group. It skips a full tile only if every key for every real query in it is
masked with negative infinity. It leaves the sparse indexer and visible tiles
alone. See the [M40 prefill comparison](../receipts/compile-speed/README.md).

Patch 0022 clears newly allocated PVC buffers through their backend. On CUDA
this initializes them directly on the GPU. Growth still restores old cells.

**Behaviour with no switch set**

- PVC is off unless `LLAMA_PVC_DIR` is set and not empty. There is no default
  directory. With PVC off the server behaves as upstream:
  - `session_id` and the other PVC request fields are ignored like any unknown field.
  - Nothing is written.
  - The `/pvc/*` HTTP routes are not registered, so they answer 404.
  - The unified KV cache is not forced, and slot selection is upstream's.
  - `LLAMA_PVC_FILE` is ignored.
  - The extra system-message render for `pvc_preamble_prefix` does not happen.
- The engine forces a full-size SWA cache only when `LLAMA_PVC_DIR` is set and not
  empty (see below). Without it, context creation is unchanged.

**When `LLAMA_PVC_DIR` is set**

- On models with sliding-window layers the context is forced to a full-size SWA
  cache (src/llama-context.cpp). This is checked at each context creation.
- With `-np` above 1 the server forces the unified KV cache
  (tools/server/server.cpp). Requests with a `session_id` then use slot 0 and wait
  for it. Other requests prefer the remaining slots (tools/server/server-context.cpp).
  One slot (`-np 1`) is the supported setting.
- The `/pvc/*` endpoints are registered (see the endpoint section). They are
  protected only by `--api-key` when it is set.
- `session_id` must be a plain name: letters, digits, `.`, `_` and `-`, at most 128
  characters, not starting with `.`. Anything else gets HTTP 400.
- The directory must already exist. The server does not create it. If it is missing,
  saves fail and are logged.
- On a chat request whose first message is a system message (and that has more than
  one message, and no `pvc_base_min` in the body), the server renders the system
  message once more, followed by an empty user turn, to find the preamble. It adds
  the result to the request as `pvc_preamble_prefix`
  (tools/server/server-common.cpp). A failed render is ignored.
- On a server started with `--mmproj`, text-only requests are not treated as media
  requests.
- On POSIX systems PVC creates every file it writes with mode 0600 (owner read and
  write only): the file is opened with that mode and `O_NOFOLLOW`, and an existing
  file is narrowed to 0600 before anything is written. On Windows files are opened
  with the default permissions. The page itself is written to `<page>.tmp` and renamed
  into place: a symbolic link at the page path is replaced by the new file and its
  target is never written. A symbolic link at `<page>.tmp` (or at a delta's `.tmp`)
  cannot be opened, so every save fails until it is removed. A sidecar path that is a
  symbolic link cannot be opened either; the link is removed and the save is logged as
  failed ("PVC save failed ... a sidecar file was not"), not as saved. Reading a page
  follows symbolic links. See "Files PVC writes".

---

## Graph allocator (ggml)

`GGML_GALLOC_HEADROOM=2` enables bounded padding at graph allocator creation.
Every other value leaves the original exact-size plan in place. Nonempty tensors
below 1 MiB get twice the next power of two, with a minimum bucket of 256 bytes.
Larger tensors get their own size in extra bytes up to 8 MiB per tensor.
The limit applies to padding only. Actual sizes still determine when to replan.
This setting and both CUDA switches in patch 0020 can affect non-PVC graphs.

## CUDA kernel switches (ggml)

| Name | Default | Read at | Class | What it does |
|---|---|---|---|---|
| `GGML_CUDA_MMQ_MAXWELL_MOE` | off ("1" only) | first eligible MMQ check | performance opt-in | Allows Maxwell GPUs to use quantized matrix multiplication for mixture-of-experts layers without native DP4A. ggml/src/ggml-cuda/mmq.cu |
| `GGML_CUDA_SEGSORT_RADIX` | off ("1" only) | first CUB argsort | performance opt-in | Uses segmented radix sort for multi-row sorts to avoid a host wait. Graph capture already selects this path. Check tied scores and recall on your workload before deployment. ggml/src/ggml-cuda/argsort.cu |
| `GGML_CUDA_GRAPHS_BELOW_AMPERE` | off (not "0") | first graph setup on a GPU below compute capability 7.0 | performance opt-in | Keeps CUDA graph capture and replay on for GPUs that upstream excludes. In this tree the cut-off is Volta (cc < 7.0), even though the name says Ampere. ggml/src/ggml-cuda/ggml-cuda.cu |
| `GGML_CUDA_MMVDQ` | off (atoi != 0) | first quantized mat-vec dispatch | performance opt-in, **not bit-identical** | Uses a mat-vec kernel that unpacks the weights to float, for GPUs without DP4A (cc < 6.1), batch 1, 256-aligned rows, Q3_K/Q4_K/Q6_K/IQ1_S weights. The relative L2 difference from the stock quantized mat-vec is about 4e-3 (3.4e-3 to 1.1e-2 over 28 cases, largest on IQ1_S). See the M40 profile section. ggml/src/ggml-cuda/mmvdq.cu |
| `GGML_CUDA_MMVDQ_NRPB` | built-in (4, or 8 for IQ1_S, halved to fit) | every mmvdq launch (not cached) | performance tuning | Rows per block for mmvdq. Accepts 1, 2, 4 or 8 when it divides the row count. Other values are ignored. ggml/src/ggml-cuda/mmvdq.cu |
| `GGML_CUDA_MMVDQ_BS` | built-in (64 or 32) | every mmvdq launch (not cached) | performance tuning | Threads per block for mmvdq. Accepts 32, 64, 128 or 256. Other values are ignored. ggml/src/ggml-cuda/mmvdq.cu |
| `GGML_CUDA_MMVQ_SMALLK_ITERS` | 0 = upstream rule (atoi) | first quantized mat-vec dispatch | performance opt-in | Sends quantized mat-vec rows that need at most N K-loop trips to the existing small-K kernel (several rows per block). ggml/src/ggml-cuda/mmvq.cu |
| `GGML_CUDA_MMVQ_FUSE_OLD` | off (atoi != 0) | first fusion check | performance opt-in | Allows the fused gate/up/SwiGLU quantized mat-vec on Pascal and older GPUs. Upstream allows it only on newer GPUs. ggml/src/ggml-cuda/ggml-cuda.cu |
| `GGML_CUDA_FUSE_HC` | off (atoi != 0) | first fusion check in a CUDA graph compute | performance opt-in | Fuses four elementwise chains of the Qwen4 hyper-connection mixers into single kernels. No effect when `GGML_CUDA_DISABLE_FUSION` is set. ggml/src/ggml-cuda/ggml-cuda.cu |
| `GGML_CUDA_FUSE_GATES` | off (atoi != 0) | first fusion check in a CUDA graph compute | performance opt-in | Fuses the shared-expert gate tail, the Gated Delta Net gates and the q/k L2 norm pair. No effect when `GGML_CUDA_DISABLE_FUSION` is set. ggml/src/ggml-cuda/ggml-cuda.cu |
| `GGML_CUDA_MMVF_SHORT_ROWS` | off (atoi != 0) | first float mat-vec launch | performance opt-in | One warp per row for F32/BF16 mat-vec rows that need at most one loop trip per thread. Op-level receipt in the M40 profile section. ggml/src/ggml-cuda/mmvf.cu |
| `GGML_CUDA_MMVF_ILP` | off (atoi != 0) | first short-rows launch | performance opt-in | Writes the short-rows step as one guarded step instead of a one-trip loop, so all loads are in flight together. Only acts when the short-rows kernel runs, so it needs `GGML_CUDA_MMVF_SHORT_ROWS=1`. ggml/src/ggml-cuda/mmvf.cu |
| `GGML_CUDA_MMVF_MULTI_ROW` | 0 = off (atoi) | first float mat-vec launch | performance opt-in | Gives the float mat-vec R rows per block when one row per block would overfill a wave. R = 2, 3 or 4. Other values fall back to the stock kernel. ggml/src/ggml-cuda/mmvf.cu |
| `GGML_CUDA_MMVF_MULTI_ROW_MIN` | -1 = one wave + 1 rows (atoll) | first float mat-vec launch | performance tuning | Row-count threshold for `GGML_CUDA_MMVF_MULTI_ROW`. The default is the number of blocks the GPU holds at once, plus one. ggml/src/ggml-cuda/mmvf.cu |

## Model and graph switches (src)

| Name | Default | Read at | Class | What it does |
|---|---|---|---|---|
| `LLAMA_QWEN4_FUSE_SPLIT` | off (atoi != 0) | model load (first load in the process) | performance opt-in | Qwen4: keeps three fused projection weights whole so single-token decode runs one mat-vec and takes views, instead of two mat-vecs. Prefill keeps the split tensors. src/models/qwen4exp.cpp |

## PVC engine switches (src)

All of these matter only when a context has a page attached. The server attaches a
page only when `LLAMA_PVC_DIR` is set.

| Name | Default | Read at | Class | What it does |
|---|---|---|---|---|
| `LLAMA_PVC_PARALLEL_SAVE` | off ("1" only) | each full save | performance opt-in | On POSIX, write contiguous, unquantized K/V and indexer payloads with one worker per device. Each worker can stage one tensor in host memory. Windows, quantized or transposed layouts and delta saves retain their existing paths. src/llama-context.cpp |
| `LLAMA_PVC_PREALLOC_CELLS` | 0 = size from free VRAM (atoi > 0) | first page allocation | user setting | Fixed page capacity in cells. It replaces the VRAM-based size, and that capacity is the page's bound for eviction. If the page store cannot be allocated, capture returns -1, the page is cleared and the error log names this variable. During a chunk compile the request then fails with an error that names `LLAMA_PVC_PREALLOC_CELLS`. When a checkpoint or the capture at release cannot allocate, the page is dropped and not saved, and the server logs it. src/llama-context.cpp, tools/server/server-context.cpp |
| `LLAMA_PVC_VRAM_HEADROOM_PCT` | 0 (atoi) | first page allocation | user setting | Percent of total VRAM to keep free when the page sizes itself from free VRAM. A fixed 256 MiB margin and the ring mask are always reserved too. src/llama-context.cpp |
| `LLAMA_PVC_HOST_STORE` | off ("1" only) | first page allocation; first graph build with a page | experimental | Puts the page in (pinned) host memory instead of on the layer's device, and pins the page half of attention to the CPU. src/llama-context.cpp, src/llama-graph.cpp |
| `LLAMA_PVC_TRANSPOSED_V` | off ("1" only) | first allocation of a new page | experimental | Stores page V cells-inner (transposed) instead of channel-inner. Needed for `LLAMA_PVC_V_Q8`/`Q4`. src/llama-context.cpp |
| `LLAMA_PVC_K_Q8` | off ("1" only) | first allocation of a new page | experimental | Stores page K as q8_0 even when the ring K is fp16. Needs a row length that is a multiple of 32, else stays fp16 with a warning. Without it the page K type follows the ring's cache type. src/llama-context.cpp |
| `LLAMA_PVC_K_Q4` | off ("1" only) | first allocation of a new page | experimental | Same, q4_0. Wins over `K_Q8`. src/llama-context.cpp |
| `LLAMA_PVC_V_Q8` | off ("1" only) | first allocation of a new page | experimental | Stores page V as q8_0. Only with `LLAMA_PVC_TRANSPOSED_V=1`, else ignored with a warning. src/llama-context.cpp |
| `LLAMA_PVC_V_Q4` | off ("1" only) | first allocation of a new page | experimental | Same, q4_0. Wins over `V_Q8`. src/llama-context.cpp |
| `LLAMA_PVC_SLAB_MB` | 0 = off (atoll > 0) | first graph build / graph size reservation | experimental | Attends the page in slabs with an online softmax merge, so the score memory is bounded by this byte budget (MB) instead of the page size. Triples the graph node budget. Non-flash-attention qwen35/qwen35moe only. On any other graph with a page, or with ALiBi or an f16 mask, it aborts the process. It enlarges the graph node budget even when `LLAMA_PVC_DIR` is not set (memory cost only). src/llama-graph.cpp, src/llama-context.cpp |
| `LLAMA_PVC_LOGIT_SCALE` | off (unset or "0") | first graph build with a page | experimental | Scales attention logits by ln(attended cells)/ln(training context) (`auto`) or by a fixed number, clamped to 1.0-2.0. Applied through the attention scale to page and ring together. src/llama-graph.cpp |
| `LLAMA_PVC_QSPLIT_MB` | **1024** (atoll) | first graph build with a page | user setting | Memory budget (MB) for the score block when non-flash-attention page attention splits queries into blocks. 0 disables the split. src/llama-graph.cpp |
| `LLAMA_PVC_QSPLIT_SCHEDULE` | unset = use `QSPLIT_MB` | first graph build with a page | user setting | `cells:mb,cells:mb,...` picks the budget by page size (largest threshold not above the page size). Any parse error falls back to `QSPLIT_MB`. Logs each change. src/llama-graph.cpp |
| `LLAMA_PVC_SEQ_MASK` | **on** (!= "0") | first mask fill with a page | debug/diagnostic (kill switch) | Sequence-aware ring mask with a page attached. `=0` uses the position-only mask. src/llama-graph.cpp |
| `LLAMA_PVC_FA_PAD` | **on** (!= "0") | first graph build with a page | debug/diagnostic (kill switch) | Pads the page to a 256-cell multiple for the CUDA flash-attention fast kernels (device-resident page, flash attention on, GQA ratio at least 2). `=0` turns it off. src/llama-graph.cpp |
| `LLAMA_PVC_NOCONCAT` | **on** (!= "0") | first graph build with a page | debug/diagnostic (kill switch) | Lets eligible graphs attend the page in place instead of concatenating it with the ring. `=0` forces the concat path. src/llama-graph.cpp |
| `LLAMA_PVC_NOCONCAT_MIN` | 32768 (atoi) | first graph build with a page | user setting | Smallest page (cells) that takes the in-place path. Quantized-V pages and slab mode take it at any size. src/llama-graph.cpp |
| `LLAMA_PVC_JOIN` | **on** (!= "0") | first graph build with a page | debug/diagnostic (kill switch) | Under flash attention, reads page and ring as one joined view (no copy) when the types match and the page is on the device. `=0` uses the concat path. src/llama-graph.cpp |
| `LLAMA_PVC_FORCE_LEGACY_SPLICE` | off ("1" only) | first graph build with a page | debug/diagnostic | Forces the older splice that copies the page onto the device before the concat, for any model. src/llama-graph.cpp |
| `LLAMA_PVC_BLK_CACHE` | **on** (!= "0") | first Qwen4 sparse-attention graph build with a page | performance (default on) | Keeps the page's pooled indexer keys across tokens instead of rebuilding them every token. Logs once which way it went. src/models/qwen4exp.cpp |

## PVC server switches (tools/server)

| Name | Default | Read at | Class | What it does |
|---|---|---|---|---|
| `LLAMA_PVC_DIR` | unset = PVC off | server: once, at server start (cached); engine: each context creation | user setting, **writes files** | Turns PVC on when set and not empty. Directory for session pages: `<dir>/<session_id>.pvc` plus sidecars (see "Files PVC writes"). The directory must exist. When set, it also forces a full SWA cache on sliding-window models (src/llama-context.cpp) and the unified KV cache with `-np` above 1 (tools/server/server.cpp). Unset or empty: no PVC at all (see "Behaviour with no switch set"). tools/server/server-common.cpp, tools/server/server-context.cpp |
| `LLAMA_PVC_FILE` | unset | once, at first use (cached) | user setting, **writes files** | Honoured only when `LLAMA_PVC_DIR` is set and not empty. One fixed page file, used by requests that carry no `session_id` (all such requests share it). Requests with `pvc_disable` skip it. tools/server/server-common.cpp, tools/server/server-context.cpp |
| `LLAMA_PVC_MAX_TOKENS` | 0 = the page's own capacity (atoi) | first eviction check | user setting | Can only lower the page bound: the bound is the smaller of this and the page capacity. tools/server/server-context.cpp |
| `LLAMA_PVC_CHUNK_SIZE` | min(4000, n_batch - 1) (atoi > 0) | each chunk compile (not cached) | user setting | Tokens per chunk when a prompt is compiled into the page. Clamped to n_ctx - 1 and n_batch - 1. On Qwen4 it is rounded down to the indexer block size. tools/server/server-context.cpp |
| `LLAMA_PVC_KEEP_LAST` | the chunk size, capped at the prompt length (atoi) | each chunk compile (not cached) | user setting | How many trailing prompt tokens stay in the ring instead of the page. `0` keeps none. Negative values are ignored. tools/server/server-context.cpp |
| `LLAMA_PVC_CUE_HOLD` | 16 (atoi, negative = 0) | first use | user setting | How many trailing prompt tokens (the chat template's generation cue) are left out of the page's token manifest so the next turn still matches. tools/server/server-context.cpp |
| `LLAMA_PVC_CHECKPOINT` | 2000 (atoi) | first generated token with PVC active | user setting | Every N generated tokens, moves the decoded tokens from the ring into the page, so generation is not bounded by the ring. 0 disables. The `pvc_checkpoint` request field overrides it per request. Never runs for readonly or disabled requests. tools/server/server-context.cpp |
| `LLAMA_PVC_DELTA` | **on** (!= "0") | first save | performance (default on), **writes files** | Saves an append-only change as `<page>.d1` ... `<page>.d16` instead of a full rewrite. Not used for page files whose name starts with `cart_`. Any problem falls back to a full save, which removes the chain. tools/server/server-context.cpp |
| `LLAMA_PVC_GEN_MANIFEST` | off ("1" only) | first use | experimental, **writes files** | After each save, writes a generation record `<page>.gen.tok` (the tokens as sampled plus a recurrent-state snapshot; a code comment puts it at 150 MB or more). The next turn can then match the reply by its sampled tokens. tools/server/server-context.cpp |
| `LLAMA_PVC_GEN_NORESTORE` | off ("1" only) | first generation-record match | debug/diagnostic | On a generation-record match, skips restoring the recurrent state from the record. tools/server/server-context.cpp |
| `LLAMA_PVC_CHUNK_LOCAL_POS` | off ("1" only) | each chunk compile (not cached) | debug/diagnostic | Compiles each chunk at positions starting from 0 instead of at its global page position (the older behaviour, kept for A/B). tools/server/server-context.cpp |

---

## Files PVC writes

PVC writes nothing unless `LLAMA_PVC_DIR` is set and not empty. Every file below is
created with mode 0600 (owner read and write only; see "When `LLAMA_PVC_DIR` is set").

| What | Path | When |
|---|---|---|
| Page | `<LLAMA_PVC_DIR>/<session_id>.pvc`, or `LLAMA_PVC_FILE` for requests without a `session_id` | When a slot is released, unless the request was `pvc_readonly` or `pvc_disable`. Written to `<page>.tmp` first, then renamed. |
| Token manifests | `<page>.tok`, `<page>.last.tok`, `<page>.seed.tok` | Beside the page, with each save. |
| Delta chain | `<page>.d1` ... `<page>.d16` | `LLAMA_PVC_DELTA` (on by default). Each delta is written to a `.tmp` file first, then renamed. |
| Generation record | `<page>.gen.tok` | Only with `LLAMA_PVC_GEN_MANIFEST=1`. |
| Manual save | `<LLAMA_PVC_DIR>/<name>` from the `/pvc/save` body | On request. |

---

## PVC request fields (completion requests)

The server reads these from the JSON body (tools/server/server-context.cpp), and only
when `LLAMA_PVC_DIR` is set and not empty. Otherwise they are ignored like any
unknown field. It does not read any `x-pvc-*` HTTP headers. Code comments mention
`x-pvc-readonly` and `x-pvc-append`; those come from a front-end layer that is not
part of this tree and turns them into the body fields below.

| Field | Type, default | What it does |
|---|---|---|
| `session_id` | string, none | Gives the request a page file: `<LLAMA_PVC_DIR>/<session_id>.pvc`. It must be a plain name (letters, digits, `.`, `_`, `-`; at most 128 characters; no leading `.`), otherwise HTTP 400. With no session id there is no page file, unless `LLAMA_PVC_FILE` is set. |
| `pvc_readonly` | bool, false | Attends the loaded page but never changes it: no checkpoints, no capture at release, no save. |
| `pvc_disable` | bool, false | Skips PVC for this request: no load, no compile, no checkpoint, no save, no `LLAMA_PVC_FILE` fallback. |
| `pvc_append` | bool, false | Phased bulk compile: appends this request's tokens to the page as new cells. On an empty page it compiles the prompt into the page even when the prompt fits the ring. |
| `pvc_checkpoint` | int, -1 | Overrides `LLAMA_PVC_CHECKPOINT` for this request. -1 uses the environment value. 0 disables checkpoints. |
| `pvc_base_min` | int, 0 | On a session's first save, the cells of the first N prompt tokens become the page's base, which eviction never removes. |
| `pvc_preamble_prefix` | string, none | The server adds this itself on chat requests (the rendered system message). It is used only when it tokenizes to an exact prefix of the prompt, and then sets `pvc_base_min` to that length. An explicit `pvc_base_min` wins. A client can also send it. |

## PVC HTTP endpoints

They are registered only when `LLAMA_PVC_DIR` is set and not empty
(tools/server/server.cpp). Without it they answer 404 like any unknown route, and the
server logs that PVC is off. The commit message describes them as meant for trusted
local clients. They have no check beyond the server-wide `--api-key`, when one is set.

Each request is checked in the HTTP thread (types, plain names) and then runs as a task
on the server's main loop, like upstream's slot actions. Requests that change the page
wait until no request is being processed; when several are waiting, each one that
finishes lets the next one run. Integer arguments are checked against the context:
values outside 0 to 2,147,483,647, `end` below `start`, a span larger than the context, a
`pvc_offset` past the end of the page or a `total_n` past the page's bound get HTTP 400.
If the page store does not fit in memory, `/pvc/capture` and `/pvc/checkpoint` get
HTTP 500 and the page is dropped.

| Endpoint | What it does |
|---|---|
| `POST /pvc/save` | Body `{"name": ...}`: a plain file name (same rule as `session_id`), not ending in `.tok`, `.tmp` or `.d<digits>` (the sidecar and delta names). Saves the current page to `<LLAMA_PVC_DIR>/<name>`. HTTP 400 for any other name. Returns the cell count. |
| `POST /pvc/load` | Body `{"name": ...}`, same rule. Loads `<LLAMA_PVC_DIR>/<name>` into the context. |
| `GET /pvc/info` | Returns whether a model is loaded and the page's cell count. |
| `POST /pvc/checkpoint` | Body `gen_start`, `n_decoded`, `pvc_offset`. Captures those ring cells into the page, clears the attention ring and restores the recurrent state. |
| `POST /pvc/capture` | Body `start`, `end`, `total_n`, `pvc_offset`. Captures ring cells into the page. |
| `POST /pvc/clear` | Empties the page. |
| `POST /pvc/clear-attn` | Clears the attention ring, keeps the recurrent state. |
| `POST /pvc/restore-ssm` | Restores the recurrent state from the page's snapshot. |
| `GET /pvc/cells` | Returns the page's cell count. It reads nothing from the request. |

---

## M40 profile

The Tesla M40 numbers in the README were measured with these nine decode switches:

```
GGML_CUDA_GRAPHS_BELOW_AMPERE=1
GGML_CUDA_MMVQ_SMALLK_ITERS=2
GGML_CUDA_MMVQ_FUSE_OLD=1
LLAMA_QWEN4_FUSE_SPLIT=1
GGML_CUDA_FUSE_HC=1
GGML_CUDA_FUSE_GATES=1
GGML_CUDA_MMVF_SHORT_ROWS=1
GGML_CUDA_MMVF_ILP=1
GGML_CUDA_MMVF_MULTI_ROW=2
```

What the op-level receipts in `receipts/op-identity/` show for each, compared with the
same build with the switch unset. They ran on a Tesla M40 (sm_52, CUDA 11.8). They
are tests of single ops or small test graphs, not of a whole model run. "SAME" means
every output hash was equal across the arms.

| Switch | Receipt and what it shows |
|---|---|
| `GGML_CUDA_MMVQ_SMALLK_ITERS=2` | [0013-mmvq-smallk.txt](../receipts/op-identity/0013-mmvq-smallk.txt): 13 Q8_0 shapes (row lengths 512 to 8,192, 512 to 248,320 rows, including MUL_MAT_ID with 8 of 256 experts), N = 2, 4 and 8 against unset. SAME. The kernel trace shows more rows going to the small-K kernel as N grows. [0013-mmvq-smallk-20shapes.txt](../receipts/op-identity/0013-mmvq-smallk-20shapes.txt) repeats it on 20 shapes, also SAME. |
| `GGML_CUDA_MMVQ_FUSE_OLD=1` | [0014-mmvq-fuse-old.txt](../receipts/op-identity/0014-mmvq-fuse-old.txt): 20 Q8_0 shapes including MUL_MAT_ID, alone and together with `SMALLK_ITERS=2`. SAME. The fused gate/up/SwiGLU kernel ran in the two gate-plus-up cases (one plain, one MUL_MAT_ID). |
| `LLAMA_QWEN4_FUSE_SPLIT=1` | [0015-fuse-split-mmvf.txt](../receipts/op-identity/0015-fuse-split-mmvf.txt): one mat-vec over the whole weight plus row views against two mat-vecs over row views, 5 shapes (the BF16 hyper-connection down/inject and ssm beta/alpha shapes, an F32 control, odd row counts, a short-rows shape). Run with the stock float mat-vec, with the short-rows, ILP and multi-row switches, and with the full profile. SAME in every arm. [0015-fuse-split-hc-graph.txt](../receipts/op-identity/0015-fuse-split-hc-graph.txt): two Qwen4 hyper-connection layers built with the split weights and with the whole weight, 1 and 3 tokens, with and without `FUSE_HC`/`FUSE_GATES`. Residual and head outputs SAME. Both receipts test the arithmetic identity (one mat-vec plus views against two mat-vecs, also inside the hyper-connection graph). They do not run the switch itself inside a model, because the switch acts at model load. |
| `GGML_CUDA_FUSE_HC=1` | [0016-fuse-hc.txt](../receipts/op-identity/0016-fuse-hc.txt): two Qwen4 hyper-connection layers, 1 and 3 tokens, `FUSE_HC=1` alone and with `FUSE_GATES=1`, against unset. Residual and head outputs SAME. The trace shows the fused combine, mix-tail, scale+silu and rms_norm+mul kernels ran. |
| `GGML_CUDA_FUSE_GATES=1` | [0016-fuse-gates.txt](../receipts/op-identity/0016-fuse-gates.txt): a test graph with the shared-expert gate tail, the Gated Delta Net gates and the q/k L2 norm pair, 3 cases (1 and 3 tokens, plus the split form), `FUSE_GATES=1` alone and with `FUSE_HC=1`. SAME. The trace shows the fused gate and L2-norm-pair kernels ran. |
| `GGML_CUDA_MMVF_SHORT_ROWS=1` | [0012-mmvf-short-rows.txt](../receipts/op-identity/0012-mmvf-short-rows.txt): 149 F32 and BF16 shapes (row lengths 66 to 8,192, 1 to 8,192 rows, a few with broadcast channels). SAME. The trace shows the short-rows kernel ran in place of the stock kernel. |
| `GGML_CUDA_MMVF_ILP=1` | [0017-mmvf-ilp-multirow.txt](../receipts/op-identity/0017-mmvf-ilp-multirow.txt): 17 shapes (Qwen4 decode mat-vec shapes in BF16 and F32, 1 and 3 tokens, odd sizes), 9 switch settings plus two unswitched runs. SAME. With `SHORT_ROWS=1` the one-step short-rows kernel ran. `ILP=1` alone ran the stock kernel. |
| `GGML_CUDA_MMVF_MULTI_ROW=2` | Same receipt: R = 2, 3 and 4, with the default threshold and with `MULTI_ROW_MIN=0`, and the three float switches together. SAME. The trace shows the multi-row kernel ran. [0017-mmvf-ilp-multirow-149shapes.txt](../receipts/op-identity/0017-mmvf-ilp-multirow-149shapes.txt) repeats the 149 shapes of 0012 under these settings, also SAME. |
| `GGML_CUDA_GRAPHS_BELOW_AMPERE=1` | No receipt. The commit message says only that behaviour is unchanged when the switch is unset. It makes no bit-identity claim. With the switch on, the same kernels run, launched from a captured graph. |

`ILP` only acts on the kernel that `GGML_CUDA_MMVF_SHORT_ROWS` selects.

`GGML_CUDA_MMVDQ` is **not** in this profile. It is opt-in and **not** bit-identical.
[0003-mmvdq-difference.txt](../receipts/op-identity/0003-mmvdq-difference.txt)
measures it on 28 cases (Q3_K, Q4_K, Q6_K and IQ1_S, row lengths 2,048 to 14,336,
including MUL_MAT_ID). The relative L2 difference from the stock quantized mat-vec is
about 4e-3 (3.4e-3 to 1.1e-2, largest on IQ1_S). Against an f64 reference of the
dequantized weights, mmvdq is 5e-7 to 3e-5 off and the stock kernel about 3.8e-3.
The stock kernel is further off because it quantizes the activations to q8_1 and
mmvdq does not. mmvdq never runs on q8_0 weights.
