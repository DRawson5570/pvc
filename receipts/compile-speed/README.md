# Compiling a suffix on a large page

## Four Tesla M40s, December 11, 2026

With 485,129 cells already on disk, compiling the next 10,000 tokens took
**198.11 s instead of 509.17 s**. This measures the time to add prompt tokens
to the page. Generation, evaluating the last 4,092 tokens in the ring and saving
the result are separate.

These [measurements](measurements.csv) come from development builds of
Qwen4-35B-A3B Q8_0 on four 24 GB M40s. The public port has separate checks below.
The CSV contains aggregate counters. The source conversations, page files,
token IDs and raw traces remain private.

| Cold process | Decode | Capture | Total compile | Compiled tokens/s |
|---|---:|---:|---:|---:|
| Original prefill | 485.05 s | 24.03 s | 509.17 s | 19.64 |
| Skip fully masked tiles | 190.56 s | 7.42 s | 198.11 s | 50.48 |

Only the CUDA tile object changed. The comparison used one run per arm with
intermittent Nsight Systems tracing. Both started from the same page and the
same 14,092 suffix token IDs. Both kept the entire prefix, restored all
66,158,592 recurrent bytes with zero differences and saved 499,221 cells.
SHA-256 matched across runs for the page and each of its four sidecars.
The ratio of the two compile times is **2.57×**. No variance estimate is available.

Both runs used equal layer split weights, Flash Attention, an 8,192-token ring,
batch 4,096, microbatch 512 and chunks aligned to 4,092. Automatic allocation
gave a capacity of 1,271,993 cells. Both used a development allocator multiplier
of 1.05. The public allocator exposes only the bounded mode described below.

Patch 0019 uses the same tile header as the measured change. Its SHA-256 is
`f9bc3ccc3f6518332a5336916e5063d2fab1a3345128ead14440b21d2530f809`.
To compare it on your own data, use the same build settings with and without
0019, identical independent copies of a saved long page and the same token
suffix. Compare the server's prefix reuse, restore verification, compile timer
and output files. Confirm that the four-query tile kernel ran before interpreting
a timing difference. Other kernels do not use this optimization.

## Memory and saves

- An earlier allocator that doubled large tensors failed on a 10,808.79 MiB
  graph buffer request on GPU 0. With at most 8 MiB of extra space per tensor,
  a warm process compiled the 10,000-token extension in 156.43 s. This run
  used different profiling and allocator settings from the cold comparison.
- With a fresh 10,103-token prompt, 6,011 tokens compiled in 23.66 s before
  the cap and 23.75 s after it. Page and three sidecar hashes matched.
  Both runs had two graph changes and two additional size-driven replans.
  The warm large-page run had three graph changes and two size-driven replans.
  A four-turn recall check including restart passed with bounded padding.
- In a separate development check, saving the same 62,565 cells took 2.38 s
  serially and 1.12 s across four devices. Both files had the same SHA-256.
  Patch 0023 uses the public writer's private temporary file, layout checks,
  sync and rename. It parallelizes only the contiguous payload writes.
- The public port uses backend buffer clearing at allocation. The development
  build zeroed individual tensors on the device. The new [performance switches](../../docs/SWITCHES.md)
  are independent and off by default. The measurements do not isolate speed
  gains for Maxwell MMQ or radix sort. The full sparse-recall battery has
  not been run on the public port.

## What one million cells established

The capacity test used **one million synthetic cells** with zero K/V, indexer
and recurrent state. It tested workspace, persistence and reload. It provides
no measurement of retrieval quality over a million real tokens.

The layer split weights were 10.5, 9, 11 and 10.5. Microbatch was 256 and
capacity was fixed at 1,056,768. The server compiled 1,024 new tokens in
34.94 s, evaluated 4,092 more in the ring and saved 1,005,116 cells. Prompt
evaluation took 145.56 s including compile. Peak GPU memory use was
22,278 / 21,906 / 21,195 / 22,429 MiB. Compute activity remained uneven.

After restart the server reused all 1,005,116 cells with zero differences in
66,158,592 recurrent bytes. The next save held 1,005,120 cells. These settings
are specific to this test. Store capacity alone cannot guarantee workspace
will fit on every GPU.

## Checks on the public port

A fresh application of all 23 patches produced tree
`ab7f2b87af392ab25e7fbeba4bf2b3f55c54e70a`, identical to the source checked here.
The 256-wide tile instance, argsort and MMQ compiled for sm_52 and sm_86
with CUDA 12.4 and GCC 12. The allocator and context objects also compiled
in the CUDA configuration. No full CUDA link or GPU replay of the public port
was performed in this check.

A Linux CPU-only Release build passed all eight [allocator checks](allocator.c).
Each case uses a multi-buffer plan, tests the exact reuse boundary and verifies
that four more bytes require a replan. From the repository root after building
as in the main README with `-DGGML_CUDA=OFF`, run

```sh
cc -Isrc/llama.cpp/ggml/include receipts/compile-speed/allocator.c -Lbuild/bin -lggml-base -o build/check-allocator
LD_LIBRARY_PATH=build/bin build/check-allocator
```

| CPU server test | Saved cells | Bytes | SHA-256 of each saved page |
|---|---:|---:|---|
| Qwen2.5-0.5B Instruct Q8_0 | 360 | 4,424,184 | `f861e917d62bc870fe0bc55f0a41d7f99158423a6b48e8059f99ae5dea725b4e` |
| Same model with transposed V | 360 | 4,424,188 | `589aa314e2a8e48047038d99202ed08c29c0369afc1327d2ce8e228a327fb007` |
| Qwen3.5-0.8B Base F16 | 343 | 24,416,400 | `960668b4bb52a8eeea6db1cd2b33b7575f375fc8a2f4c894b21aae905a0f4734` |

Each row compares a serial full save, a reload and resave after restart with
parallel writes enabled, and a fresh replay with bounded headroom. The three
files matched in each row. All had mode 0600. A symlink at the temporary
path caused a failed save and left both existing pages intact. The
[session path checks](../../tools/check_session_paths.py) passed in each run.
On Qwen2.5, system call tracing confirmed positional writes on the contiguous
layout and none on transposed V. CPU tests cover one device only.

An older Qwen3.5 GGUF with three RoPE sections and unsuffixed SSM tensor
names was incompatible with the pinned loader. The F16 row uses a compatible
file with four sections and the expected tensor names.

| CPU binary | SHA-256 |
|---|---|
| llama-server | `fd452a42588127f3f188982bfa9feed25dcc39bdef346c807893376b1048e712` |
| libllama.so | `0704748d37eb752575a33706479c20894e7170900c7a827ea417f528e98d1b5c` |
