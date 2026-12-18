# DeepSeek V4.1 Flash 1214 on four Tesla M40s

[Build instructions](../../turbo/deepseek/README.md) · [Coding timings](coding.json) · [Paired output checks](parity.json) · [Restart records](restart/)

## What changed on the same coding request?

One machine, four 24 GB M40s, two Xeon E5-2690 v2 CPUs, one slot. The lab used the 1214 GSQ-RCO IQ2_XXS model, a separate Q8_0 DSpark draft, q8_0 KV, tools available, greedy sampling and seed 127. The [question](prompt.txt) asks for a Python implementation, runnable assertions and a complexity analysis. A short warm-up ran first. Each coding request reused 309 prompt tokens, processed 85 more and generated 1,008 tokens. All seven runs returned the same complete assistant message digest, stopped normally and accepted 608 of 807 draft tokens.

| Development build | Model table cache | Generated tokens/s | Request time |
|---|---|---:|---:|
| Early PVC configuration | Uncontrolled | 8.94 | 122.09 s |
| Intermediate release R42 | Uncontrolled | 13.15 | 84.13 s |
| Control before the last changes | Cold | 14.13 | 79.16 s |
| Turbo | Cold | **15.69** | **71.50 s** |
| Turbo repeat | Cold | 15.67 | 71.59 s |
| Control before the last changes | Warm | 16.07 | 69.75 s |
| Turbo | Warm | **16.21** | **69.06 s** |

**The last changes helped most when the lookup table was cold.** The first cold run saved 7.66 seconds on the request. The warm pair differed by 0.68 seconds using the unrounded request times. The control already included earlier compute and scheduling optimizations. This comparison includes Engram prefetch and a changed routed-expert kernel. It does not isolate their individual contributions.

Cold here means a request to evict the third model shard from the OS file cache before each run. It does not guarantee every byte was evicted. Warm runs reused the same workload with those pages available. The file cache is separate from the saved conversation. The server reports decode rate after the first token. Request time includes prompt processing and generation, excluding server startup. No claim about typical speed, novel prose, long contexts or statistical significance follows from these few runs.

## Correctness checks

- [Fourteen pairs](parity.json) compare the pre-final control with Turbo. A separate 680-token coding response with log probabilities enabled had matching message, token stream and returned top-five hashes. The forced rejection case accepted 0 of 85 draft proposals and the mixed case accepted 22 of 36. Both 40-token outputs matched. The raw A/B/A test restored 33 positions on returning to A and matched the token and probability hashes. Timings are allowed to differ. These are recorded summaries, so the script can compare hashes but cannot reconstruct the original streams.
- [Earlier backend restore checks](restart/) compared the four generated token IDs and returned top-five records on a static placement. After restart the server restored 292 of 305 positions with a 256-cell live setting. Switching A/B/A returned 817, 390 and 817. Editing the old input caused a fresh read. This small check does not establish long-range recall.
- [Two standalone OpenCode chats](live-warm.jsonl) each reused 4,893 of 4,907 main input tokens from a configured prefix and 454 title tokens. [Automatic replacement](rotation.jsonl) used a separate 52-token prefix test. The server recorded the first prefix, reused it, recorded the changed prefix and reused that one.

## Recheck locally

From the repository root, Python 3.9+ can validate the supplied records offline.

```bash
python3 receipts/deepseek41/verify.py
```

The [live client](../../turbo/deepseek/benchmark.py) runs the coding prompt on your own disposable combined server. Its hash includes the full serialized assistant message. Differences in templates, sampling or builds can affect it. Read the actual answer too.

## Build scope

The measurements above come from development builds on December 16–18, 2026. The public patches package the CUDA helper through CMake, remove lab paths and profiling dependencies, guard the device layout and tie background read lifetimes to the model. We checked patch application against the pinned upstream source, compiled the session backend on CPU and both accelerated configurations for sm_52 with CUDA 12.4 and GCC 13, and checked linking. These checks cover the server API build without an embedded web UI. The packaged binaries still need a fresh four-M40 run before these timings can be attributed to them.
