# Speed run: the release build with and without PVC at 100,000 and 200,000 tokens (RTX 3080, 2026-12-09)

**Binary:** the release build in [../BUILDS.md](../BUILDS.md). `llama-server` is `99d3b77e...`, `libllama.so.0.3.0` is
`431d66ba...` and `libllama-server-impl.so` is `4a2b76e8...` ([runs/final/env.txt](runs/final/env.txt)).

**Model:** the official ggml-org Qwen4-35B-A3B Q4_K_M (see the README's Model section).

**Hardware:** RTX 3080 10 GB, with the model's experts on the CPU (`--n-cpu-moe 40`) and 12 threads.

**Harness:** [s_run_release.py](s_run_release.py) is Measurement M's driver. Only the model path, the binary path and
its scratch directories were changed. The command lines it ran are in each `result.json`; the common flags are
`-ngl 99 --n-cpu-moe 40 --fit off -b 2048 -fa on -np 1 -t 12`.

**The two arms:**
- **plain** (`A`): `-c` covers the whole prompt, with no PVC variable set.
- **PVC** (`B`): `-c 4096`, with the page store in GPU memory (`--pvc-cells` cells) and a 2,044-cell live window.

**The prompt:** the frozen token streams in [harness/](harness/). They are synthetic records with five facts hidden in
them. The request asks for the five facts and then a short program.

**How it ran:**
- Each phase is a fresh server: `A1`/`B1` are the cold read plus the warm turn; `A3`/`B2` restart and answer the next turn.
- One phase ran at a time.
- Temperature 0, seed 42, 384 decoded tokens in the cold turn.

| | 100k plain | 100k PVC | 200k plain | 200k PVC |
|---|---:|---:|---:|---:|
| `-ub` | 256 | 256 | 128 | 128 |
| decode, tokens/s over 384 tokens | 14.87 | 14.89 | 10.25 | **13.39** |
| cold read, time to first token (s) | 541.6 | 538.6 | 1,884.5 | 1,680.0 |
| recall, five facts (hand-read) | 5/5 | 5/5 | 5/5 | 4/5 |
| warm turn, time to first token (s) | 2.06 | 22.96 | 2.38 | 26.05 |
| after a restart, next turn: first token (whole restart) (s) | 0.63 (3.5), slot restore | 22.3 (31.4), page reload | 0.71 (4.3), slot restore | 28.6 (30.6), page reload |
| peak GPU memory (MiB) | 7,191 | 7,621 | 9,663 | 9,154 |

**Recall.** The replies were read by hand; they are in each `result.json`.
- At 200k with PVC the fifth fact was wrong: "repair bay updated return notices" came back as "south dock sorted stock
  labels".
- Every restart answer named the courier seal `M7P2Q9` correctly.
- The scorer missed two correct codes under uppercase labels in both 100k replies and the 200k PVC reply.
  The reviewed scores are 5/5, 5/5 and 4/5 respectively. [Compare the replies and scoring](../recall-review.md).

**Why `-ub` differs from Measurement M's 512.** With the official file, 2,581 MiB of the model sits on the GPU (the
development file put 1,564 MiB there).
- **At 100k** both arms ran at `-ub 256`.
- **At 200k, plain at `-ub 256`:** the server started, but it ran out of GPU memory 82 s into the prompt.
- **At 200k, PVC at `-ub 256` with a 212,992-cell store:** the compile finished, but the server ran out of GPU memory
  when the decode graph was built.
- **The 200k numbers above:** both arms were run again at `-ub 128` (PVC with a 204,800-cell store), and both finished.
  The failed attempts are in `runs/final/` (`log-200k-A1.out`, `log-200k-B1.out` and their server logs).
- **What `-ub` changes:** the prompt batch size changes the cold-read time. It does not change the decode path.
- **Memory headroom:** the desktop used 570 to 760 MiB of the card throughout.

**The host was not idle.** It was shared with another job, not part of this run: a resident text-to-speech service
and a video-rendering batch with headless browsers and ffmpeg.
- A first version of the script waited for a quiet host before each phase ([run_speed_gated.sh](run_speed_gated.sh)). In
  50 minutes no quiet window came.
- The phases then ran as soon as the GPU was free, and a sampler recorded the load every 5 s
  (`runs/*/load-*.txt`, summarized in each `run.log`).
- The 1-minute load averaged 3.6 to 9.8 during the long phases. The other job's ffmpeg was running in 12% to 36% of the
  samples.
- Decode runs the experts on the 12 CPU threads, so this load can lower decode speed in either arm.
- The two 100k arms (14.87 and 14.89) ran under similar load (means 8.7 and 9.8).
- The 200k PVC phase ran under lighter load (mean 3.6) than the 200k plain phase (9.7). Part of the 200k gap (13.39
  against 10.25) may come from load, and this run does not separate the two.

**Files:**
- [speed_all.sh](speed_all.sh) and [run_speed.sh](run_speed.sh): the main run;
- [native200k_retry.sh](native200k_retry.sh) and [retry200k_b.sh](retry200k_b.sh): the 200k runs at `-ub 128`;
- `runs/final/`: 100k plus the failed 200k attempts;
- `runs/final-native200k-ub128/` and `runs/final-pvc200k-ub128/`: the 200k numbers.

Each phase folder has `result.json`, the server log and the raw response streams.
