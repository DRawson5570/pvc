# Long-context measurements with the development build (2026-12-09)

These runs measured PVC against plain llama.cpp at 50k to 300k tokens of history. They were made with the
**development build** of the same engine, not with a build of this repository's 18 patches: the binaries and
library hashes are in `m/libraries.sha256`, `s/rtx3080/libraries.sha256` and `p/hashes.sha256`.
They are here because LIMITATIONS.md quotes their costs. Treat them as the engine's behaviour, not as a
measurement of this exact series.

Model file in every run: a Q4_K_M GGUF whose metadata names Qwen4-35B-A3B, 36,078,192,192 bytes,
sha256 `8f8e4bd9b97bbfa6eba2c3535ecbccb281ccc8687a80c0cd82e24ed402eb73c5`. Its download source is not traceable.
Inputs: frozen token streams of 50k, 100k and 200k tokens with five facts to recall. The 50k, 100k and 200k streams are
included in `../speed/harness/` (`tokens.u32.gz`, the sha256 in each `fixture.json` matches `m/harness/` and
`s/hashes.sha256`); the 300k stream is not included. Temperature 0, seed 42, 384 answer tokens. Each phase is one fresh server.
Every number comes from the server's own `timings` (`result.json`) or the client stopwatch (TTFT).

Native = plain llama.cpp path in the same binary (no PVC, `-c` large enough for the whole history).
PVC = a 4,096-cell live window plus the page.
Slot restore = llama.cpp's own `--slot-save-path` with `POST /slots/0?action=save|restore`.

## RTX 3080 10 GB, experts on the CPU (`-ngl 99 --n-cpu-moe 40`), `-ub 2048` (`m/`)

| | 50k native | 50k PVC | 100k native | 100k PVC |
|---|---:|---:|---:|---:|
| Cold first read, TTFT s | 63.0 | 58.2 | 120.8 | 137.4 |
| Decode, tok/s | 20.18 | 28.08 | 16.06 | 25.45 |
| Warm next turn on the running server, TTFT s / prompt tokens processed | 1.84 / 195 | 4.85 / 2,044 | 1.51 / 195 | 8.40 / 2,044 |
| Restart, next turn: plain (re-read everything), TTFT s | 54.73 | | 130.07 | |
| Restart, next turn: slot restore, TTFT s [from process start] | 0.57 [2.5] | | 0.65 [3.0] | |
| Restart, next turn: PVC page reload, TTFT s [from process start] | | 6.20 [7.7] | | 9.17 [13.2] |
| Restart, the saved request re-sent unchanged, TTFT s | 54.79 (slot restore cannot rewind the recurrent state; full re-read) | 5.30 | 123.54 | 7.75 |
| Saved state on disk | slot file 1.39 GiB | page 1.15 GiB + 2 x 0.06 GiB | 2.71 GiB | 2.22 GiB + 2 x 0.06 GiB |
| Recall | 5/5 | 5/5 | 5/5 | 5/5 |

Native at 200k did not fit in 10 GB with these flags (`m/results/200k/A/server-A1.log`).

## RTX 3080 10 GB, same build, `-ub 512`, page store of 204,800 cells in VRAM (`s/`)

| History | Decode tok/s, native / PVC | Recall, native / PVC | Warm next turn TTFT s, native / PVC | Restart next turn TTFT s, slot restore / PVC |
|---:|---|---|---|---|
| 50,000 | 20.79 / 28.81 | 5/5 / 5/5 | 1.40 / 8.57 | 0.56 / 10.3 |
| 100,000 | 15.71 / 26.85 | 5/5 / 5/5 | 1.51 / 9.73 | 0.61 / 11.7 |
| 200,000 | 10.92 / 22.52 | 5/5 / 4/5 | 1.70 / 11.51 | 0.72 / 16.1 |
| 300,000, page in host RAM | native does not load | – / 0.56 tok/s, 3/5 | – / 27.26 | – / 32.7 |

- The table includes the correct codes that the scorer missed in the plain 50k reply and both 200k PVC replies on this card. [Compare the replies and scoring](../recall-review.md).
- The 200k PVC miss changes with the micro-batch size: with `-ub 128` and nothing else changed, PVC scored 5/5 at 200k (`s/rtx3080/results_vram_ub128/`).
- At 300k with the page store in VRAM (319,488 cells) the allocation failed and the server **aborted** with `GGML_ASSERT(buf != NULL && "tensor buffer not set")` instead of a clean error (`s/rtx3080/results_vram/300k/B/server-B1.log`).
- Native ceiling with these flags: `-c 212992` loads, `-c 217088` fails (`s/native_ceiling/`).

## Three Tesla M40 24 GB, everything on the GPUs, `-ub 128` (`p/`)

| 200,000 tokens | Native | PVC |
|---|---:|---:|
| Decode, tok/s | 6.21 | 19.51 |
| Recall | 4/5 | 5/5 |
| Warm next turn TTFT s / prompt tokens | 5.92 / 195 | 6.32 / 195 (`LLAMA_PVC_GEN_MANIFEST=1`) |
| Restart, next turn TTFT s [from process start] | slot restore 1.71 [19.9] | 44.05 [57.3] |

## Scripts

`m/m_run.py` (phases A1-A4 native, B1-B3 PVC), `s/s_run.py` and `s/run_s.sh` (the same driver with `--ubatch`,
`--pvc-cells` and `--host-store`), `p/p_run.py`, `s/summarize_all.py`. Paths in the scripts and logs were redacted
(`~/`, `/data/`, `host`).
