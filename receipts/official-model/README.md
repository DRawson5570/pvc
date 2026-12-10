# The official ggml-org Q4_K_M on the RTX 3080 (2026-12-09)

## The file

`ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M, three split files, downloaded from Hugging Face ([download/dl.sh](download/dl.sh)).
The sha256 of each file ([download/SHA256SUMS.local](download/SHA256SUMS.local)) equals the LFS hash the Hugging Face
API lists for it ([download/hf-api-tree.json](download/hf-api-tree.json); repository revision
`a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` in [download/hf-api-model.json](download/hf-api-model.json), whose model card
names `Qwen/Qwen4-35B-A3B` as the base model). GGUF metadata: [download/gguf-metadata.txt](download/gguf-metadata.txt)
(`general.name = Qwen4-35B-A3B`, 55.52B parameters, per-layer token embedding 20.48B at IQ4_NL, no imatrix).

For comparison, [earlier-file/gguf-metadata.txt](earlier-file/gguf-metadata.txt) is the metadata of the file used for
the M40 runs (sha256 `8f8e4bd9...`): `general.name = Source Hf Qwen4 35b A3B`, 56.38B parameters, an imatrix
quantization. Its download source is not traceable.

## README example with the release build

[example-final.sh](example-final.sh), [example-final.log](example-final.log), server logs in [ex-final/](ex-final/): the
release build from `../BUILDS.md`, the README's run command, waiting for `PVC saved` before the restart.
`remember` gave "Your booking reference LILAC-20820 is confirmed for your winter ferry trip."; after the restart
`recall` gave `LILAC-20820`, with `PVC loaded: 68 cells` and `page holds 32 of 97 prompt tokens`; `check_session_paths.py`
13 of 13; every store file is mode 0600.

## Earlier runs (the series after the first review, tree `493dd939`)

### README example

[example.sh](example.sh), [example.log](example.log): the README's run command (no `-ngl`; the server fitted the model
to the 10 GB card by itself) with `LLAMA_PVC_DIR` and `LLAMA_PVC_PREALLOC_CELLS=16384`.

- `remember`: "Your booking reference LILAC-20820 is confirmed for your winter ferry trip."
- After SIGINT and a restart, `recall`: `LILAC-20820`; log `PVC loaded: 68 cells`, `page holds 32 of 97 prompt tokens`.
- `check_session_paths.py`: 13 of 13 passed. Every file in the store is mode 0600.

### 50,000-token recall and decode

The Measurement M driver ([m_run_release.py](m_run_release.py), the development-build harness with only the binary,
library check and model path changed): a frozen 50,000-token history with five facts, temperature 0, 384 tokens.
Native = PVC off, `-c 51200`. PVC = `-c 4096` and a 131,072-cell page store in GPU memory. Experts on the CPU,
`-ub 2048`, i9-10900K.

| | Native | PVC |
|---|---:|---:|
| Recall (read by hand) | 4/5 | 4/5 |
| Decode, tokens/s | 18.97 | 16.01 |
| Cold first read, TTFT s | 75.9 | 62.0 |
| Warm next turn on the running server, TTFT s / prompt tokens processed | 1.55 / 195 | 11.39 / 2,044 |
| Restart, next turn: slot restore / PVC page reload, TTFT s [from process start] | 0.65 [3.2] | 7.30 [10.4] |

- Both paths missed the same fact: entry 14639 was given as "south dock updated return notices" instead of "repair bay
  updated return notices". The other four facts were right on both paths. With the earlier file both paths scored 5/5
  (`../dev-build/`).
- The host was not idle during this run (load average 11-14 from other processes, [m50k.log](m50k.log)). A first run
  ([run1-shared-cpu-*](run1-shared-cpu-m50k.log), `results-run1-shared-cpu/`) overlapped a video encode on the same CPU
  and gave decode 7.63 (native) and 24.29 (PVC) tokens/s with the same recall. Decode speed from these two runs is
  therefore not a reliable comparison. The development build's numbers are in `../dev-build/`.
