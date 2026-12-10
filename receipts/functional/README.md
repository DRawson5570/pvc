# Model runs on one Tesla M40 12 GB (release build)

Model: the Q4_K_M file with sha256 `8f8e4bd9b97bbfa6eba2c3535ecbccb281ccc8687a80c0cd82e24ed402eb73c5`, whose metadata
names Qwen4-35B-A3B. Its download source is not traceable; `../official-model/` covers the official file.

Setup:
- experts on the CPU: `-ngl 99 --n-cpu-moe 40 -t 20`;
- a Xeon E5-2680 v2 host, shared with idle processes.

Binaries are listed in `../BUILDS.md`. Script: [run.sh](run.sh). Log: [run.log](run.log).

- `restart/`: `tools/base_model_check.py restart`. After a restart the page loaded (68 cells) and the answer was
  `LILAC-20820`. Page files are 0600.
- `profile/`: all nine M40 switches off vs all nine on, 3 prompts x 128 tokens x 3 rounds, greedy.
  - Tokens and top-5 log-probabilities were identical.
  - Median decode, off -> on, in tokens/s: code 16.67 -> 19.19, prose 17.13 -> 19.71, edit 16.48 -> 21.29
    (+15%, +15%, +29%).
- `ops/`: `test-backend-ops` for MUL_MAT, MUL_MAT_ID, GET_ROWS, TOP_K, ARGSORT, RMS_NORM and FLASH_ATTN_EXT. All passed,
  with all switches off and with the nine-switch profile.
