# Receipts

Every number in the README and LIMITATIONS comes from a file here. [BUILDS.md](BUILDS.md) names the binary behind each run.

Paths and host names in copied logs were redacted mechanically: the home directory became `~/`, the private project folder `lab`, the user name `user`,
data mounts `/data/`, host names `host`, private addresses `ADDR`. Numbers, token ids, probabilities and log lines are
otherwise unchanged.

| Folder | What it backs |
|---|---|
| [Five-fact recall review](recall-review.md) | Reviewed scores and the six replies where the original scorer missed correct codes |
| [Stitching](stitching/README.md) | December 12 lab test with an experimental tool, including the six assignments, responses and timing |
| [compile-speed/](compile-speed/README.md) | December 11 M40 development measurements and separate checks of the 23-patch public tree |
| `stranger-pass/` | A fresh clone built and run exactly as the README says |
| `official-model/` | The official ggml-org Q4_K_M: download hashes against the Hugging Face API, GGUF metadata, the README example and a 50,000-token recall run on an RTX 3080 |
| `functional/` | Release-build runs on one Tesla M40: restart and recall, the nine-switch M40 profile, backend op tests |
| `cpu/` | CPU-only build and the restart example on CPU |
| `pvc_off_equivalence/` | With PVC off the patched server behaves like upstream llama.cpp |
| `speed/` | The clean speed run: release build, official file, RTX 3080, with and without PVC at 100,000 and 200,000 tokens, plus the frozen inputs |
| `pvc-tests/` | Robustness: malformed pages, a symlinked sidecar, bad `/pvc` arguments, the compile-time allocation failure |
| `post-review/` | The last fixes (`/pvc` routes, end-of-turn capture log), verified on a CPU-only build of the final patches |
| `oom/` | A page store larger than the GPU fails with an error, not an abort |
| `warnings/` | Compiler warning counts, upstream vs patched, CPU-only and CUDA |
| `op-identity/` | Op-level byte identity for patches 0009-0017 and the measured `GGML_CUDA_MMVDQ` difference (Tesla M40) |
| `docker/` | Docker build from the `Dockerfile` |
| `dev-build/` | Long-context measurements (50k-300k tokens) made with the development build of the engine, quoted in LIMITATIONS |
| `restore-checks/` | One 588,646-token agent session on the development build: 60 of 60 page restores verified with zero differing values; how the server handled re-split tokens and interrupted turns |
| `comments/` | Proof that the comment rewrite changed only comments |
| `m40-v3/`, `m40-v4/`, `argsort/` | Op-level timings and the argsort test, recorded during development with the same kernel code (`SOURCES.tsv` lists their origin and sha256) |
| `gitleaks/` | Secret scan and the project's own public-release rules over the tree, the history and the patches |
| `THIRD_REVIEW_RESPONSE.md` | Each finding of the independent review, its fix and its evidence |
