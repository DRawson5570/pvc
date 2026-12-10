# Response to the independent review (2026-12-09)

The review found 5 BLOCK, 7 FIX and 12 NOTE. Each finding is listed below with what changed and the evidence.
"Final tree" means llama.cpp `cc83d7b4` plus the 18 patches in `patches/`.

## BLOCK

**B1. History published the lab comments.**
The repository is now one root commit holding only the final tree. The earlier history is not part of it.
Every blob reachable from the new history was searched for three-digit internal bug tags, host names, internal file
names, "production", "BUGS", personal email addresses and private addresses. The results are in
[gitleaks/](gitleaks/README.md). Python caches are ignored (`.gitignore`: `__pycache__/`, `*.pyc`).

**B2. Stock llama-server changed with PVC off.**
PVC is now on only when `LLAMA_PVC_DIR` is set and not empty. Every non-PVC change is gated on it or reverted to
upstream:
- slot pinning, the system-message render, the mtmd media flag, request-field parsing, forced `kv_unified` and the
  `/pvc/*` routes (404 when off);
- reverted: the recurrent-memory warning, the K-only attention V view, the mrope read, the PDL build guard and the
  context out-of-memory message.

Evidence: [pvc_off_equivalence/](pvc_off_equivalence/README.md). Patched against upstream `cc83d7b4` on Qwen2.5-0.5B,
temperature 0, at the default `-np` (4 slots) and at `-np 1`. The run covers a system-message chat, a 4-turn chat, two
interleaved conversations (3 turns each) and a request with a `session_id`. Text, `prompt_n`, `cache_n` and the logged
slot choices are identical.

**B3. README and LIMITATIONS oversold.**
- The README now says upstream already has `--slot-save-path` and `--cache-ram`, and names what PVC adds: saving every
  turn without a call, a page that need not fit in the live cache, and decode at depth (development-build figure).
- It no longer says PVC "only processes the new part". It states that the demo reused 32 of 97 tokens and that the
  warm turn re-reads the window. Page joins are not claimed.
- [LIMITATIONS.md](../LIMITATIONS.md#costs) now states each cost with its receipt:
  - warm turn: 8.4 s vs 1.5 s at 100k;
  - slot restore is faster on restart in the extend case: 0.6-1.7 s vs 6-44 s;
  - speed falls with length;
  - 200k recall is 4/5 or 5/5 on both paths, depending on settings;
  - the 300k abort.
- These numbers come from the release-video measurements, copied to [dev-build/](dev-build/README.md) and labelled as
  the development build.
- The abort was fixed in code (see F1). A test now shows a clean error instead ([oom/](oom/README.md)).

**B4. Model provenance.**
The official `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M was downloaded: three split files, whose sha256 equal the Hugging Face
API LFS hashes ([official-model/download/](official-model/download/)). With the release build on the RTX 3080:
- The README example passed: 68 cells, 32 of 97 reused, `LILAC-20820`, 13/13 path checks, files 0600.
- 50k recall with the Measurement M harness: 4/5 on both paths, the same fact missed.

[official-model/](official-model/README.md) has the details, including the host-load caveat on its speeds. The README
links that file, with its hashes and a download command. The earlier runs are labelled as from "a Q4_K_M GGUF whose
metadata names Qwen4-35B-A3B (sha256 8f8e4bd9...), download source not traceable". The two files' metadata differ, and
both dumps are kept.

**B5. Kernel claims without receipts.**
[op-identity/](op-identity/INDEX.txt) holds op-level tests on the Tesla M40 for 0009, 0010, 0011, 0012, 0013, 0014 (both
arms), 0015, 0016 and 0017, each against the stock kernel. A GPU trace shows which kernel ran, and LD_DEBUG gives the
sha256 of the library loaded. All outputs are byte-identical.

The MMVDQ "about 1e-5" claim was wrong. The measured difference is about 4e-3 relative L2 (3.4e-3 to 1.1e-2). Against
an exact reference, MMVDQ is 5e-7 to 3e-5 off and the stock kernel about 3.8e-3 off. The 0003 commit message, its code
comment, SWITCHES and LIMITATIONS now give the measured figures, and the receipt's claim line says the old claim was not
confirmed.

These receipts were built from the series before the review fixes (tree `87b37dde`). Since then the kernel files they
exercise changed only as follows, with no code those tests run:
- `fattn.cu`: the debug trace was removed;
- `common.cuh`: the PDL guard was reverted to upstream (inactive for sm_52 and sm_86);
- `mmvdq.cu`: a comment.

The 0010 arms ran with the old trace variable to show the kernel. The final tree no longer reads it.

`GGML_CUDA_GRAPHS_BELOW_AMPERE` has no receipt and makes no identity claim. The README says so.

## FIX

**F1. Debug leftovers.**
Removed:
- the FA kernel-selection trace;
- the commented `f_db` blocks;
- `llama_pvc_dump_active_checksums`, the duplicate `llama.h` declarations, `llama_pvc_force_save` (declared, never
  defined), `llama_pvc_set_ingest_window` and the `pvc_truncate` request field;
- 10 debug or dead environment variables: `GGML_FATTN_TRACE`, `LLAMA_QSA_DUMP`, `LLAMA_GDN_FUSED_AR`,
  `LLAMA_GDN_FUSED_CH`, `LLAMA_FFN_CHUNK_TOKENS`, `LLAMA_PVC_INGEST_WINDOW`, `LLAMA_PVC_NO_FA`, `LLAMA_PVC_DEBUG_ROW0`,
  `LLAMA_QSA_TOPK` and `LLAMA_PVC_SSM_DUMP`. [../docs/SWITCHES.md](../docs/SWITCHES.md) now lists the 43 that remain.

Also, a page store that fails to allocate now returns an error instead of aborting.

Warnings are now the same as upstream: CPU-only 0 and 0, CUDA 1 and 1, and the one CUDA warning is upstream's
([warnings/](warnings/README.md)).

**F2. Default changes not gated.**
- The system-message render, the mtmd flag and the slot rules now apply only with PVC on (B2).
- The recurrent warning is restored.
- 0009-0011 still run on every NVIDIA GPU when the shapes match. README, LIMITATIONS and SWITCHES now say so, with their
  byte-identity receipts (B5).

**F3. Patches not one feature each.**
0004 and 0005 were not split. Their parts depend on each other, so splitting would not be mechanical: each new step would
have to be rebuilt and retested. The README says this.

**F4. /tmp fallback and file modes.**
- The `/tmp/pvc_sessions` default is removed. With `LLAMA_PVC_DIR` unset, session ids are ignored and nothing is written.
- Pages, sidecars and manifests are created with mode 0600. An existing file is narrowed to 0600 and a symbolic link
  at the path is refused.

Evidence: store listings in [functional/run.log](functional/run.log), [cpu/README.md](cpu/README.md),
[official-model/example.log](official-model/example.log) and [stranger-pass/](stranger-pass/README.md).

**F5. README usability.**
The README now has:
- a model download link with hashes;
- Docker wording that says only "builds", with the image rebuilt from the final patches ([docker/](docker/README.md));
- Python 3 in the requirements;
- `check_session_paths.py` described as what it checks;
- page sizes.

**F6. Stale maintainer and receipt files.**
- Removed `READY_CHECKLIST.md`, `ASTRA_REVIEW.md` and `receipts/SECOND_PASS.md`, and the receipt folders of earlier
  builds: `build/`, `functional/earlier*`, `second-pass*`, `astra-kernels/` and `patch-0018/`.
- The release-build runs replace them.
- `comments/per-patch-compare.txt` is the corrected run: all SAME with the one deliberate `mmvf.cu` change reverted.

**F7. Binary behind each run.**
[BUILDS.md](BUILDS.md) gives the source tree and the sha256 of every binary used. `functional/run.log` starts with the
hash list and the source commit.

## NOTE

- **N1. Secret scan.** Re-run on the final repository ([gitleaks/](gitleaks/README.md)). `noreply@anthropic.com`
  stays in the single commit's co-author line, as declared in CREDITS.
- **N2. Jargon.** Words such as "cartridge" and "re-mint" remain in code comments of 0004/0005 (about 80 added lines).
  The patches were left as they are, to keep the built and tested tree.
- **N3. License and credits.** Unchanged.
- **N4. Comment rewrite.** Confirmed. The receipt was corrected (F6).
- **N5. Stranger build on the RTX 3080.** Repeated with the final tree and the official model (B4), and on the Tesla M40
  ([stranger-pass/](stranger-pass/README.md)).
- **N6. Docker on a GPU.** Still not run. The README says so.
- **N7. README numbers.** The table was rebuilt from release-build receipts. The gather and top-k logs that could not
  show which kernel ran were replaced by [op-identity/](op-identity/INDEX.txt), whose GPU traces show it.
- **N8. Profile caveats.** The new profile run states that the host was shared (+8% to +22%).
- **N9. SWITCHES.** Rewritten for the final tree: 43 new variables, one row each, no `path:line`.
  `kv_unified` is described as forced only with PVC on and more than one slot.
- **N10. Slow saves on a busy disk.** A data point; nothing to fix.
- **N11. Commit-message numbers.** Left in the messages. The README says only numbers in README, LIMITATIONS and
  SWITCHES are backed by receipts.
- **N12. Switch name says Ampere.** The name was not changed in this round. SWITCHES and the README say the cut-off is
  Volta (cc < 7.0).

---

# Second independent review (2026-12-09, evening): 0 BLOCK, 6 FIX, 11 NOTE

Every fix below went into the patch that introduced the code. The series is still 18 patches, and Astra still authors
0009-0011. All receipts named here were made with the final release build ([BUILDS.md](BUILDS.md)), unless a receipt
says otherwise.

## FIX

**F1. Byte identity of 0009-0011 was shown on one GPU only.**
README, LIMITATIONS and SWITCHES now say the op tests ran on a Tesla M40 (sm_52) only. They also give each patch's
conditions:
- 0009: a single-column F32 gather;
- 0010: the tile FA kernel at head size 256, one query, at least 32,768 masked key positions;
- 0011: k = 2,051, and only where CUB has no top-k of its own.

They also say 0009 and 0010 are compiled into HIP and MUSA builds. In 0011 the literal is now a named constant with
its derivation: indexer top-k 2048 + compress ratio 4 - 1.

**F2. Symlink wording and a silent sidecar failure.**
- A sidecar that cannot be written (a symbolic link refused by `O_NOFOLLOW`, or any write error) now fails the save.
  The log says `PVC save failed ...` with the file and the error, and no longer `PVC saved`.
- SWITCHES now says that the page is written to `<page>.tmp` and renamed, so a link at the page path is replaced, not
  followed. It also says that reads follow links, and that the 0600 mode and `O_NOFOLLOW` apply on POSIX systems only.
- The symlink test (outside file unchanged, failure logged) is in `pvc-tests/`.

**F3. Unused public exports.**
- Removed: `llama_pvc_capture`, `replay`, `extend`, `evict`, `release_workspace`, `load_page`, `set_n_cells`, `get_k`,
  `get_v`, `set_k` and `set_v`.
- `llama_pvc_max_cells_for_vram` is now internal.
- 19 `llama_pvc_*` symbols remained at this round (18 after the post-review check removed `llama_pvc_alloc`). Every one that copies into or out of a caller buffer takes a size.

**F4. /pvc handlers touched the context from HTTP threads.**
- The handlers now only parse the request. The work runs as a task on the server's main loop (`SERVER_TASK_TYPE_PVC`).
- Requests that change the page wait until no request is being processed.
- Integer arguments are range-checked against the context and the page bound; out-of-range values get HTTP 400.
- A non-string `name` gets HTTP 400.
- 18 bad-argument requests all got HTTP 400, and the server stayed up (`pvc-tests/`).

**F5. The page loader sized buffers from the file.**
`llama_pvc_load` now reads through a reader bounded by the file's measured size. Before anything is allocated, it checks
these against the file length and the model's tensors:
- the layer count;
- every block length;
- the cell count;
- the per-layer K/V/index sizes;
- the recurrent-state size;
- the delta files.

A mismatch logs `page file X is malformed: <reason>; not loading it` and clears the page, and the turn runs without the
page. Sidecar readers bound their counts by the file size too.

Four corrupted copies of a real page were tested: truncated, a 2^40 length, a huge cell count, and a short K block. Each
was refused with a specific reason, and peak RSS did not change after the first case (`pvc-tests/`). LIMITATIONS now says: load only pages you created.

**F6. Jargon in log strings.**
User-visible log text no longer says "cartridge", "re-mint", "lane" or shouting words. The warm-turn line now reads
`... cells reused (N preamble + M conversation)`. About 70 comment lines were also rewritten, and the comment references
to `x-pvc-*` headers and to `qwen3.6` were removed. Identifiers, JSON fields and environment variables keep their names;
`pvc_remint` and `pvc_restore_ssm_wick` remain as internal identifiers.

**Also found and fixed in this round.** When the page store failed to allocate during a chunk compile, the server sent
the error and then aborted (`GGML_ASSERT(!batch_rendered)`). The RTX 3080 runs found this. The failed compile now clears
the batch, the page and the ring and releases the slot. Two tests cover it:
- the real failure on the RTX 3080 ([oom/](oom/README.md));
- a throwaway injected-failure build on CPU (`pvc-tests/`).

## NOTE

- **N1 (keyword hits):** all acceptable. Nothing changed.
- **N2 (gitleaks version):** `.gitleaks.toml` now uses the single-table `[allowlist]` form. gitleaks 8.24.3 and 8.30.1
  both report 0 ([gitleaks/](gitleaks/README.md)).
- **N3 (the release tree's id):** the release binaries are now built from `tools/materialize.sh` on the published
  patches. The materialized tree id is recorded in [BUILDS.md](BUILDS.md), and anyone can reproduce it.
- **N4 (inputs not shipped):** the frozen token streams for the speed run (100k and 200k) and for the 50k run are now in
  `speed/harness/`, and the runs can be repeated. They are synthetic records. The development-build README says which
  of its inputs are not included.
- **N5 (impl hashes):** `pvc_off_equivalence/` and BUILDS.md now give `libllama-server-impl.so` and `libllama.so`
  hashes for both builds.
- **N6 (bisect hazard):** LIMITATIONS says to apply the whole series, because 0018 closes a traversal present in
  0005-0017.
- **N7 (MTP message, 0006/0007 with PVC off):**
  - LIMITATIONS says Qwen4 MTP speculative decoding is not supported in this build.
  - The README's PVC-off sentence now says "for every model upstream can load".
- **N8 (`LLAMA_PVC_SLAB_MB` without the directory, swa_full):** SWITCHES documents both.
- **N9 (slow first save):** the README says to wait for `PVC saved` before stopping the server, and
  `tools/base_model_check.py restart` now waits for it too.
- **N10 (style):**
  - The dead ternaries are back to the upstream lines.
  - Shouting comments are gone.
  - The `extern "C"` block is re-indented.
  - `/pvc/save` and `/pvc/load` refuse names ending in `.tok`, `.tmp` or `.d<digits>`.
  - The two private-open helpers stay separate: one is in libllama and one in the server, and sharing one would mean a
    new public function.
  - The commented-out `unblock_count` line was already gone from the tree.
- **N11 (patch headers):** unchanged. The README already discloses commit-message timings.

## Also requested with the second review

**A speed run on the release build** ([speed/](speed/README.md)). It used the official model on the RTX 3080, with
and without PVC, at 100,000 and 200,000 tokens, with Measurement M's driver.

| | 100k plain | 100k PVC | 200k plain | 200k PVC |
|---|---:|---:|---:|---:|
| decode, tokens/s | 14.87 | 14.89 | 10.25 | 13.39 |
| recall | 5/5 | 5/5 | 5/5 | 4/5 |

Where this run departs from the request:
- **`-ub 256` and `-ub 128`, not 512.** With the official file neither arm fits 200k at `-ub 512` on 10 GB. At
  `-ub 256` both 200k arms ran out of GPU memory; those failed attempts are kept.
- **The host was not idle.** Another job's video rendering ran throughout, and a quiet-host gate found no window in 50
  minutes. The load was sampled every 5 s and is reported. The 200k plain phase ran under heavier load than the 200k
  PVC phase.

The README's inconclusive 50k speed line is gone. The development-build numbers stay only under LIMITATIONS, Costs.

**Checks repeated on the final tree:**
- **PVC-off equivalence:** IDENTICAL to upstream at both `-np` settings with this repository's script and with the
  second reviewer's script. That includes `LLAMA_PVC_FILE` alone and an empty `LLAMA_PVC_DIR`.
- **README example and stranger's pass:** run on the Tesla M40 and on the RTX 3080.
- **Page store too large for the GPU:** tested on both the save path and the compile path.
- **Docker:** the image was built.
- **gitleaks and the privacy sweeps:** see [gitleaks/](gitleaks/README.md).

# Post-review diff check (2026-12-10): 0 BLOCK, 4 FIX, 2 NOTE taken

The fixes went into the patches that introduced the code (0004 and 0005). No GPU was free, so they were verified on a
CPU-only build of the final patches. The CUDA build was compiled (same 1 warning as upstream) but not run. Receipts are
in [post-review/](post-review/README.md).

- **F1. A failed capture answered 200 on `/pvc/capture` and `/pvc/checkpoint`.** Those routes now return HTTP 500
  with the `LLAMA_PVC_PREALLOC_CELLS` advice. Tested with a throwaway build where every capture fails: both routes
  answered 500.
- **F2. Deferred `/pvc` requests could strand.** A page-changing `/pvc` request moves the next deferred task back to
  the queue when it finishes. Tested by sending three page-changing requests during one reply: all three completed.
  The previous build answered one and left two waiting past a 240 s timeout.
- **F3. Signed overflow in the argument checks.** Every integer argument is checked against [0, INT_MAX] before any
  arithmetic. Tested with ten requests using values up to ±2^63: each got HTTP 400.
- **F4. Misleading log after a failed end-of-turn capture.** The page is marked dropped, the save is skipped, and one
  line says the turn is not saved and the page on disk is left as it was. Tested with the same throwaway build: that
  line appears, and no "PVC save failed" line does.
- **N1 (symlink at the page path):** SWITCHES and LIMITATIONS now say that the new page replaces the link without
  writing its target, and that a link at a temporary or sidecar path makes the save fail.
- **N2 (`llama_pvc_alloc`):** removed; 18 `llama_pvc_*` exports remain.
- **N7 (memory wording):** the README now says peak memory did not change after the first malformed page.
- **Checks repeated on the final patches, all on CPU:**
  - PVC off identical to upstream at the default `-np` and at `-np 1`, with both scripts;
  - the README restart example: `LILAC-20820` after a restart;
  - gitleaks and the privacy sweeps.

  The GPU, M40 and Docker receipts ran the build before these fixes; [BUILDS.md](BUILDS.md) lists exactly what differs.
