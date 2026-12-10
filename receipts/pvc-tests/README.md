**[release-build/](release-build/)**: the same robustness tests with the release CPU build from `../BUILDS.md`.
The results: check_session_paths 13/13; 18 bad `/pvc` requests answered 400; each of the four malformed pages was refused
with a specific reason and the turn ran without it; the symlinked sidecar was not followed and the failure was logged;
a non-string `name` got 400; the server stayed up.

The rest of this folder: these tests ran on builds of the series at commit `ec0e0cd` in the working repository, built
before the release build in `../BUILDS.md`. The published patches add one change after it: a non-string `name` on
`/pvc/save` and `/pvc/load` now gets HTTP 400 instead of 500. The build logs and page stores mentioned below are not
included; the page stores held about 1 GB of test pages.

# PVC fix round 2 (INDEPENDENT_REVIEW_2 F1-F6, N10, compile-failure abort): receipts, 2026-12-09

Final series: rs main 4c2651c (tree dd41413ee16ac4d2c81f6214f1ed6dc12147edd3), 18 commits on upstream cc83d7b4.
The final builds and runs below came from ec0e0cd, which has the SAME tree (dd41413). 4c2651c only moves
the queued /pvc/save and /pvc/load handlers from patch 0018 into 0005.

## Builds (host, ../build.sh, nice 19)
- final-cpu  (../final-cpu.log):  exit 0, 0 warnings
- final-cuda (../final-cuda.log): exit 0, 1 warning (the known -Wstringop-overflow in stl_algobase.h)
- nm-llama_pvc.txt: `nm -D libllama.so | grep ' T llama_pvc_'` for both builds (the same 19 symbols)

## final/: functional checks with the final CPU build (run-final.sh)
- Restart example (base_model_check.py restart, LLAMA_PVC_PREALLOC_CELLS=8192, -t 20, port 18961):
  turn 2 answered LILAC-20820, and the log has "PVC loaded: 69 cells" (final/restart/).
- check_session_paths.py: ALL PASS, 13 checks (final/paths.log).
- tests.py (final/tests.json, final/tests.log, final/main-server.log), one server on port 18962:
  - 18 bad /pvc requests all return HTTP 400 and the server stays up. They cover negative or reversed spans,
    offsets past the page, totals past the limit, wrong types, missing arguments, a non-JSON body, and
    save/load names ending in .tok, .tmp or .d3.
  - Malformed pages, each a copy of a real page this server wrote: truncated to half; first K length set to 2^40;
    cell count set to 0x7ffffff0; first K length 64 bytes short.
    - Each one logs "llama_pvc_load: page file ... is malformed: ...; not loading it".
    - The turn then runs without the page (HTTP 200) and saves a new, valid page under that name.
    - Peak RSS (VmHWM) stays at 12.63 GB across all four cases, so there was no large allocation.
  - Symlinked sidecar: sym-test.pvc.last.tok links to final/outside.txt.
    - The log has "PVC save failed: cannot create ...: Too many levels of symbolic links" and
      "PVC save failed for .../sym-test.pvc: the page was written but a sidecar file was not". There is no "PVC saved" line.
    - The sha256 of outside.txt is unchanged. The failed write removes the link itself, not its target.

## compile-fail/: page store allocation failure during chunk compile (run-compile-fail.sh)
These use THROWAWAY FAULT-INJECTED BUILDS that are never shipped:
- ../inject-old is 309334b, the series before this round. ../inject-new is 493a750.
- Each is built from ../src-inject-* with the 3-line patch from inject.py. The patch makes the first
  pvc_capture_chunk at a non-zero page offset take the allocation-failure path.
- The final code has no env switch for this.

Settings: -c 1024, LLAMA_PVC_CHUNK_SIZE=256 and a 3662-token prompt, so the second chunk fails.
- old: request 1 gets HTTP 500, then the server aborts with
  "server-context.cpp:232: GGML_ASSERT(!batch_rendered) failed" (exit 134). This reproduces the host failure.
- new: request 1 gets HTTP 500 ("PVC page store does not fit in memory ..."), /health returns 200 and nothing is saved.
  Request 2 (same session) compiles the page and answers K259-55, which is correct, then logs "PVC saved: 3669 cells".
