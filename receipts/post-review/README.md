# Fixes from the post-review check, verified on CPU (2026-12-10)

A last check of the patches found four faults and two smaller points. All are fixed in the patch that introduced the
code (0004 and 0005). No GPU was free for this round, so the final build was verified on a CPU-only build. The CUDA
build was compiled but not run.

| Fault | Fix |
|---|---|
| `/pvc/capture` and `/pvc/checkpoint` answered 200 when the capture failed (page store did not fit) | They answer HTTP 500 with the `LLAMA_PVC_PREALLOC_CELLS` advice, like the compile path |
| Several page-changing `/pvc` requests queued during one reply: a slot release moves only one back, so the rest waited for some later request | When a page-changing `/pvc` request finishes, by any path, the next queued one is moved back too |
| `/pvc` argument checks did arithmetic (`end - start`, `offset + n_decoded`) before checking ranges, so huge values overflowed signed integers | Every integer argument is checked to be in [0, 2,147,483,647] before any arithmetic; outside it, HTTP 400 |
| A failed capture at the end of a turn ran the save on the emptied page and logged `PVC save failed (rc=-1)` | It marks the page dropped and logs once: `the page was dropped, this turn is not saved and the page on disk is left as it was`; the save is skipped |

The two smaller points:
- `llama_pvc_alloc`, an export nothing called, was removed. 18 `llama_pvc_*` symbols remain
  ([nm-llama_pvc.txt](nm-llama_pvc.txt)).
- docs/SWITCHES.md and LIMITATIONS.md now say exactly what happens with a symbolic link at the page path: the new page
  replaces the link and the target is not written.

## Build

`tools/materialize.sh` on the final patches gives commit `a389fe44` with tree
`a4f37fc3f12c4a20193269b70d2ade953736dbb6` ([builds/materialize.log](builds/materialize.log)). The build script is
`../warnings/build.sh`.

| Build | Result |
|---|---|
| CPU-only | exit 0, 0 warnings ([builds/cpu.log](builds/cpu.log)) |
| CUDA 11.8, sm_52 and sm_86 | exit 0, 1 warning, the same upstream `-Wstringop-overflow` warning as before and as upstream ([builds/cuda.log](builds/cuda.log)); not run |

The hashes of every binary used are at the top of [run.log](run.log). The CPU-only `llama-server` is `51e54ebc...`.

## Tests

The script is [run.sh](run.sh); the tests are in [fixes4.py](fixes4.py). They used the earlier Qwen4-35B-A3B file (see
the README) on the CPU, with `-c 4096 -np 1 -t 20`.

1. **Oversized arguments** ([args.json](args.json)). Ten `/pvc/capture` and `/pvc/checkpoint` requests used values up to
   ±2^63. Each got HTTP 400 naming the argument, for example `start (-1) must be between 0 and 2147483647`. The server
   stayed up.
2. **Queued requests** ([queue.json](queue.json)). Three page-changing requests (`/pvc/clear`, `/pvc/clear-attn`,
   `/pvc/clear`) were sent while a reply was being generated. All three answered 200 when the reply ended (21 s later).
   - Control: the previous release build, same test ([queue-old.json](queue-old.json)). The first request answered and
     the other two were still waiting when the client timed out after 240 s.
3. **Failed capture** ([failcap.json](failcap.json)). This used a throwaway copy of the source where every capture
   reports an allocation failure when `PVC_TEST_FAIL_CAPTURE=1` is set ([inject_failcap.py](inject_failcap.py); the
   diff is in run.log; never shipped).
   - `/pvc/capture` and `/pvc/checkpoint` answered HTTP 500 with the advice.
   - A session turn answered normally. Its log has only the dropped-page line: no `PVC save failed`, no `PVC saved`.
   - The server stayed up.
4. **PVC off against upstream** (Qwen2.5-0.5B-Instruct q8_0, `-c 8192 -t 16`). This compared the final CPU-only build
   with upstream `cc83d7b4` built the same way, at the default `-np` and at `-np 1`, with this repository's script and
   the second reviewer's (see `../pvc_off_equivalence/`). The verdict was IDENTICAL in all four comparisons
   ([off-result-npauto.txt](off-result-npauto.txt), [off-result-np1.txt](off-result-np1.txt),
   [off2-result.txt](off2-result.txt)).
5. **The README restart example on the CPU-only build** ([example-cpu.sh](example-cpu.sh),
   [example-cpu.log](example-cpu.log), [ex-cpu/](ex-cpu/)). It used the README commands without GPU flags. After the
   restart:
   - `PVC loaded: 69 cells`, and the page held 32 of 98 prompt tokens;
   - the answer was `LILAC-20820`;
   - `check_session_paths.py` passed (ALL PASS).
