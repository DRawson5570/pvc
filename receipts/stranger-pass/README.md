# Stranger's pass on the final tree (2026-12-09)

The repository's single commit was cloned into a new, empty directory from a git bundle. That commit (`83cf525`) was an
earlier version of the current one. `tools/`, `pins/` and the `Dockerfile` are identical in both. Its `patches/` came
before the post-review fixes: four `/pvc` route and end-of-turn logging fixes and one removed export, in 0004 and 0005
(see `../post-review/`). The README's build and run steps have not changed. README "Build" and
"Run: restart and recall" were then followed word for word.

## Build and run on a Tesla M40 ([m40/](m40/))

Script: [stranger-b.sh](m40/stranger-b.sh). Log: [stranger-b.log](m40/stranger-b.log). As the README says, the script waits for
`PVC saved` in the log before it stops the server.

The build added three things the README states for this hardware:
- CUDA 11.8 on `PATH`;
- `CMAKE_CUDA_ARCHITECTURES="52;86"`;
- `-DCMAKE_CUDA_HOST_COMPILER=g++-11` (M40 notes).

The server ran with `-ngl 99 --n-cpu-moe 40` (M40 notes).

- `materialize.sh` fetched `cc83d7b4` and applied the 18 patches. The build finished with exit 0, and
  `llama_pvc_capture_chunk` is exported. There was one compiler warning: upstream's own, see `../warnings/`.
- `remember`: "Your booking reference LILAC-20820 is confirmed for your winter ferry trip."
- After SIGINT and a restart, `recall` returned `LILAC-20820`. The log shows `PVC loaded: 68 cells` and `page holds 32
  of 97 prompt tokens` ([server-run2.log](m40/server-run2.log)).
- `check_session_paths.py`: 13 of 13 passed. Every file in the store is mode `-rw-------`.
- Model: the earlier file (sha256 `8f8e4bd9...`), because the official file is on another host.

## The same build on an RTX 3080 with the official model ([rtx3080/](rtx3080/))

The binaries from the build above were copied to the RTX 3080 host. That host has no CUDA 11.8 toolkit, so the
CUDA 11.8 runtime libraries were copied with them. The README command was then run with the official ggml-org file,
with no `-ngl`. Script: [example-stranger-b.sh](rtx3080/example-stranger-b.sh), log [example-stranger-b.log](rtx3080/example-stranger-b.log).

The results:
- `LILAC-20820` after the restart;
- `PVC loaded: 68 cells` and 32 of 97 tokens reused;
- 13 of 13 path checks passed;
- every file is mode 0600.

`llama-server` sha256 `a24595ceb6bc295dd37accb694930e9fee1507a63120401a6f46030a3e984dac`.
The other library hashes are in [stranger-b.log](m40/stranger-b.log).
