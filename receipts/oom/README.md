# A page store that does not fit in GPU memory (release build, RTX 3080 10 GB)

[oom2.sh](oom2.sh), [oom2.log](oom2.log), [server.log](server.log).

**Setup:** the README server command with the official model, `LLAMA_PVC_PREALLOC_CELLS=2000000` (about 44 GB of page
store on a 10 GB card) and `LLAMA_PVC_CHUNK_SIZE=1024`. The binary hashes are at the top of the log.

1. **Save path** (the README example's first turn):
   - The reply was normal.
   - At the save the server logged `could not allocate the PVC page store (2000256 cells, layer 3) on CUDA0: out of
     memory. Lower LLAMA_PVC_PREALLOC_CELLS, ...` and `PVC save failed (rc=-1) ... 0 cells were not written`.
   - No file was written.
2. **Compile path** (a 6,000-token prompt with a session id, compiled into the page in 1,024-token chunks):
   - The request got HTTP 500 with `PVC page store does not fit in memory; lower LLAMA_PVC_PREALLOC_CELLS or leave it
     unset so the store is sized from free memory`.
   - The server was still running.
   - Before this release that path aborted the server (`GGML_ASSERT(!batch_rendered)`).
3. **Afterwards:** a plain request was answered ("OK"), and the server stopped cleanly on SIGINT (exit 0).
