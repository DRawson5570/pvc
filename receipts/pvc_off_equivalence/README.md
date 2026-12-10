# PVC off behaves like upstream llama.cpp (release build, 2026-12-09)

**Question:** with PVC off, does the patched `llama-server` behave exactly like upstream at the pin?

**Setup:**
- RTX 3080 10 GB, Qwen2.5-0.5B-Instruct q8_0, `-ngl 99 -c 8192`;
- no `LLAMA_*` or `GGML_*` variable set unless stated, temperature 0;
- binaries: the release build and upstream `cc83d7b4`, built on one host with identical flags. Both are listed with
  `llama-server`, `libllama.so` and `libllama-server-impl.so` hashes in [../BUILDS.md](../BUILDS.md).

**Test 1, this repository's script** ([pvc_off_compare.py](pvc_off_compare.py), compared by [compare.py](compare.py)).
The requests:
- a plain chat;
- a chat with a system message;
- a 4-turn conversation, resent whole each turn;
- two conversations interleaved for 3 turns;
- a chat carrying `session_id`.

It ran at the default `-np` (4 slots) and at `-np 1`. Reply text, `prompt_n`, `cache_n` and the logged slot choices were
identical: **VERDICT: IDENTICAL** at both settings ([result-npauto.txt](result-npauto.txt), [result-np1.txt](result-np1.txt)).

**Test 2, the second independent reviewer's script** ([off_compare2.py](off_compare2.py), compared by [cmp.py](cmp.py)).
It ran with `--slot-save-path`, at the default `-np` and at `-np 1`, and covers:
- a system-message chat;
- six conversations interleaved for 3 turns;
- `/completion` with `cache_prompt` twice;
- a chat carrying `session_id`, `pvc_readonly` and `pvc_disable`;
- a streaming chat;
- GET and POST of `/pvc/*` routes (404 in both builds);
- `/slots/0` save and restore (200 in both), then a chat.

It compares text, the top-2 log-probabilities of the first 8 tokens, `prompt_n`, `cache_n`, route status codes and the
logged slot choices (21 by LCP, 3 by LRU in both builds). The result was **IDENTICAL** at both settings
([result-r2.txt](result-r2.txt), first two lines).

**Test 3, PVC variables set without a store** (default `-np`, no slot path):
- `LLAMA_PVC_FILE` set with `LLAMA_PVC_DIR` unset;
- `LLAMA_PVC_DIR` set but empty.

Both were IDENTICAL to upstream run the same way, and no file was created ([result-r2-env.txt](result-r2-env.txt)).
`result-r2.txt` also lists these two runs against an upstream run *with* a slot path; they differ there only in the
slot save/restore steps that their runs did not make.

**The only log difference:** the patched build adds one line, `PVC is off: LLAMA_PVC_DIR is not set`.
