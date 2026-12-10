# Receipt: the 525,700-token agent session

Run on the **development build** of the same engine, not a build of this repository's 18 patches (see [BUILDS.md](../BUILDS.md)). The model was a Q8_0 build of Qwen4-35B-A3B.

Public receipt for the one-line agent-session highlight. The session records were kept on
the lab rig and are not public; this file quotes the record lines (redactions noted at the
end) so that every number here can be checked from this file alone. "RECEIPTS #n" refers
to numbered rows collected on 2026-12-09 from the rig's server log and report files.

## Numbers and where they came from

| Number | What it is | Record line quoted |
|---|---|---|
| 525,700 tokens | context depth the session reached | session tail: `Context 525,700 tokens`; sidebar line `525.7K (5%)` |
| 16.8 tok/s | decode speed while the agent was still writing at that depth | session tail: `Build · Qwen4 [build] Q8 PVC (M40) · 2h 43m · 16.8 tok/s` (internal build name withheld) |
| 2h 43m | wall time of the final tracked segment | same session-tail line |
| 400/400 + 40/40 | checker, train and held documents, final fix round | session tail: `checker ok 400/400 + ok 40/40`; RECEIPTS #25 quotes the report: `ok 400/400 (train), ok 40/40 (held); exit 0.` |
| 18/18 | tests at the final fix round | session tail: `tests 18/18 (new negative controls for every new rule)` |
| three Tesla M40 24 GB | hardware | RECEIPTS #3: `CUDA0   : Tesla M40 24GB (24465 MiB, 24362 MiB free)` (logged once per card, three times) |
| Qwen4-35B-A3B | model family served | RECEIPTS #5: loader reports `n_expert = 256`, `n_expert_used = 8`, `file type = Q8_0`; the served weights were a Q8_0 build of Qwen4-35B-A3B |
| 05:55 start | first save of the session, 649 min after start | RECEIPTS #1: `649.22.759 ... PVC saved: 6223 cells` = first save, 649 min after the 19:05:52 start = 05:55 |
| ~3.5 h to first build | local wall time to the first build | RECEIPTS #30: 05:55 to 09:23 = 3.5 h |

## Notes

- Redactions, following this repository's convention for copied logs: home paths would
  appear as `~/`, host names and user names were dropped, and the internal agent and build
  names in the session tail are withheld (shown as `[build]`). No IP addresses appear.
- The tail line quoted above has its internal build name replaced by `[build]`; every other
  token of that line is verbatim.
## Verbatim recall of the brief at 380,575 tokens

In the same session, about four hours into the work, the operator asked: "Show me verbatim the initial instructions." The instructions were a 34-line brief (3,402 characters) the agent had read with its file tool at the start of the session, and the file had not changed since.

- The request that produced the answer carried **380,575 input tokens** (the session's own token record for that turn: `input 380575, output 1193`).
- A line-by-line diff of the reply against the brief: **34 of 34 lines identical**. The only added text is one lead-in line ("Here it is, verbatim ...") and a closing question ("Did I get it right?"); character similarity 0.986, the difference being those two lines.
- The brief itself is not published here: it names the lab's private machines and paths.
