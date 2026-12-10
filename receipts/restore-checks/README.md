# Restore checks over one long agent session (development build, December 10, 2026)

**Build and hardware:** our development build of the same engine (not the 18-patch release), Qwen4-35B-A3B dealignai Q8_0, four Tesla M40s, OpenCode as the agent client. Labelled the same way as `receipts/agent-session/`.

**What was checked.** One agent session, never reset, from a 4,209-token page at 09:39 to a 588,646-token page that evening, while the agent read files, ran commands and wrote code. Every turn the server:
1. compares the saved record of the conversation with the incoming prompt, token by token. Where a re-tokenized span splits differently but the text is identical, it matches by text. Where the text really differs, it keeps the matching part and recompiles from the first difference;
2. restores the saved model state and verifies it against the saved copy, value by value (`PVC restore verify differ=N of M`).

**Results** (`server_log_pvc_lines.txt`: the server's PVC status lines for the whole session, nothing else; folder paths and the session id replaced):

| | count |
|---|---|
| turns | 61 |
| turns that reused the saved page | 60 (the first turn of a new session has nothing to reuse) |
| restores verified | 60 |
| restores with any differing value | **0** |
| turns matched by text after a token re-split | 51 |
| turns where the saved generation record was unusable | 2: both were interrupted turns. The client drops the interrupted reasoning, so the prompt is shorter than the record. The server fell back to the compile record: 446,135 and 491,025 cells kept, **0 tokens recompiled** each time |

**What this does not show.** The log does not say whether the model *used* old context correctly; that is what the recall receipts measure (`receipts/agent-session/`, `receipts/july-990k/`). This receipt shows that the pages the model attended to were restored exactly, every turn.
