# Receipt: the July 990,000-token needle (Qwen3.6-35B-A3B, huihui build)

Public receipt for the July record quoted in the README Highlights. The underlying records
were kept on the lab rig and are not public; this file quotes the record lines (redactions
noted at the end) so that every number here can be checked from this file alone.

## Numbers and where they came from

| Number | What it is | Record line quoted |
|---|---|---|
| 262,144 tokens | the model's native context window; the rung at which "past-native" is 0% | `native_window_lines.txt`: `rung past-native k4v4 fp16 delta` / `262,144 0% 6/6 5/6 -1`; `SESSION_HANDOFF_excerpt.md`: `extending a 262K-native model (qwen), not 1M-native ones` |
| 1,000,041 cells (~1M tokens) | size of the PVC page held on the rig | `SESSION_HANDOFF_excerpt.md`: `summit1m_k4v4.pvc   1,000,041 cells  flags=26  5,826,166,308 B`; same section: `Within 73 cells and 330 KB of the pre-damage original.` |
| 990,000 tokens back, exact | a code planted 990,000 tokens back came back exactly | `SESSION_HANDOFF_excerpt.md`: `@990K  HIT exact  FROST-DINGO-2236  536 s   <- same needle AND same timing as the original store` |
| 3.8 times past the native context window | derived: 990,000 / 262,144 = 3.78 | arithmetic on the two numbers above |
| 6/6, 6/7, 4/7 | wider recall batteries at depth were mixed (k4v4 store) | `native_window_lines.txt` rung table: `262,144 0% 6/6 5/6 -1` / `400,000 34% 6/7 6/7 0` / `600,000 56% 4/7 5/7 +1` |
| Qwen3.6-35B-A3B, huihui build | the model | `Modelfile_head.txt`: `Sampling defaults for the qwen35b-pvc tags (huihui Qwen3.6-35B-A3B MoE).` |
| July | date of the record | `native_window_lines.txt`: `SETTLED 2026-07-30` |

## Notes

- The 990K line quoted is from the 2026-08-06 rebuild section of the handoff
  (`REBUILT: summit1m_k4v4.pvc`), which the record states reproduced the original store's
  needle and timing (`same needle AND same timing as the original store`). The July dating
  is the 2026-07-30 settlement line above.
- Redactions: backup and store paths under private mount points were dropped from the
  quoted lines. No host names, IP addresses, home paths, user names or internal names
  appear in this file.
- Hardware: the record excerpt quoted here does not name the GPUs, so none is claimed.