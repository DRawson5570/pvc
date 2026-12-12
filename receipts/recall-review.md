# Five-fact recall review · December 12, 2026

We checked 23 completed first replies against the five requested facts. The [original scorer](speed/s_run_release.py#L241-L262) missed two correct codes in each of six replies. It looked for the lowercase words `ferry` and `courier`. Four replies used uppercase labels and two numbered their answers. All six gave the ferry code `K64DD7E78` and the courier seal `M7P2Q9` in the requested order.

The published tables use the reviewed scores. The links below open the original replies, including the unmodified machine scores. Look under `phases` → `A1` (plain) or `B1` (PVC) → `cold` → `response`.

| RTX 3080 run | Path | Reviewed | Original scorer | Label format |
|---|---|---:|---:|---|
| [Release, 100k](speed/runs/final/100k/A/result.json) | Plain | **5/5** | 3/5 | Uppercase |
| [Release, 100k](speed/runs/final/100k/B/result.json) | PVC | **5/5** | 3/5 | Uppercase |
| [Release, 200k, `-ub 128`](speed/runs/final-pvc200k-ub128/200k/B/result.json) | PVC | **4/5** | 2/5 | Uppercase |
| [Development, 50k](dev-build/s/rtx3080/results_vram/50k/A/result.json) | Plain | **5/5** | 3/5 | Uppercase |
| [Development, 200k, `-ub 512`](dev-build/s/rtx3080/results_vram/200k/B/result.json) | PVC | **4/5** | 2/5 | Numbered |
| [Development, 200k, `-ub 128`](dev-build/s/rtx3080/results_vram_ub128/200k/B/result.json) | PVC | **5/5** | 3/5 | Numbered |

The two 4/5 replies each missed entry 14639. The expected answer was “workers in the repair bay updated return notices.” The release reply described the south dock. The development reply repeated the front desk entry. The other 17 scores stood as recorded.

Compare the [50k](speed/harness/diagnostic-50k/fixture.json), [100k](speed/harness/diagnostic-100k/fixture.json) and [200k](speed/harness/diagnostic-200k/fixture.json) answer keys. The [release](speed/README.md) and [development](dev-build/README.md) runs used different model files and builds. The [stitching test](stitching/README.md) used separate questions.
