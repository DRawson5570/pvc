# Receipt: 300,000 tokens on four Tesla M40s, with and without PVC

The **development build** of the same engine, not a build of this repository's 18 patches (see [BUILDS.md](../BUILDS.md) and [dev-build](../dev-build/README.md)), four Tesla M40 24 GB cards, `--tensor-split 1,1,1,1`, `-fa on`, the earlier Q4_K_M file (sha256 `8f8e4bd9b97bbfa6eba2c3535ecbccb281ccc8687a80c0cd82e24ed402eb73c5`, see [official-model/earlier-file](../official-model/earlier-file/gguf-metadata.txt)), temperature 0, seed 42, one fixed 300,000-token prompt, 384 tokens of answer. Measured 2026-12-09.

| | Plain path (native context 301,056) | PVC (live window 4,096) |
|---|---:|---:|
| Decode, tokens/s (server's own `eval time` line) | **4.58** | **17.33** |
| First read of the 300,000-token prompt | 6,505.7 s | 6,501.0 s |

Server log lines, quoted:

- plain: `eval time =   83696.15 ms /   384 tokens (  218.53 ms per token,     4.58 tokens per second)`
- PVC: `eval time =   22095.66 ms /   384 tokens (   57.69 ms per token,    17.33 tokens per second)`

Recall on this prompt's five planted facts was 4/5 plain and 3/5 with PVC; both paths missed the same entry, and a hosted copy of the model missed that entry too. This receipt is for speed.
