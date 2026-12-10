# Comment rewrite: proof that only comments changed

On 2026-12-09 the code comments added by the series were rewritten so a reader outside
the lab can follow them: internal bug and issue numbers, host names, people's names,
private tool names, dates and incident stories were removed or replaced with the plain
reason. Code was not touched, with one deliberate exception (below).

## Method

1. Old series: the 18 commits as they were before the rewrite. New series: the 18
   commits in `patches/`.
2. For each patch k, both trees (pin + patches 1..k) were extracted with `git archive`.
3. In the new tree, the one deliberate code change was reverted textually (see below).
4. Every file that differs between the two trees was passed to `cmtcheck.py` (in this
   folder). It removes `//` and `/* */` comments, keeps string, character and raw string
   literals byte for byte, normalizes whitespace elsewhere and compares the token lists.
   Preprocessor lines are compared like code.
5. The script also counts changed files that are not C, C++ or CUDA source. A comment
   change in any other file type would show there.

Result per patch: [per-patch-compare.txt](per-patch-compare.txt). Every changed file is
`SAME` in all 18 patches (with the one deliberate change reverted, column `short-rows-default-flip-reverted`),
and no file other than C, C++ or CUDA source changed.

This proof covers the comment rewrite only. After it, an independent review led to deliberate code changes
(PVC off equals upstream, private files, removal of debug code, warnings); those are listed in
[../THIRD_REVIEW_RESPONSE.md](../THIRD_REVIEW_RESPONSE.md).

## The one code change

Patch 0012 now reads `GGML_CUDA_MMVF_SHORT_ROWS` as opt-in, like the other Tesla M40
switches:

```
-        static const bool short_rows_enabled = getenv("GGML_CUDA_MMVF_SHORT_ROWS") == nullptr ||
+        static const bool short_rows_enabled = getenv("GGML_CUDA_MMVF_SHORT_ROWS") != nullptr &&
                                                atoi(getenv("GGML_CUDA_MMVF_SHORT_ROWS")) != 0;
```

The kernel now runs only with `GGML_CUDA_MMVF_SHORT_ROWS=1`. This line is the only code
token that differs between the old and new series, in 0012 and every later patch.
The commit messages of 0012 and 0017 were updated to match.
