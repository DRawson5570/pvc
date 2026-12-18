# PVC Turbo

PVC saves a conversation’s attention state. Turbo changes how the inference engine schedules computation and moves data. They share a repository so a user can select a build and check the evidence for that model.

The first experimental profile targets **DeepSeek V4.1 Flash 1214 on four 24 GB Tesla M40s**. It spreads selected matrix operations across all four GPUs, keeps frequently used experts in spare VRAM and starts Engram table reads while the draft model is running.

[Build DeepSeek with PVC, Turbo or both](deepseek/README.md) · [Check the measurements](../receipts/deepseek41/README.md)

| Workload | Where to start |
|---|---|
| DeepSeek sessions and reusable chat prefixes | [DeepSeek, mode `pvc`](deepseek/README.md#build) |
| DeepSeek acceleration without the page store | [DeepSeek, mode `turbo`](deepseek/README.md#build) |
| DeepSeek acceleration and persistent sessions | [DeepSeek, mode `both`](deepseek/README.md#build) |
| Four-stage DeepSeek prompt processing with PVC | [DeepSeek, mode `pipeline`](deepseek/PIPELINE.md) |
| Qwen4 or GPT-OSS | [Main PVC build](../README.md#build) |

The four-GPU profile contains kernels with fixed shapes and hardware assumptions. Other models need their own validation. The main patch series and its existing M40 switches remain independent.

See the [engine map](../docs/ENGINES.md) for platform differences, library inspection and the steps for moving an optimization between builds.
