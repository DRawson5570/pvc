# Compiler warnings, upstream vs this series

[build.sh](build.sh) built `llama-server` and `test-backend-ops` six times from clean directories on one host
(g++ 13 for C/C++, CUDA 11.8 with g++ 11 as the CUDA host compiler, archs `52;86`):

| Build | Source | `warning:` lines |
|---|---|---:|
| CPU-only | upstream llama.cpp `cc83d7b4` | 0 ([up-cpu.log](up-cpu.log)) |
| CPU-only | `cc83d7b4` + the 18 patches (tree `8093f671`, the release build) | 0 ([final-cpu.log](final-cpu.log)) |
| CUDA | upstream llama.cpp `cc83d7b4` | 1 ([up-cuda.log](up-cuda.log)) |
| CUDA | `cc83d7b4` + the 18 patches (tree `8093f671`, the release build) | 1 ([final-cuda.log](final-cuda.log)) |
| CPU-only | the final patches (tree `a4f37fc3`, after the post-review fixes) | 0 ([../post-review/builds/cpu.log](../post-review/builds/cpu.log)) |
| CUDA | the final patches (tree `a4f37fc3`) | 1, the same warning ([../post-review/builds/cuda.log](../post-review/builds/cuda.log)) |

The one CUDA warning is the same in both builds: `-Wstringop-overflow` in `std::vector::insert`, inlined into upstream's `ggml_cuda_try_fuse` (`ggml/src/ggml-cuda/ggml-cuda.cu`).
The series adds no warning. Other compilers and flags were not tried.
