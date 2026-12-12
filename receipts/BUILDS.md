# Which binary ran each measurement

## December 11 compile update

Applying 0001–0023 to the same pin gives tree `ab7f2b87af392ab25e7fbeba4bf2b3f55c54e70a`.
See [compile-speed](compile-speed/README.md) for CPU binary hashes, CUDA compilation checks
and the separate development GPU measurements. References to the final patches below
describe the earlier 18-patch review.

## The original post-review patches

The post-review version of `tools/materialize.sh` applied the 18 patches in `patches/` to llama.cpp `cc83d7b4824f73cfdda4dfbb47ee39804f71b328`.
The result is commit `a389fe44` with tree `a4f37fc3f12c4a20193269b70d2ade953736dbb6`
([post-review/builds/materialize.log](post-review/builds/materialize.log)). Anyone who runs `materialize.sh` on these
patches gets the same tree id.

`post-review/` used the final patches, built CPU-only:

| Binary | sha256 |
|---|---|
| CPU-only `llama-server` | `51e54ebcff295edd2be2fc5d60d7ff7c61a08b3f25cb53afaa8afcd91210b54d` |
| CPU-only `libllama.so.0.3.0` | `0d82fe1f46b0d7bccad81474e69686719d847210c73ba6e183bc4066979cd2bf` |
| CPU-only `libllama-server-impl.so` | `9798ec90f752d80abda6228897696cd2ead5ed6dfbe4fa24c6f7431379e97062` |

Its CUDA build was compiled, not run (`post-review/builds/cuda.log`, 1 warning). The upstream CPU-only build it was
compared with: `llama-server` `90c076b2...`, `libllama.so.0.3.0` `8b87e16c...`, `libllama-server-impl.so`
`ee4c1edf...` (full hashes in `post-review/run.log`).

## The release build before the post-review check

Every other model run used the build below. Its tree, `8093f671`, differs from the final one only in these places:
- the four `/pvc` and end-of-turn capture fixes in `tools/server/server-context.cpp`;
- the removed `llama_pvc_alloc` export in `include/llama.h` and `src/llama-context.cpp`.

See [post-review/](post-review/README.md).

The model runs in `functional/`, `cpu/`, `speed/`, `official-model/example-final.log`, `oom/`,
`pvc_off_equivalence/` and `pvc-tests/release-build/` used that build:

- `tools/materialize.sh` on the patches as they stood then gave commit `7102770a` with tree
  `8093f6713d18e13c55709bcdb76e606ececa7a35` ([functional/materialize.log](functional/materialize.log)).
- It was built on one host with CUDA 11.8 and `gcc-13`/`g++-13`, with `g++-11` as the CUDA host compiler, for archs
  `52;86`. Script: `warnings/build.sh`; logs: `warnings/final-cuda.log` and `warnings/final-cpu.log`.

| Binary | sha256 |
|---|---|
| CUDA `llama-server` | `99d3b77ea2bdcf1b6424404d2748fcb5e21f9ed3cb9f47dbdd7e45f55a5d19c1` |
| CUDA `libllama.so.0.3.0` | `431d66ba59155ac0778a87874661d6201b48cea248fdaf6261a15e55e15da98a` |
| CUDA `libllama-server-impl.so` | `4a2b76e81fc0ea3932f362d9ed8bf7a536cfc2a4d9a047c1007eaf3c090e0738` |
| CUDA `libggml-cuda.so.0.22.0` | `2abd0bcf148e296742b54d57dfe2aef2e32c1d409314f5b7b0374332f0d2d47e` |
| CUDA `test-backend-ops` | `722e8bf2b487ee342c351dee2ed2c633f55b81f4d20e3233ac4e35c00a38368e` |
| CPU-only `llama-server` | `2ff3b502773913f527d1f911f24b853c8c9b397660a7e165f7d9e702c6dc5f1d` |
| CPU-only `libllama.so.0.3.0` | `0d3a9e79893a7ec6726225d4465b7241e8eb222a4bb559f0deb981636d498666` |
| CPU-only `libllama-server-impl.so` | `502d67ecf3dcae590e784162137059effa14e93326c2ddb213ca23dddb2cffe2` |

The full hash list for the M40 runs is at the top of `functional/run.log`. The RTX 3080 runs used the same CUDA files,
copied to that host along with the CUDA 11.8 runtime libraries. Each RTX 3080 receipt records the hashes it ran with.

Upstream llama.cpp at the pin, built the same way, for `pvc_off_equivalence/` and `warnings/`:

| Binary | sha256 |
|---|---|
| `llama-server` | `b16d86a606a91afe2605449177d18f1c320b16e4478c780ce855b6d03f858f31` |
| `libllama.so.0.3.0` | `39a7ca0b578fca47426ece6b5ba7fc9c77ecc8247c03162f29cca992f63a7041` |
| `libllama-server-impl.so` | `90e61d81c897ecb43647bbbb65114b8cd16671562c160e6fa72d8aec12dd853d` |

## The stranger's pass build

`stranger-pass/` was built from a fresh clone of this repository by following the README (one build, run on the Tesla M40
and copied to the RTX 3080; `llama-server` `a24595ce...`). Its library hashes are in its
log. They differ from the build above for two reasons: the binaries embed the source directory's path (in assert
messages), and nvcc output is not byte-reproducible on that host.

## Other builds

- **`op-identity/`:** the 18 patches before both review rounds (tree `87b37dde`), built for sm_52. Each stock arm
  reverts one patch. Every receipt records the sha256 of the library it loaded.
  - The kernel code those tests exercise is unchanged in the final tree.
  - The review rounds changed only a debug trace in `fattn.cu`, a build guard in `common.cuh`, a comment in
    `mmvdq.cu`, and a named constant replacing the literal 2051 in the 0011 top-k code (same value).
- **`official-model/` (except `example-final.log`):** the series as it stood after the first review (tree `493dd939`,
  `llama-server` `f8405c20...`).
- **`dev-build/`:** the development build of the engine, not this series. Its hashes are in that folder.
- **`m40-v3/`, `m40-v4/`, `argsort/`:** op-level timings recorded during development with the same kernel code.
