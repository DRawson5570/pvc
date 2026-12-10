# Docker build

`docker build` of this repository's `Dockerfile` with the 18 published patches. The image uses the CUDA 12.0.1 devel
image and targets sm_52 and sm_86. The command is in [build-chain.sh](build-chain.sh) (the `docker build` line) and the
log in [docker.log](docker.log).

- The patches applied inside the build (`Prepared llama.cpp at cc83d7b4... with 18 PVC patches.`).
- The build finished with exit 0.
- The `nm` check found `llama_pvc_capture_chunk`.
- Image: `sha256:d5474a6a82881e5484b7b6e6883428c93a3ec6685adcfb72a8c0c4cb6b477988`.

The image builds. It was not run on a GPU, because no host with the NVIDIA Container Toolkit was available.

The image was built from the patches before the post-review fixes (see `../post-review/`). Those fixes change only
`/pvc` request handling and one log path; their CUDA build was compiled outside Docker.
