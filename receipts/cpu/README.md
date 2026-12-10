# CPU-only build and the restart example on CPU (release build)

Build without any CUDA option, `-DGGML_NATIVE=ON`, g++ 13 ([build.log](build.log); binaries in `../BUILDS.md`).
Run on a Xeon E5-2680 v2 (AVX, no AVX2), `-c 4096 -np 1 -t 20`, `LLAMA_PVC_PREALLOC_CELLS=8192`
(script and log: `../functional/run.sh`, `../functional/run.log`).

- `restart/`: after a restart the server loaded the page (69 cells) and answered `LILAC-20820`; page files 0600.
- Control, same build, one server, no restart ([control.py](control.py)): with the session id and without one, the two
  replies are the same as in the restart run (`../functional/run.log`, section "CPU control").

Speed on CPU was not measured.
