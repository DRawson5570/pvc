#!/usr/bin/env bash
cd /data/models/qwen4-35b-a3b-ggmlorg
{ date -Is
for i in 1 2 3; do f=Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf
  curl -sS -L --retry 5 -C - -o $f "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/$f"; echo "$f curl exit $?"; done
sha256sum Qwen4-35B-A3B-Q4_K_M-*.gguf > SHA256SUMS.local; cat SHA256SUMS.local; date -Is; echo DLDONE; } > dl.log 2>&1
