#!/usr/bin/env bash
# B5 receipts: build the 18-patch tree (review-base) and three one-patch-reverted variants
# (0009 4ee00fc, 0010 6b39a16, 0011 bad7c1c) from ONE build dir, same flags; copy each lib set out.
set -euo pipefail
W=$HOME/pvc-b5-20261209
export PATH=/usr/local/cuda-11.8/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64 CC=gcc-11 CXX=g++-11 CUDAHOSTCXX=g++-11
cd $W/src
date -Is
git reset -q --hard main
echo "base commit $(git rev-parse HEAD) tree $(git rev-parse HEAD^{tree})"
cmake -S . -B $W/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DCMAKE_CUDA_HOST_COMPILER=g++-11 -DGGML_NATIVE=ON \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF > $W/cmake.log 2>&1
grep -E "CUDA_ARCHITECTURES|CMAKE_CUDA_HOST_COMPILER|GGML_NATIVE|CMAKE_BUILD_TYPE" $W/build/CMakeCache.txt
snap() {  # $1 = name
  nice -n 19 make -C $W/build -j 16 ggml > $W/make-$1.log 2>&1
  mkdir -p $W/libs/$1; cp -a $W/build/bin/*.so* $W/libs/$1/
  echo "$1 tree $(git write-tree) libggml-cuda sha256 $(sha256sum $W/libs/$1/libggml-cuda.so.0.* | cut -c1-64)"
  date -Is
}
snap full
for pc in 0009:4ee00fc 0010:6b39a16 0011:bad7c1c; do
  p=${pc%%:*}; c=${pc##*:}
  git revert --no-commit $c
  git diff --cached --stat | tail -1
  snap no$p
  git reset -q --hard main
done
snap full-again
cmp $W/libs/full/libggml-cuda.so.0.* $W/libs/full-again/libggml-cuda.so.0.* && echo "full rebuild byte-identical"
echo BUILD DONE
