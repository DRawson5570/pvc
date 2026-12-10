#!/usr/bin/env bash
# B5 op-level receipts on the Tesla M40 (host). Usage: run.sh <patch> [...]   (patches: 0003 0009 ... 0017)
set -uo pipefail
W=$HOME/pvc-b5-20261209
CUDA=/usr/local/cuda-11.8
R=$W/receipts
mkdir -p $R $W/runs
treeof() { grep -E "^$1 tree" $W/build.log | head -1 | awk '{print $3}'; }
wait_gpu() {  # never share the card below 2 GB free
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    [ $((total - used)) -ge 2048 ] && return 0
    echo "$(date -Is) waiting: only $((total - used)) MiB free" >&2; sleep 30
  done
}
# arm TAG NAME LIBSET "ENV..." CMD ARGS...
arm() {
  local tag=$1 name=$2 lib=$3 envs=$4; shift 4
  local d=$W/runs/$tag; mkdir -p $d
  local LLP=$W/libs/$lib:$CUDA/lib64
  wait_gpu
  env LD_LIBRARY_PATH=$LLP LD_DEBUG=libs $envs "$@" > $d/$name.txt 2> $d/$name.err
  local rc=$?
  local loaded; loaded=$(grep -oE "calling init: \S*libggml-cuda\.so\S*" $d/$name.err | head -1 | awk '{print $3}')
  {
    echo "arm $name: env [${envs:-none}]  lib set: $lib (source tree $(treeof $lib))  exit $rc"
    echo "    loaded: $loaded  sha256 $(sha256sum "$(readlink -f "$loaded")" | cut -c1-64)"
    echo "    command: LD_LIBRARY_PATH=$LLP ${envs:+$envs }$*"
  } >> $d/arms.txt
  wait_gpu
  env LD_LIBRARY_PATH=$LLP REPS=1 $envs $CUDA/bin/nvprof --print-gpu-trace --csv --log-file $d/$name.nvprof.csv "$@" > $d/$name.nvprof.txt 2>/dev/null
  local n; n=$(grep -cE '\b\w+=[0-9a-f]{16}\b' $d/$name.txt)
  python3 $W/b5kern.py $d/$name.nvprof.csv $n > $d/$name.kern.txt
  # the nvprof run must give the same hashes as the plain run
  echo "    nvprof run (REPS=1) vs plain run: $(python3 $W/b5cmp.py plain=$d/$name.txt nvprof=$d/$name.nvprof.txt | tail -1)" >> $d/arms.txt
}
# receipt TAG FILE "TITLE" "CLAIM" ARM...   (first arm = reference)
receipt() {
  local tag=$1 file=$2 title=$3 claim=$4; shift 4
  local d=$W/runs/$tag out=$R/$file
  {
    echo "# B5 receipt: $title"
    echo "# date: $(date -Is)  host: $(hostname)  GPU: $(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader)"
    echo "# CUDA: $($CUDA/bin/nvcc --version | tail -2 | head -1)"
    echo "claim: $claim"
    echo
    echo "## binaries and arms"
    echo "series: review-base 66cfbcd (tree 87b37dde8c699828458af1c2d1b510927a3c10bc) = the 18 release patches on upstream cc83d7b4"
    echo "build: cmake -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DCMAKE_CUDA_HOST_COMPILER=g++-11 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release; make -j16 ggml (see build.log)"
    grep -E "^(full|no00[0-9]+|full-again) tree" $W/build.log | sed 's/^/  lib set /'
    echo "harness source sha256:"
    for h in "${HARNESS[@]}"; do echo "  $(sha256sum $W/harness/$h | cut -c1-64)  harness/$h"; done
    echo
    cat $d/arms.txt
    echo
    echo "## kernels that ran (nvprof --print-gpu-trace, one REPS=1 run per arm; per case when segments = case lines)"
    for a in "$@"; do echo "### arm $a"; cat $d/$a.kern.txt; done
    if [ -n "${EXTRA:-}" ]; then echo; echo "## extra"; eval "$EXTRA"; fi
    echo
    echo "## per-case output hashes"
    local args=(); for a in "$@"; do args+=("$a=$d/$a.txt"); done
    python3 $W/b5cmp.py "${args[@]}"
  } > $out
  echo "$file: $(tail -1 $out)"
}

for P in "$@"; do
case $P in
0009)
  T=p0009; rm -rf $W/runs/$T; HARNESS=(getrows_hash.cpp)
  arm $T stock no0009 "" $W/bin/getrows_hash
  arm $T patched full "" $W/bin/getrows_hash
  receipt $T 0009-getrows.txt "patch 0009 (CUDA: one thread per row for single-column float gathers), no switch" \
    "byte-equal to stock; stock = the same tree with only 0009 reverted" stock patched ;;
0010)
  T=p0010; rm -rf $W/runs/$T; HARNESS=(fattn_tile_hash.cpp)
  arm $T stock no0010 "GGML_FATTN_TRACE=1" $W/bin/fattn_tile_hash
  arm $T patched full "GGML_FATTN_TRACE=1" $W/bin/fattn_tile_hash
  EXTRA='for a in stock patched; do echo "### fattn-trace (GGML_FATTN_TRACE=1, kernel selection) arm $a"; grep -h "fattn-trace" $W/runs/p0010/$a.err; done; echo "### timing (us per op) stock vs patched"; paste <(grep -oE "case=[0-9]+ kv=[0-9]+ heads=[0-9/]+ mask=[a-z0-9-]+|us=[0-9.]+" $W/runs/p0010/stock.txt | paste - -) <(grep -oE "us=[0-9.]+" $W/runs/p0010/patched.txt)' \
  receipt $T 0010-fattn-tile-masked.txt "patch 0010 (CUDA: skip fully masked tiles in the tile flash-attention kernel), no switch" \
    "bit-identical to stock; stock = the same tree with only 0010 reverted" stock patched ;;
0011)
  T=p0011; rm -rf $W/runs/$T; HARNESS=(topk_hash.cpp)
  arm $T stock no0011 "" $W/bin/topk_hash
  arm $T patched full "" $W/bin/topk_hash
  receipt $T 0011-topk.txt "patch 0011 (CUDA: grouped stable top-k for long rows), no switch" \
    "ranked ids equal to stock; stock = the same tree with only 0011 reverted" stock patched ;;
0012)
  T=p0012; rm -rf $W/runs/$T; HARNESS=(mmvf_exact.cpp)
  arm $T off full "" $W/bin/mmvf_exact
  arm $T on full "GGML_CUDA_MMVF_SHORT_ROWS=1" $W/bin/mmvf_exact
  receipt $T 0012-mmvf-short-rows.txt "patch 0012 (CUDA: warp-per-row float mat-vec for short rows), GGML_CUDA_MMVF_SHORT_ROWS=1 vs unset" \
    "bit-identical over 149 shapes" off on ;;
0013)
  T=p0013; rm -rf $W/runs/$T; HARNESS=(mmvq_exact.cpp)
  arm $T off full "" $W/bin/mmvq_exact
  for n in 2 4 8; do arm $T k$n full "GGML_CUDA_MMVQ_SMALLK_ITERS=$n" $W/bin/mmvq_exact; done
  receipt $T 0013-mmvq-smallk.txt "patch 0013 (CUDA: small-K multi-row quantized mat-vec), GGML_CUDA_MMVQ_SMALLK_ITERS=2/4/8 vs unset, 13 Q8_0 shapes" \
    "bit-identical (13 Q8_0 shapes incl. MUL_MAT_ID 8-of-256, N=2/4/8)" off k2 k4 k8
  T=p0013b; rm -rf $W/runs/$T; HARNESS=(mmvq_exact2.cpp)
  arm $T off full "" $W/bin/mmvq_exact2
  for n in 2 4 8; do arm $T k$n full "GGML_CUDA_MMVQ_SMALLK_ITERS=$n" $W/bin/mmvq_exact2; done
  receipt $T 0013-mmvq-smallk-20shapes.txt "patch 0013 (CUDA: small-K multi-row quantized mat-vec), GGML_CUDA_MMVQ_SMALLK_ITERS=2/4/8 vs unset, 20 Q8_0 shapes (superset)" \
    "bit-identical" off k2 k4 k8 ;;
0014)
  T=p0014; rm -rf $W/runs/$T; HARNESS=(mmvq_exact2.cpp)
  arm $T off full "" $W/bin/mmvq_exact2
  arm $T fuse full "GGML_CUDA_MMVQ_FUSE_OLD=1" $W/bin/mmvq_exact2
  arm $T k2 full "GGML_CUDA_MMVQ_SMALLK_ITERS=2" $W/bin/mmvq_exact2
  arm $T k2fuse full "GGML_CUDA_MMVQ_SMALLK_ITERS=2 GGML_CUDA_MMVQ_FUSE_OLD=1" $W/bin/mmvq_exact2
  receipt $T 0014-mmvq-fuse-old.txt "patch 0014 (CUDA: fused gate/up mat-vec on pre-Pascal GPUs), GGML_CUDA_MMVQ_FUSE_OLD=1 vs unset (alone and with SMALLK_ITERS=2)" \
    "bit-identical (20 Q8_0 shapes including MUL_MAT_ID)" off fuse k2 k2fuse ;;
0015)
  T=p0015; rm -rf $W/runs/$T; HARNESS=(mmvf_split_exact.cpp)
  arm $T default full "" $W/bin/mmvf_split_exact
  arm $T sr full "GGML_CUDA_MMVF_SHORT_ROWS=1" $W/bin/mmvf_split_exact
  arm $T srilp full "GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1" $W/bin/mmvf_split_exact
  arm $T mr2 full "GGML_CUDA_MMVF_MULTI_ROW=2" $W/bin/mmvf_split_exact
  arm $T mr2all full "GGML_CUDA_MMVF_MULTI_ROW=2 GGML_CUDA_MMVF_MULTI_ROW_MIN=0" $W/bin/mmvf_split_exact
  arm $T profile full "GGML_CUDA_MMVQ_SMALLK_ITERS=2 GGML_CUDA_MMVQ_FUSE_OLD=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1 GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1 GGML_CUDA_MMVF_MULTI_ROW=2" $W/bin/mmvf_split_exact
  EXTRA='for a in default sr srilp mr2 mr2all profile; do echo "arm $a: fused == split within the run (MATCH lines): $(grep -c " MATCH " $W/runs/p0015/$a.txt) of $(grep -cE "fused=[0-9a-f]{16}" $W/runs/p0015/$a.txt); last line: $(tail -1 $W/runs/p0015/$a.txt)"; done' \
  receipt $T 0015-fuse-split-mmvf.txt "patch 0015 (LLAMA_QWEN4_FUSE_SPLIT), op level: one mat-vec over the whole weight + row views vs two mat-vecs over row views" \
    "same result bytes (each row gets its own block; block size depends only on the row length)" default sr srilp mr2 mr2all profile
  T=p0015b; rm -rf $W/runs/$T; HARNESS=(hc_exact.cpp)
  arm $T split full "" $W/bin/hc_exact 0
  arm $T whole full "" $W/bin/hc_exact 1
  arm $T split_hc full "GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1" $W/bin/hc_exact 0
  arm $T whole_hc full "GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1" $W/bin/hc_exact 1
  receipt $T 0015-fuse-split-hc-graph.txt "patch 0015 (LLAMA_QWEN4_FUSE_SPLIT), graph level: two Qwen4 hyper-connection layers with [down|inject] as two row-view weights (hc_exact 0) vs one whole weight sliced (hc_exact 1)" \
    "same result bytes" split whole split_hc whole_hc ;;
0016)
  T=p0016; rm -rf $W/runs/$T; HARNESS=(hc_exact.cpp)
  for w in 0 1; do
    arm $T off_w$w full "" $W/bin/hc_exact $w
    arm $T hc_w$w full "GGML_CUDA_FUSE_HC=1" $W/bin/hc_exact $w
    arm $T both_w$w full "GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1" $W/bin/hc_exact $w
  done
  receipt $T 0016-fuse-hc.txt "patch 0016 (CUDA: fused hyper-connection kernels), GGML_CUDA_FUSE_HC=1 (and with FUSE_GATES=1) vs unset, hc_exact (two Qwen4 HC layers, T=1 and T=3), whole=0" \
    "residual and head outputs hash equal with the switches on and off" off_w0 hc_w0 both_w0
  T=p0016w; rm -rf $W/runs/$T; mkdir -p $W/runs/$T; for a in off hc both; do for x in txt err nvprof.csv nvprof.txt kern.txt; do cp $W/runs/p0016/${a}_w1.$x $W/runs/$T/${a}_w1.$x; done; done
  grep -A3 -E "^arm (off|hc|both)_w1:" $W/runs/p0016/arms.txt > $W/runs/$T/arms.txt
  receipt $T 0016-fuse-hc-whole.txt "patch 0016 (CUDA: fused hyper-connection kernels), GGML_CUDA_FUSE_HC=1 (and with FUSE_GATES=1) vs unset, hc_exact whole=1 (FUSE_SPLIT graph form)" \
    "residual and head outputs hash equal with the switches on and off" off_w1 hc_w1 both_w1
  T=p0016g; rm -rf $W/runs/$T; HARNESS=(gdn_exact.cpp)
  arm $T off full "" $W/bin/gdn_exact
  arm $T gates full "GGML_CUDA_FUSE_GATES=1" $W/bin/gdn_exact
  arm $T hc full "GGML_CUDA_FUSE_HC=1" $W/bin/gdn_exact
  arm $T both full "GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GATES=1" $W/bin/gdn_exact
  receipt $T 0016-fuse-gates.txt "patch 0016 (CUDA: fused gate kernels), GGML_CUDA_FUSE_GATES=1 (alone, and with FUSE_HC=1) vs unset, gdn_exact (shared-expert gate tail, GDN gates, q/k L2_NORM pair)" \
    "outputs hash equal with the switches on and off" off gates hc both ;;
0017)
  T=p0017; rm -rf $W/runs/$T; HARNESS=(mmvf_ilp_exact.cpp)
  arm $T base full "" $W/bin/mmvf_ilp_exact
  arm $T sr full "GGML_CUDA_MMVF_SHORT_ROWS=1" $W/bin/mmvf_ilp_exact
  arm $T srilp full "GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1" $W/bin/mmvf_ilp_exact
  arm $T ilp_alone full "GGML_CUDA_MMVF_ILP=1" $W/bin/mmvf_ilp_exact
  arm $T mr2 full "GGML_CUDA_MMVF_MULTI_ROW=2" $W/bin/mmvf_ilp_exact
  arm $T mr3 full "GGML_CUDA_MMVF_MULTI_ROW=3" $W/bin/mmvf_ilp_exact
  arm $T mr4 full "GGML_CUDA_MMVF_MULTI_ROW=4" $W/bin/mmvf_ilp_exact
  arm $T mr2all full "GGML_CUDA_MMVF_MULTI_ROW=2 GGML_CUDA_MMVF_MULTI_ROW_MIN=0" $W/bin/mmvf_ilp_exact
  arm $T mr4all full "GGML_CUDA_MMVF_MULTI_ROW=4 GGML_CUDA_MMVF_MULTI_ROW_MIN=0" $W/bin/mmvf_ilp_exact
  arm $T profile full "GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1 GGML_CUDA_MMVF_MULTI_ROW=2" $W/bin/mmvf_ilp_exact
  arm $T base2 full "" $W/bin/mmvf_ilp_exact
  receipt $T 0017-mmvf-ilp-multirow.txt "patch 0017 (CUDA: ILP and multi-row float mat-vec), GGML_CUDA_MMVF_ILP=1 / GGML_CUDA_MMVF_MULTI_ROW=R vs unset, 17 shapes" \
    "bit-identical (17 shapes x 9 settings)" base sr srilp ilp_alone mr2 mr3 mr4 mr2all mr4all profile base2
  T=p0017b; rm -rf $W/runs/$T; HARNESS=(mmvf_exact.cpp)
  arm $T base full "" $W/bin/mmvf_exact
  arm $T srilp full "GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1" $W/bin/mmvf_exact
  arm $T mr2all full "GGML_CUDA_MMVF_MULTI_ROW=2 GGML_CUDA_MMVF_MULTI_ROW_MIN=0" $W/bin/mmvf_exact
  arm $T profile full "GGML_CUDA_MMVF_SHORT_ROWS=1 GGML_CUDA_MMVF_ILP=1 GGML_CUDA_MMVF_MULTI_ROW=2" $W/bin/mmvf_exact
  receipt $T 0017-mmvf-ilp-multirow-149shapes.txt "patch 0017, extra: the 149-shape float mat-vec set of 0012 under ILP / MULTI_ROW settings" \
    "bit-identical" base srilp mr2all profile ;;
0003)
  T=p0003; rm -rf $W/runs/$T; HARNESS=(mmvdq_diff.cpp); mkdir -p $W/runs/$T/{wcache,stock,mmvdq,ref}
  export WCACHE=$W/runs/$T/wcache
  arm $T stock full "WCACHE=$WCACHE" $W/bin/mmvdq_diff gpu $W/runs/$T/stock
  arm $T mmvdq full "WCACHE=$WCACHE GGML_CUDA_MMVDQ=1" $W/bin/mmvdq_diff gpu $W/runs/$T/mmvdq
  LD_LIBRARY_PATH=$W/libs/full:$CUDA/lib64 WCACHE=$WCACHE $W/bin/mmvdq_diff ref $W/runs/$T/ref > $W/runs/$T/ref.log 2>&1
  # the nvprof (REPS ignored) reruns overwrite stock/ and mmvdq/ with the same bytes; the hash check in arms.txt shows it
  LD_LIBRARY_PATH=$W/libs/full:$CUDA/lib64 $W/bin/mmvdq_diff cmp $W/runs/$T/stock $W/runs/$T/mmvdq $W/runs/$T/ref > $W/runs/$T/cmp.txt 2>&1
  EXTRA='echo "### relative difference, mmvdq vs stock mmvq (host f64 reference for context)"; cat $W/runs/p0003/cmp.txt' \
  receipt $T 0003-mmvdq-difference.txt "patch 0003 (CUDA: float-dequant mat-vec, mmvdq), GGML_CUDA_MMVDQ=1 vs unset: measured difference (not a bit-identity claim)" \
    "results differ from mmvq by about 1e-5 relative" stock mmvdq ;;
esac
done
