#!/usr/bin/env bash
# Post-review fixes, verified on CPU (no GPU available): the four fixes, PVC-off equivalence, README example.
set -uo pipefail
R=~/pvc-release-build-20261209/r6; cd $R
C=$R/cpu/bin; OLD=~/pvc-release-build-20261209/r5/cpu/bin; UP=~/pvc-fix-20261209/up-cpu/bin
M=~/pvc-release-build-20261209/model/Qwen4-35B-A3B-Q4_K_M.gguf; MS=$R/model05/qwen2.5-0.5b-instruct-q8_0.gguf
until grep -q "^exit" cpu.log; do sleep 20; done
mkdir -p out; cd out
serve(){ # serve <bin> <port> <log> [env...] -- starts a PVC server on the 35B file, sets SP
  local bin=$1 port=$2 lg=$3; shift 3
  rm -rf store-$port; install -d -m 700 store-$port
  env LLAMA_PVC_DIR=$PWD/store-$port LLAMA_PVC_PREALLOC_CELLS=8192 "$@" $bin/llama-server -m $M --host 127.0.0.1 --port $port \
      -c 4096 -np 1 -t 20 > $lg 2>&1 &
  SP=$!; for i in $(seq 900); do curl -sf http://127.0.0.1:$port/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done; }
stop(){ kill -TERM $SP; wait $SP; echo "server exit $?"; }
{ date -Is; git -C $R/pvc/src/llama.cpp log -1 --format="source (materialized from the patches) commit %H tree %T"
  sha256sum $C/llama-server $C/libllama.so.0.* $C/libllama-server-impl.so $OLD/llama-server $UP/llama-server $UP/libllama.so.0.* $UP/libllama-server-impl.so | sed "s#$HOME#~#"
  echo "exit line of the CPU build: $(grep '^exit' ../cpu.log); warnings: $(cat ../cpu.warncount)"
  echo "== exported llama_pvc_ symbols"; nm -D $C/libllama.so | grep ' T llama_pvc_' | awk '{print $3}' | tee nm-llama_pvc.txt | wc -l

  echo "== F3: oversized /pvc arguments (this build)"; serve $C 18981 args-server.log
  python3 $R/fixes4.py http://127.0.0.1:18981 args-server.log args.json args | tail -1; stop
  echo "== F2: three page-changing /pvc requests during one reply (this build)"; serve $C 18982 queue-server.log
  python3 $R/fixes4.py http://127.0.0.1:18982 queue-server.log queue.json queue | tail -1; stop
  echo "== F2 control: the same with the previous release build (expected to strand the later requests)"; serve $OLD 18983 queue-old-server.log
  python3 $R/fixes4.py http://127.0.0.1:18983 queue-old-server.log queue-old.json queue | tail -1; stop

  echo "== F1/F4: a throwaway copy of this source where every capture fails (PVC_TEST_FAIL_CAPTURE=1); never shipped"
  rm -rf $R/inj-src; cp -a $R/pvc/src/llama.cpp $R/inj-src; python3 $R/inject_failcap.py $R/inj-src; git -C $R/inj-src diff | sed 's/^/   /'
  ~/pvc-fix-20261209/build.sh $R/inj-src $R/inj-cpu cpu; grep '^exit' $R/inj-cpu.log
  serve $R/inj-cpu/bin 18984 failcap-server.log PVC_TEST_FAIL_CAPTURE=1
  python3 $R/fixes4.py http://127.0.0.1:18984 failcap-server.log failcap.json failcap | tail -1; stop

  echo "== PVC off vs upstream, Qwen2.5-0.5B, CPU"
  for np in auto 1; do a=(); [ $np = 1 ] && a=(-np 1)
    for b in up rel; do d=$UP; [ $b = rel ] && d=$C
      python3 $R/pvc_off_compare.py $d $MS off-$b-np$np.json -c 8192 -t 16 "${a[@]}" > /dev/null
      rm -rf slots-$b-np$np; mkdir slots-$b-np$np
      python3 $R/off_compare2.py $d $MS off2-$b-np$np.json 18985 -- -c 8192 -t 16 "${a[@]}" --slot-save-path $PWD/slots-$b-np$np/ > /dev/null
    done
    python3 $R/compare.py off-up-np$np.json off-rel-np$np.json > off-result-np$np.txt; tail -1 off-result-np$np.txt
  done
  python3 $R/cmp.py off2-up-npauto.json off2-rel-npauto.json off2-up-np1.json off2-rel-np1.json > off2-result.txt; cat off2-result.txt | cut -c1-200

  echo "== README restart example on CPU"; bash $R/example-cpu.sh > example-cpu.log 2>&1; grep -E "^###|rc=|LILAC|PVC loaded|holds|ALL PASS|EXAMPLE DONE" example-cpu.log | cut -c1-200
  date -Is; echo R6DONE; } > run.log 2>&1
