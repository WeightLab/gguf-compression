#!/bin/bash
# PREDICTIONS BE1-BE3. OLMoE with layers in host memory: mapped file, no mmap (pinned host memory), GGML_CUDA_NO_PINNED=1; coded live with more GPU layers.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[abcd]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen59; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; BB=$LC/llama-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; NP="GGML_CUDA_NO_PINNED=1"; OB=$W/olmoe-bf16.gguf; OI=$W/olmoe-idx8.gguf
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 128 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(date -u +%T), $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d %.2f±%.2f t/s;' % (j['n_prompt'], j['n_gen'], j['avg_ts'], j['stddev_ts']), end=' ')
" 2>/dev/null)"; }
bufs() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m -f C1p.txt -np 8 -n 1 "$@" > $O/bufs_$l.out 2> $O/bufs_$l.err; echo "buffers $l: exit $?, $(grep -oE '[A-Za-z_0-9]+ model buffer size = +[0-9.]+ MiB' $O/bufs_$l.err | sed 's/ model buffer size = */ /' | tr '\n' ';')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(free -g | awk '/Mem/{print $2 " GiB host"}')"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-bench -j4 > $O/build.log 2>&1; echo "build exit $?"
  echo "== where the host tensors live"
  bufs plain_mmap X=1 $OB -ngl 0
  bufs plain_nommap X=1 $OB -ngl 0 --no-mmap
  bufs plain_nommap_nopin "$NP" $OB -ngl 0 --no-mmap
  bufs coded0 X=1 $OI -ngl 0
  bufs coded0_nopin "$NP" $OI -ngl 0
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  echo "== experts in host memory, 2 rounds"
  for r in 1 2; do
    bench plain_mmap_r$r X=1 $OB -ot exps=CPU
    bench plain_nommap_r$r X=1 $OB -ot exps=CPU -mmp 0
    bench plain_nommap_nopin_r$r "$NP" $OB -ot exps=CPU -mmp 0
    bench coded0_r$r X=1 $OI -ot exps=CPU
    bench coded0_nopin_r$r "$NP" $OI -ot exps=CPU
  done
  echo "== layers on the GPU"
  bench plain_ngl5 X=1 $OB -ngl 5
  bench plain_ngl5_nommap_nopin "$NP" $OB -ngl 5 -mmp 0
  for n in 5 6 7; do bench coded_live_ngl${n}_nopin "$L $NP" $OI -ngl $n; done
  bench coded_live_ngl6 "$L" $OI -ngl 6
  kill $M
  echo BE_DONE
} 2>&1 | tee -a $O/run_be.log
