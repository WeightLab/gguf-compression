#!/bin/bash
# PREDICTIONS BO1-BO4. x3 as the default; OLMoE layer ladder with the store allocator of section 72.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-n]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen69; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; BB=$LC/llama-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
dcnt() { grep X3_DECODE_CHECK $1 | awk '{w+=$(NF-3); x+=$(NF-1)} END {print "decode_x3", w, "weights,", x, "wrong"}'; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), x3 tensors $(grep -c X3_SIZE $O/tok_$l.err), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 128 -d 0,4096 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(date -u +%T), $(grep -m1 'live store' $O/bench_$l.err | cut -d: -f2), $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d d%d %.2f+-%.2f;' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts'], j['stddev_ts']), end=' ')
" 2>/dev/null)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  for r in 1 2; do tok q15_default_r$r "$L LLAMA_IDX8_X3_SIZE=1" q15-idx8.gguf; tok q15_x3off_r$r "$L LLAMA_IDX8_X3=0 LLAMA_IDX8_X3_SIZE=1" q15-idx8.gguf; done
  env $L LLAMA_IDX8_CHECK=1 $P -m olmoe-idx8.gguf -f C1p.txt -np 8 -n 1 -ngl 2 > $O/chk_olmoe.out 2> $O/chk_olmoe.err; echo "check x3 olmoe -ngl 2: exit $?, $(cnt $O/chk_olmoe.err); $(dcnt $O/chk_olmoe.err)"
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for n in 5 6; do bench olmoe_plain_ngl$n "" olmoe-bf16.gguf -ngl $n; done
  for n in 6 7 8 9 10 11; do bench olmoe_x3_ngl$n "$L" olmoe-idx8.gguf -ngl $n; bench olmoe_idx8_ngl$n "$L LLAMA_IDX8_X3=0" olmoe-idx8.gguf -ngl $n; done
  kill $M
  echo BO_DONE
} 2>&1 | tee -a $O/run_bo.log
