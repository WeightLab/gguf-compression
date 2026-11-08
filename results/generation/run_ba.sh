#!/bin/bash
# PREDICTIONS BA1-BA3. Fused MoE product (fused_moe_idx8_v3g16) on granite-3.1-1b-a400m; mutant (ids ignored) must fail the check; dense unchanged on Qwen2.5-1.5B.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen54; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; G=$W/granite-bf16.gguf; GI=$W/granite-idx8.gguf
gpucheck() { local l=$1 m=$2; shift 2; env $L LLAMA_IDX8_CHECK=1 "$@" $P -m $m -f C1p.txt -np 8 -n 1 > $O/check_$l.out 2> $O/check_$l.err; local rc=$?
  echo "gpu check $l: exit $rc, $(grep -c IDX8_CHECK $O/check_$l.err) tensors, $(grep IDX8_CHECK $O/check_$l.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}'), exps $(grep IDX8_CHECK $O/check_$l.err | grep -c _exps)"; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), prompt $(grep -E 'round [0-9]+ prompt' $O/tok_$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')$(grep -m1 -oE '[0-9]+ layer decodes, [0-9]+ bytes decoded, [0-9]+ fused products' $O/tok_$l.err)"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 128 -d 0,4096 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d d%d %.2f t/s;' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts']), end=' ')
" 2>/dev/null)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  # mutant first: the MoE kernel ignores ids (every slot gets expert 0); the check must report wrong weights
  cp $K $O/k.orig; sed -i 's/b_first += (i64)ids\[y\] \* b_count;/b_first += 0 * (i64)ids[y] * b_count;/' $K; grep -c 'b_first += 0 \*' $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; echo "build mutant exit $?"; mkdir -p $A/moe_mut; cp -a $LC/libggml-cuda.so* $A/moe_mut/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  gpucheck granite_mut $GI env LD_LIBRARY_PATH=$A/moe_mut:$LD_LIBRARY_PATH
  gpucheck granite $GI
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do tok granite_plain_r$r X=1 $G; tok granite_coded_r$r "$L" $GI; tok granite_nomoe_r$r "$L LLAMA_IDX8_MOE=0" $GI; done
  for r in 1 2; do bench granite_plain_r$r X=1 $G; bench granite_coded_r$r "$L" $GI; done
  for r in 1 2; do tok q15_coded_r$r "$L" $W/q15-idx8.gguf -n 128; done
  kill $M
  a=(-f C1p.txt -c 512 -b 1 -ub 1 --chunks 1 -ngl 99)
  $PP -m $G "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base.log 2>&1; echo "kld base exit $?"
  env $L $PP -m $GI "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_coded.log 2>&1; echo "kld coded against plain, exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_coded.log | tr -s ' ' | tr '\n' ' ')"
  env $L LLAMA_IDX8_MOE=0 $PP -m $GI "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_nomoe.log 2>&1; echo "kld coded without MoE kernel against plain, exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_nomoe.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld
  echo BA_DONE
} 2>&1 | tee -a $O/run_ba.log
