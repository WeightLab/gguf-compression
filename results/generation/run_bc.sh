#!/bin/bash
# PREDICTIONS BC1-BC4. Coded experts with no slot: one token through the MoE kernel, prompts decode one used expert at a time.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[ab].sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen56; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; G=$W/granite-bf16.gguf; GI=$W/granite-idx8.gguf; OB=$W/olmoe-bf16.gguf; OI=$W/olmoe-idx8.gguf
gpucheck() { local l=$1 m=$2; shift 2; env $L LLAMA_IDX8_CHECK=1 $P -m $m -f C1p.txt -np 8 -n 1 "$@" > $O/check_$l.out 2> $O/check_$l.err; local rc=$?
  echo "gpu check $l: exit $rc, $(grep -c IDX8_CHECK $O/check_$l.err) tensors, $(grep IDX8_CHECK $O/check_$l.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}'), exps $(grep IDX8_CHECK $O/check_$l.err | grep -c _exps); $(grep -m1 -oE 'share a slot of [0-9.]+ MiB; [0-9]+ expert tensors kept coded with no slot' $O/check_$l.err)"; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), prompt $(grep -E 'round [0-9]+ prompt' $O/tok_$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')$(grep -m1 -oE 'share a slot of [0-9.]+ MiB; [0-9]+ expert tensors kept coded with no slot' $O/tok_$l.err)"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 128 -d 0,4096 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(date -u +%T), $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('ngl%d p%d n%d d%d %.2f t/s;' % (j['n_gpu_layers'], j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts']), end=' ')
" 2>/dev/null)"; }
kld() { local l=$1 mb=$2 mc=$3; shift 3; local a=(-f C1p.txt -c 512 --chunks 1 "$@")
  $PP -m $mb "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base_$l.log 2>&1; echo "kld base $l: exit $?"
  env $L $PP -m $mc "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_$l.log 2>&1; echo "kld $l: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_$l.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  gpucheck granite $GI
  gpucheck olmoe_ngl2 $OI -ngl 2
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do tok granite_plain_r$r X=1 $G; tok granite_coded_r$r "$L" $GI; done
  bench granite_plain X=1 $G
  bench granite_coded_live "$L" $GI
  kld granite_b512 $G $GI -ngl 99
  kld granite_b1 $G $GI -ngl 99 -b 1 -ub 1
  for n in 6 7 8; do bench olmoe_coded_ngl$n "$L" $OI -ngl $n; done
  kld olmoe_ngl6_b1 $OB $OI -ngl 6 -b 1 -ub 1
  kill $M
  echo BC_DONE
} 2>&1 | tee -a $O/run_bc.log
