#!/bin/bash
# PREDICTIONS BB1-BB2. Floor for the experts (mmv_bf16_moe, LLAMA_BF16_MMV_MOE=1) on granite; OLMoE with the MoE kernel and some layers on the GPU.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_ba.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen55; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; F="LLAMA_BF16_MMV_MOE=1"; G=$W/granite-bf16.gguf; GI=$W/granite-idx8.gguf; OB=$W/olmoe-bf16.gguf; OI=$W/olmoe-idx8.gguf
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), prompt $(grep -E 'round [0-9]+ prompt' $O/tok_$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 128 -d 0,4096 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(date -u +%T), $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('ngl%d p%d n%d d%d %.2f t/s;' % (j['n_gpu_layers'], j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts']), end=' ')
" 2>/dev/null)"; }
kld() { local l=$1 eb=$2 mb=$3 ec=$4 mc=$5; local a=(-f C1p.txt -c 512 -b 1 -ub 1 --chunks 1 -ngl 99)
  env $eb $PP -m $mb "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base_$l.log 2>&1; echo "kld base $l: exit $?"
  env $ec $PP -m $mc "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_$l.log 2>&1; echo "kld $l: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_$l.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do tok granite_plain_r$r X=1 $G; tok granite_floor_r$r "$F" $G; tok granite_coded_r$r "$L" $GI; done
  kld coded_vs_floor "$F" $G "$L" $GI
  kld floor_vs_plain X=1 $G "$F" $G
  # one process per layer count: the live store is set up once per process (section 56 used one count per process too)
  for n in 3 4 5; do bench olmoe_plain_ngl$n X=1 $OB -ngl $n; bench olmoe_floor_ngl$n "$F" $OB -ngl $n; done
  for n in 5 6 7; do bench olmoe_coded_ngl$n "$L" $OI -ngl $n; done
  kill $M
  echo BB_DONE
} 2>&1 | tee -a $O/run_bb.log
