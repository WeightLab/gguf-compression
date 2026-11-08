#!/bin/bash
# PREDICTIONS BI1-BI3. LLAMA_IDX8_SM_IL=1 (interleaved sign/mantissa bytes) against the default layout, coded files only.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-h]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen62; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; IL="LLAMA_IDX8_SM_IL=1"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 0 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('pp512 %.2f samples %s' % (j['avg_ts'], ' '.join('%.1f' % x for x in j['samples_ts'])), end=' ')
" 2>/dev/null)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  # mutant first: the fused kernel's IL address takes the next block's bytes
  cp $K $O/k.orig; sed -i 's/const u8\* smb = IL ? sign_mantissa + ((((b >> 5) \* 256) + (b & 31)) << 3)/const u8* smb = IL ? sign_mantissa + ((((b >> 5) * 256) + ((b + 1) \& 31)) << 3)/' $K
  echo "mutant lines: $(grep -c '((b + 1) & 31)' $K)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; echo "build mutant exit $?"; mkdir -p $A/il_mut; cp -a $LC/libggml-cuda.so* $A/il_mut/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  for m in q15 granite; do
    env $L $IL LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/il_mut:$LD_LIBRARY_PATH $P -m $m-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_mut_$m.out 2> $O/chk_mut_$m.err; echo "check mutant $m: exit $?, $(cnt $O/chk_mut_$m.err)"
    env $L $IL LLAMA_IDX8_CHECK=1 $P -m $m-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_$m.out 2> $O/chk_$m.err; echo "check IL $m: exit $?, $(cnt $O/chk_$m.err)"
  done
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do for m in q15 q3_17 granite; do tok ${m}_base_r$r "$L" $m-idx8.gguf; tok ${m}_il_r$r "$L $IL" $m-idx8.gguf; done; done
  for r in 1 2; do for m in q15 granite; do bench ${m}_base_r$r "$L" $m-idx8.gguf; bench ${m}_il_r$r "$L $IL" $m-idx8.gguf; done; done
  kill $M
  for m in q15 granite; do for b in 1 512; do a=(-f C1p.txt -c 512 --chunks 1 -b $b -ub $b -ngl 99)
    env $L $PP -m $m-idx8.gguf "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base_${m}_b$b.log 2>&1
    env $L $IL $PP -m $m-idx8.gguf "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_${m}_b$b.log 2>&1
    echo "kld IL against no IL, $m, batches of $b: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_${m}_b$b.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld; done; done
  echo BI_DONE
} 2>&1 | tee -a $O/run_bi.log
