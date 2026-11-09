#!/bin/bash
# PREDICTIONS BM1-BM6. LLAMA_IDX8_X3=1 (fixed 3-bit exponent code in VRAM, built at load) against idx8 coded and plain BF16.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-m]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen66; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; X="LLAMA_IDX8_X3=1"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
dcnt() { grep X3_DECODE_CHECK $1 | awk '{w+=$(NF-3); x+=$(NF-1)} END {print "decode_x3", w, "weights,", x, "wrong"}'; }
size() { grep X3_SIZE $1 | sed -E 's/.*: ([0-9]+) weights, codes ([0-9]+), offsets ([0-9]+), escapes ([0-9]+), sign.mantissa ([0-9]+) bytes; idx8 stream ([0-9]+)/\1 \2 \3 \4 \5 \6/' |
  awk '{w+=$1; c+=$2; o+=$3; e+=$4; s+=$5; i+=$6} END {printf "%d weights; bytes codes %d offsets %d escapes %d sign/mantissa %d (x3 %.6f of BF16); idx8 stream %d (idx8 %.6f of BF16)\n", w, c, o, e, s, (c+o+e+s)/(2*w), i, (i+s)/(2*w)}'; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), load_ms $(grep -m1 load_ms $O/tok_$l.out | cut -d' ' -f2), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 0 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('pp512 %.2f samples %s' % (j['avg_ts'], ' '.join('%.1f' % x for x in j['samples_ts'])), end=' ')
" 2>/dev/null)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  # mutant first: escapes not patched in (code 7 reads table byte 7)
  cp $K $O/k.orig; sed -i 's/for (u32 m = x3_esc_mask(s); m; m &= m - 1) {/for (u32 m = 0; m; m \&= m - 1) {/' $K
  echo "mutant lines: $(grep -c 'for (u32 m = 0; m;' $K)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; echo "build mutant exit $?"; mkdir -p $A/x3_mut; cp -a $LC/libggml-cuda.so* $A/x3_mut/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  env $L $X LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/x3_mut:$LD_LIBRARY_PATH $P -m q15-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_mut_q15.out 2> $O/chk_mut_q15.err; echo "check mutant q15: exit $?, $(cnt $O/chk_mut_q15.err); $(dcnt $O/chk_mut_q15.err)"
  for m in q15 granite q3_17; do
    env $L $X LLAMA_IDX8_CHECK=1 LLAMA_IDX8_X3_SIZE=1 $P -m $m-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_$m.out 2> $O/chk_$m.err; echo "check x3 $m: exit $?, $(cnt $O/chk_$m.err); $(dcnt $O/chk_$m.err)"
    echo "size $m: $(size $O/chk_$m.err)"
  done
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do for m in q15 q3_17 granite; do tok ${m}_plain_r$r "" $m-bf16.gguf; tok ${m}_idx8_r$r "$L" $m-idx8.gguf; tok ${m}_x3_r$r "$L $X" $m-idx8.gguf; done; done
  for r in 1 2; do for m in q15 granite; do bench ${m}_idx8_r$r "$L" $m-idx8.gguf; bench ${m}_x3_r$r "$L $X" $m-idx8.gguf; done; done
  kill $M
  for m in q15 granite; do for b in 1 512; do a=(-f C1p.txt -c 512 --chunks 1 -b $b -ub $b -ngl 99)
    env $L $PP -m $m-idx8.gguf "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base_${m}_b$b.log 2>&1
    env $L $X $PP -m $m-idx8.gguf "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_${m}_b$b.log 2>&1
    echo "kld x3 against idx8, $m, batches of $b: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_${m}_b$b.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld; done; done
  echo BM_DONE
} 2>&1 | tee -a $O/run_bm.log
