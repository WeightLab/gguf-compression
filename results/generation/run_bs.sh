#!/bin/bash
# PREDICTIONS BS1-BS4. LLAMA_IDX8_X3_COLS=1: x3 product by 2-8 vectors with one decode.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-r]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen73; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-batched-bench; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; C="LLAMA_IDX8_X3_COLS=1"
ccnt() { for n in 8 3; do grep "X3_COLS_CHECK .* nc $n:" $1 | awk -v n=$n '{w+=$(NF-3); x+=$(NF-1); t++} END {printf "nc %d: %d tensors, %d weights, %d wrong; ", n, t, w, x}'; done; }
bb() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on "$@" > $O/bb_$l.out 2> $O/bb_$l.err; local rc=$?
  echo "bb $l: exit $rc"; grep -E '^\|\s+128' $O/bb_$l.out | tr -s ' ' | sed 's/^/    /'; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "columns: | PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |"
  # mutant first: every column reads column 0 of x
  cp $K $O/k.orig; sed -i 's/(x + n \* x_stride + 8 \* g + 4 \* h)/(x + 0 * x_stride + 8 * g + 4 * h)/' $K; echo "mutant lines: $(grep -c '(x + 0 \* x_stride' $K)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; echo "build mutant exit $?"; mkdir -p $A/cols_mut; cp -a $LC/libggml-cuda.so* $A/cols_mut/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-batched-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  env $L $C LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/cols_mut:$LD_LIBRARY_PATH $P -m q15-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_mut.out 2> $O/chk_mut.err; echo "check mutant: exit $?, $(ccnt $O/chk_mut.err)"
  env $L $C LLAMA_IDX8_CHECK=1 $P -m q15-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk.out 2> $O/chk.err; echo "check: exit $?, $(ccnt $O/chk.err)"
  a=(-f C1p.txt -c 512 --chunks 4 -b 4 -ub 4 -ngl 99)
  env $L $PP -m q15-idx8.gguf "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base.log 2>&1; echo "kld base (x3, columns off, batches of 4): exit $?"
  env $L $C $PP -m q15-idx8.gguf "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_cols.log 2>&1; echo "kld columns on against off: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_cols.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do bb plain_r$r "" q15-bf16.gguf; bb x3_off_r$r "$L" q15-idx8.gguf; bb x3_cols_r$r "$L $C" q15-idx8.gguf; done
  kill $M
  echo BS_DONE
} 2>&1 | tee -a $O/run_bs.log
