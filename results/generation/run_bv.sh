#!/bin/bash
# PREDICTIONS BV1-BV3. LLAMA_IDX8_X3_ROWS: x3 product by 1-8 vectors, one warp per row.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-u]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen75; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; BB=$LC/llama-batched-bench; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; R="LLAMA_IDX8_X3_ROWS=2"
cnt() { echo "$(grep -c 'IDX8_CHECK' $1) tensors, $(grep 'IDX8_CHECK' $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
ccnt() { for n in 8 3; do grep "X3_COLS_CHECK .* nc $n:" $1 | awk -v n=$n '{w+=$(NF-3); x+=$(NF-1); t++} END {printf "nc %d: %d tensors, %d weights, %d wrong; ", n, t, w, x}'; done; }
bb() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on "$@" > $O/bb_$l.out 2> $O/bb_$l.err; local rc=$?
  echo "bb $l: exit $rc"; grep -E '^\|\s+128' $O/bb_$l.out | tr -s ' ' | sed 's/^/    /'; }
mutant() { local tag=$1 from=$2 to=$3
  cp $K $O/k.orig; sed -i "s/$from/$to/" $K; echo "mutant $tag lines: $(grep -c "$to" $K)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_$tag.log 2>&1; echo "build $tag exit $?"; mkdir -p $A/$tag; cp -a $LC/libggml-cuda.so* $A/$tag/
  cp $O/k.orig $K; touch $K
  env $L $R LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/$tag:$LD_LIBRARY_PATH $P -m q15-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_$tag.out 2> $O/chk_$tag.err
  echo "check $tag: exit $?, one column $(cnt $O/chk_$tag.err); $(ccnt $O/chk_$tag.err)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "columns: | PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |"
  mutant mut_col0 'xk + n \* x_stride' 'xk + 0 * x_stride'
  mutant mut_esc 'e += __popc(B0) + __popc(B1);' 'e += __popc(B0);'
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-batched-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  env $L $R LLAMA_IDX8_CHECK=1 $P -m q15-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk.out 2> $O/chk.err; echo "check: exit $?, one column $(cnt $O/chk.err); $(ccnt $O/chk.err)"
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do bb plain_r$r "" q15-bf16.gguf; bb x3_cols_r$r "$L" q15-idx8.gguf; bb x3_rows1_r$r "$L LLAMA_IDX8_X3_ROWS=1" q15-idx8.gguf; bb x3_rows2_r$r "$L $R" q15-idx8.gguf; done
  kill $M
  echo BV_DONE
} 2>&1 | tee -a $O/run_bv.log
