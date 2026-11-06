#!/bin/bash
# PREDICTIONS R10-R12. Follows run_r.sh: more mmq combinations at more widths, and where mmvq should hand over, with the libraries of run_r.sh kept in mm_libs.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen19; mkdir -p $O; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; KQ=$SRC/ggml/src/ggml-cuda/mmq.cuh; cp $KQ $O/mmq.cuh.orig; A=$W/mm_libs
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
FOUR="l1_q8 q15_q8 q15_q6 q15_q4km"; ALL="l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km"
PP="-c 1200 -b 2048 -ub 512 -npp 128,512 -ntg 1 -npl 1"
WIDE="-c 6400 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 16,24,32,48,64"
COLS="-c 1000 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 2,3,4,5,6,7,8"
build() { local name=$1; shift; [ -d $A/$name ] && { echo "build $name: kept"; return 0; }; cp $O/mmq.cuh.orig $KQ
  for mv in "$@"; do local m=${mv%%=*} v=${mv##*=}; grep -q "^#define $m 0" $KQ || { echo "build $name: FAIL, macro $m"; return 1; }; sed -i "s/^#define $m 0/#define $m $v/" $KQ; done
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-batched-bench -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name ($*): exit $rc, $(( $(date +%s)-t0 )) s"; [ $rc = 0 ] || return 1; mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; }
run() { local l=$1 v=$2; shift 2; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  build logged || exit 1; build t128i128 GQZ_MMQ_T=128 GQZ_MMQ_I=128 || exit 1; build t128occ1 GQZ_MMQ_T=128 GQZ_MMQ_OCC=1 || exit 1; build i128occ1 GQZ_MMQ_I=128 GQZ_MMQ_OCC=1 || exit 1
  cp $O/mmq.cuh.orig $KQ
  echo "== what each kernel uses (R1), table's values"
  for f in $ALL; do run log_$f logged LLAMA_MMQ_LOG=1 LLAMA_MMVQ_LOG=1 $BB -m ${F[$f]} $PP; grep -h 'MM[V]*Q ' $O/log_$f.err | sed -E "s/^/$f /" | cut -c1-150 | sort -u | head -14; done
  run log_l1_q8_gen logged LLAMA_MMQ_LOG=1 LLAMA_MMVQ_LOG=1 $BB -m ${F[l1_q8]} -c 6400 -b 2048 -ub 512 -npp 32 -ntg 2 -npl 2,8,16,32,64; grep -h 'MM[V]*Q ' $O/log_l1_q8_gen.err | cut -c1-150 | sort -u | head -24
  run log_i128 i128occ1 LLAMA_MMQ_LOG=1 $BB -m ${F[q15_q6]} $PP; grep -h 'MMQ ' $O/log_i128.err | cut -c1-150 | sort -u | head
  echo "== speed"
  for r in 1 2 3; do for f in $FOUR; do for v in base t128 i128 t128i128 t128occ1 i128occ1; do
      run pp_${f}_${v}_r$r $v $BB -m ${F[$f]} $PP; run gq_${f}_${v}_r$r $v $BB -m ${F[$f]} $WIDE; done; done
    for f in $ALL; do run gv_${f}_table_r$r base $BB -m ${F[$f]} $COLS; run gv_${f}_nwc1_r$r nwc1 $BB -m ${F[$f]} $COLS; run gv_${f}_mmq_r$r base LLAMA_MMVQ_MAX=1 $BB -m ${F[$f]} $COLS; run gv_${f}_mmqt128_r$r t128 LLAMA_MMVQ_MAX=1 $BB -m ${F[$f]} $COLS; done
  done
  touch $KQ; cmake --build $SRC/build-cuda --target llama-batched-bench llama-perplexity llama-gqz-prof -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo S_DONE
} 2>&1 | tee -a $O/run_s.log
