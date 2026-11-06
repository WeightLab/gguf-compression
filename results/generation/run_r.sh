#!/bin/bash
# PREDICTIONS R1-R9. Keeps one libggml-cuda per compile-time variant, checks each against the sum in double, then runs each file under each in turn with llama-batched-bench.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PY=${PY:?}; LC=$SRC/build-cuda/bin; O=$W/gen18; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; KQ=$SRC/ggml/src/ggml-cuda/mmq.cuh; KV=$SRC/ggml/src/ggml-cuda/mmvq.cu; cp $KQ $O/mmq.cuh.orig; cp $KV $O/mmvq.cu.orig; A=$W/mm_libs; mkdir -p $A
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
FILES="l1_q8 q15_q8 q15_q6 q15_q4km"
TG="-c 4096 -b 2048 -ub 512 -npp 32 -ntg 64"
PP="-c 1200 -b 2048 -ub 512 -npp 128,512 -ntg 1 -npl 1"
build() { # name, then macro=value ...
  local name=$1; shift; [ -d $A/$name ] && { echo "build $name: kept from the first attempt"; return 0; }; cp $O/mmq.cuh.orig $KQ; cp $O/mmvq.cu.orig $KV
  for mv in "$@"; do local m=${mv%%=*} v=${mv##*=} k=$KQ; [[ $m == GQZ_MMVQ* ]] && k=$KV
    grep -q "^#define $m 0" $k || { echo "build $name: FAIL, macro $m"; return 1; }; sed -i "s/^#define $m 0/#define $m $v/" $k; done
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-batched-bench llama-perplexity -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name ($*): exit $rc, $(( $(date +%s)-t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; }
mutant() { python3 - "$1" "$2" "$3" <<'PY'
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
}
run() { # label, lib, env..., -- args...
  local l=$1 v=$2; shift 2; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  build base || exit 1
  build nwc1 GQZ_MMVQ_NWARPS_C=1 || exit 1; build nwc2 GQZ_MMVQ_NWARPS_C=2 || exit 1; build nwc4 GQZ_MMVQ_NWARPS_C=4 || exit 1
  build t128 GQZ_MMQ_T=128 || exit 1; build t512 GQZ_MMQ_T=512 || exit 1; build i128 GQZ_MMQ_I=128 || exit 1; build t512i128 GQZ_MMQ_T=512 GQZ_MMQ_I=128 || exit 1
  build occ1 GQZ_MMQ_OCC=1 || exit 1; build occ4 GQZ_MMQ_OCC=4 || exit 1; build sk GQZ_MMQ_SK=1 || exit 1
  # Mutants: last K block of a row skipped, one per kernel
  if [ ! -d $A/mut ]; then cp $O/mmq.cuh.orig $KQ; cp $O/mmvq.cu.orig $KV
  mutant $KV "for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {" "for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x - 1; kbx += blocks_per_iter) {"
  mutant $KQ "for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {" "for (int kb0 = kb0_start; kb0 < kb0_stop - blocks_per_iter; kb0 += blocks_per_iter) {"
  cmake --build $SRC/build-cuda --target llama-batched-bench -j4 > $O/build_mut.log 2>&1; rc=$?; echo "build mut: exit $rc"; mkdir -p $A/mut; cp -a $LC/libggml-cuda.so* $A/mut/; fi
  cp $O/mmq.cuh.orig $KQ; cp $O/mmvq.cu.orig $KV

  echo "== what each kernel uses, base (R1)"
  for f in $FILES; do run log_$f base LLAMA_MMQ_LOG=1 LLAMA_MMVQ_LOG=1 $BB -m ${F[$f]} $PP; grep -h 'MMQ ' $O/log_$f.err | sed "s/^/$f /" | head -12; done
  grep -q 'exit 0' <(tail -n 40 $O/run_r.log | grep '^log_l1_q8') || { echo "FAIL: base does not run, see $O/log_l1_q8.err"; exit 1; }
  echo "== exact sum (R8)"
  for f in l1_q8 q15_q8; do
    for v in base t128 t512 i128 t512i128 occ1 occ4 sk mut; do run dq_${f}_$v $v LLAMA_MMQ_DUMP=$O/dump/q_${f}_$v.bin $BB -m ${F[$f]} -c 1200 -b 2048 -ub 512 -npp 512 -ntg 1 -npl 1; done
    $PY mm_exact.py --need-exact $O/dump/q_${f}_{base,t128,t512,i128,t512i128,occ1,occ4,sk,mut}.bin; rc=$?; echo "compare mmq $f: exit $rc"
    for n in 2 8; do for v in base nwc1 nwc2 nwc4 mut; do run dv_${f}_${n}_$v $v LLAMA_MMVQ_DUMPC=$O/dump/v_${f}_${n}_$v.bin LLAMA_MMVQ_DUMP_NCOLS=$n $BB -m ${F[$f]} -c 1200 -b 2048 -ub 512 -npp 8 -ntg 4 -npl $n; done
      $PY mm_exact.py --need-exact $O/dump/v_${f}_${n}_{base,nwc1,nwc2,nwc4,mut}.bin; rc=$?; echo "compare mmvq $f $n columns: exit $rc"; done
    rm -f $O/dump/*_${f}_*.bin
  done
  echo "== speed"
  for r in 1 2 3; do for f in $FILES; do
    for v in base t128 t512 i128 t512i128 occ1 occ4 sk; do run pp_${f}_${v}_r$r $v $BB -m ${F[$f]} $PP; run gq_${f}_${v}_r$r $v $BB -m ${F[$f]} $TG -npl 16,32; done
    run pp_${f}_cublas_r$r base LLAMA_MMQ_OFF=1 $BB -m ${F[$f]} $PP; run gq_${f}_cublas_r$r base LLAMA_MMQ_OFF=1 $BB -m ${F[$f]} $TG -npl 16,32
    for v in base nwc1 nwc2 nwc4; do run gv_${f}_${v}_r$r $v $BB -m ${F[$f]} $TG -npl 2,3,4,6,8; done
    run gv_${f}_mmq_r$r base LLAMA_MMVQ_MAX=1 $BB -m ${F[$f]} $TG -npl 2,3,4,6,8
  done; done
  touch $KQ $KV; cmake --build $SRC/build-cuda --target llama-batched-bench llama-perplexity llama-gqz-prof -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo R_DONE
} 2>&1 | tee -a $O/run_r.log
