#!/bin/bash
# PREDICTIONS AK1-AK2.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen36; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; D=$SRC/ggml/src/ggml-cuda; M=$D/mmvq.cu; T=$D/mmq-config-pascal-dp4a.cuh; A=$W/mm_libs; cp $M $O/m.orig; cp $T $O/t.orig
bld() { cmake --build $SRC/build-cuda --target llama-batched-bench -j4 > $O/build_$1.log 2>&1; local rc=$?; echo "build $1: exit $rc"; [ $rc = 0 ] && { mkdir -p $A/$1; cp -a $LC/libggml-cuda.so* $A/$1/; }; return $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  sed -i 's/^            case GGML_TYPE_Q6_K:$/            case GGML_TYPE_Q5_K:\n            case GGML_TYPE_Q6_K:/' $M; grep -c 'case GGML_TYPE_Q5_K:' $M; n=$(grep -n 'GGML_CUDA_MMQ_SRAM\|case GGML_TYPE_Q5_K:' $M | head -0); bld h3; rc=$?; [ $rc = 0 ] || { cp $O/m.orig $M; exit 1; }
  sed -i -E 's/CASE\(GGML_TYPE_Q5_K, 256, 2, 64,  ( 8|16|24|32), GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, false, false\)/CASE(GGML_TYPE_Q5_K, 128, 2, 64,  \1, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, false, false)/' $T; cmp -s $T $O/t.orig && { echo "table not changed"; exit 1; }; bld h3t128; rc=$?; cp $O/m.orig $M; cp $O/t.orig $T; touch $M $T; [ $rc = 0 ] || exit 1
  cmake --build $SRC/build-cuda --target llama-batched-bench llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  C="-c 3200 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 2,3,4,6,8,16,32"
  for r in 1 2 3 4 5; do for t in Q5_K_M Q5_K_S; do for v in q5on h3 h3t128; do l=c_${t}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $BB -m model-$t.gguf $C > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc"; done; done; done
  echo AK_DONE
} 2>&1 | tee -a $O/run_ak.log
