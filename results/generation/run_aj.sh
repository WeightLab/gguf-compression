#!/bin/bash
# PREDICTIONS AJ1.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen35; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/mmvq.cu; A=$W/mm_libs; cp $K $O/k.orig
bld() { cmake --build $SRC/build-cuda --target llama-batched-bench llama-gqz-prof llama-quantize -j4 > $O/build_$1.log 2>&1; local rc=$?; echo "build $1: exit $rc"; [ $rc = 0 ] && { mkdir -p $A/$1; cp -a $LC/libggml-cuda.so* $A/$1/; }; return $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  bld q5on || exit 1
  sed -i 's/type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K ||/type == GGML_TYPE_Q6_K ||/' $K; cmp -s $K $O/k.orig && { echo "not applied"; exit 1; }; bld q5off; rc=$?; cp $O/k.orig $K; touch $K; [ $rc = 0 ] || exit 1
  cmake --build $SRC/build-cuda --target llama-batched-bench llama-gqz-prof llama-perplexity llama-quantize -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  for t in Q5_K_M Q5_K_S; do [ -f model-$t.gguf ] || CUDA_VISIBLE_DEVICES= $LC/llama-quantize model-f32.gguf model-$t.gguf $t 4 > $O/quant_$t.log 2>&1; rc=$?; echo "quantize $t: exit $rc, $(stat -c %s model-$t.gguf) bytes, sha256 $(sha256sum model-$t.gguf | cut -c1-16)"; done
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3); C="-c 1600 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 2,3,4,6,8,16"
  for r in 1 2 3 4 5 6; do for t in Q5_K_M Q5_K_S; do for v in q5on q5off; do l=g_${t}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m model-$t.gguf "${gen[@]}" > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; l=c_${t}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $BB -m model-$t.gguf $C > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc"; done; done; done
  echo AJ_DONE
} 2>&1 | tee -a $O/run_aj.log
