#!/bin/bash
# PREDICTIONS AF1-AF2. Layout of the slow lookup in the fused kernel for BF16.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen31; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; K=$D/idx8-kernels.inc; A=$W/mm_libs; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
variant() { local v=$1 s=$2; sed -i "$s" $K; cmp -s $K $O/k.orig && [ $v != afbase ] && { echo "$v not applied"; return 1; }
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_$v.log 2>&1; local rc=$?; echo "build $v: exit $rc"; if [ $rc = 0 ]; then mkdir -p $A/$v; cp -a $LC/libggml-cuda.so* $A/$v/; python3 $W/gen29/fused_static.py $A/$v/libggml-cuda.so.0 | sed "s/^/$v /"; cuobjdump -sass -fun fused_mmvf_idx8_v3g16 $A/$v/libggml-cuda.so.0 2>/dev/null > $O/sass_$v.txt; python3 $O/sass_loops.py $O/sass_$v.txt; fi; cp $O/k.orig $K; touch $K; return $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  variant afbase 's/^XX//' || exit 1
  variant afexp 's/^#define GQZ_FUSED_LIKELY(x) (x)/#define GQZ_FUSED_LIKELY(x) __builtin_expect(!!(x), 1)/' || exit 1
  variant afcall 's/^#define GQZ_FUSED_SLOW_CALL 0/#define GQZ_FUSED_SLOW_CALL 1/' || exit 1
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  for v in afexp afcall; do env $L LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m model-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/check_$v.out 2> $O/check_$v.err; rc=$?; echo "check $v: exit $rc, $(grep -c IDX8_CHECK $O/check_$v.err) tensors, $(grep IDX8_CHECK $O/check_$v.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; done
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3 4 5 6 7 8; do for v in afbase afexp afcall; do l=bf16_${v}_r$r; env $L LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m model-idx8.gguf "${gen[@]}" > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done
  echo AF_DONE
} 2>&1 | tee -a $O/run_af.log
