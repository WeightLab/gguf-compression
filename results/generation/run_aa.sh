#!/bin/bash
# PREDICTIONS W1-W6. Libraries by GQZ_FUSED_TABLE_BITS, then checks, then processes in turn.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen26; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; K=$D/idx8-kernels.inc; H=$D/idx8-live.cu; A=$W/mm_libs; cp $K $O/k.orig; cp $H $O/h.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
bld() { local v=$1 t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_$v.log 2>&1; local rc=$?; echo "build $v: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] && { mkdir -p $A/$v; cp -a $LC/libggml-cuda.so* $A/$v/; }; return $rc; }
restore() { cp $O/k.orig $K; cp $O/h.orig $H; touch $K $H; }
check() { local l=$1 v=$2 m=$3; env $L LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m -f C1p.txt -np 8 -n 1 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(grep -c IDX8_CHECK $O/$l.err) tensors, $(grep IDX8_CHECK $O/$l.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  bld b12 || exit 1
  for b in 9 10 11 13; do sed -i "s/^#define GQZ_FUSED_TABLE_BITS 12/#define GQZ_FUSED_TABLE_BITS $b/" $K; bld b$b; rc=$?; restore; [ $rc = 0 ] || exit 1; done
  sed -i "s/^#define GQZ_FUSED_TABLE_BITS 12/#define GQZ_FUSED_TABLE_BITS 10/" $K
  sed -i 's/^        table\[x\] = syms | (used << 24) | (count << 28);/        table[x] = (bits != FAST_BITS ? syms ^ 1 : syms) | (used << 24) | (count << 28);/' $H; cmp -s $H $O/h.orig && { echo "mutant not applied"; restore; exit 1; }
  bld b10mut; rc=$?; restore; [ $rc = 0 ] || exit 1
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  for v in b12 b10 b13; do cuobjdump -sass -fun fused_mmvf_idx8_v3g16 $A/$v/libggml-cuda.so.0 2>/dev/null | grep -cE '^\s*/\*[0-9a-f]{4,}\*/' | sed "s/^/$v v3g16 instructions: /"; done
  echo "== W6"
  for v in b9 b10 b11 b12 b13; do check check_${v}_bf16 $v model-idx8.gguf; done
  for v in b10 b12 b13; do check check_${v}_f16n $v model-f16n-idx8.gguf; done
  check check_b10mut_bf16 b10mut model-idx8.gguf
  echo "== speed"
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local l=$1 v=$2 b=$3 m=$4 e=${5:-$L}; env $e LLAMA_IDX8_BLOCKS=$b LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6 7 8; do
    for c in "b12 24" "b11 24" "b11 30" "b10 24" "b10 30" "b9 30" "b13 12"; do set -- $c; run bf16_$1_g$2_r$r $1 $2 model-idx8.gguf; done
    for c in "b12 24" "b13 12" "b11 30"; do set -- $c; run f16n_$1_g$2_r$r $1 $2 model-f16n-idx8.gguf; done
    run bf16_mmv_r$r b12 0 model-bf16.gguf X=1; run f16n_mmv_r$r b12 0 model-f16n.gguf X=1
  done
  echo AA_DONE
} 2>&1 | tee -a $O/run_aa.log
