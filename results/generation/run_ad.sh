#!/bin/bash
# PREDICTIONS Y1-Y4. Variants by occupancy and table bits; b12 from run_aa.sh is the old default.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen29; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; K=$D/idx8-kernels.inc; A=$W/mm_libs; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
variant() { local v=$1 occ=$2 regs=$3 bits=$4; sed -i "s/^#define GQZ_FUSED_BOUNDS\$/#define GQZ_FUSED_BOUNDS __launch_bounds__(256, $occ)/; s/^#define GQZ_FUSED_REGS 48/#define GQZ_FUSED_REGS $regs/; s/^#define GQZ_FUSED_TABLE_BITS_PASCAL 11/#define GQZ_FUSED_TABLE_BITS_PASCAL $bits/" $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_$v.log 2>&1; local rc=$?; echo "build $v: exit $rc"; if [ $rc = 0 ]; then mkdir -p $A/$v; cp -a $LC/libggml-cuda.so* $A/$v/; python3 $O/fused_static.py $A/$v/libggml-cuda.so.0 | sed "s/^/$v /"; fi; cp $O/k.orig $K; touch $K; return $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  variant o6b11 6 42 11 || exit 1; variant o6b10 6 42 10 || exit 1; variant o7b10 7 36 10 || exit 1; variant o8b10 8 32 10 || exit 1; variant o8b9 8 32 9 || exit 1
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local l=$1 v=$2 m=$3; shift 3; env $L "$@" LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  B=model-idx8.gguf; N=model-f16n-idx8.gguf; F=model-f16-idx8.gguf
  for r in 1 2 3 4 5 6; do
    run bf16_old_r$r b12 $B LLAMA_IDX8_BLOCKS=24; run bf16_o6b11rule_r$r o6b11 $B X=1; run bf16_o6b11cap6_r$r o6b11 $B LLAMA_IDX8_MAX_PER_SM=6; run bf16_o7b10g42_r$r o7b10 $B LLAMA_IDX8_BLOCKS=42; run bf16_o8b10g48_r$r o8b10 $B LLAMA_IDX8_BLOCKS=48; run bf16_o8b9g48_r$r o8b9 $B LLAMA_IDX8_BLOCKS=48
    run f16_old_r$r b12 $F LLAMA_IDX8_BLOCKS=24; run f16_o6b11cap6_r$r o6b11 $F LLAMA_IDX8_MAX_PER_SM=6
    run f16n_old_r$r b12 $N LLAMA_IDX8_BLOCKS=24; run f16n_o6b11rule_r$r o6b11 $N X=1; run f16n_o6b10g36_r$r o6b10 $N LLAMA_IDX8_BLOCKS=36; run f16n_o7b10g42_r$r o7b10 $N LLAMA_IDX8_BLOCKS=42
  done
  echo AD_DONE
} 2>&1 | tee -a $O/run_ad.log
