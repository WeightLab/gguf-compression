#!/bin/bash
# PREDICTIONS G1-G4. As run_gen.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen4; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3; do
    go gguf_r$r "X=1" -m $G "${gen[@]}"
    for t in 128 256 512 1024; do go mmv_T${t}_r$r "LLAMA_BF16_MMV=1 LLAMA_BF16_T=$t" -m $G "${gen[@]}"; done
    for b in 12 48; do go mmv_T256_b${b}_r$r "LLAMA_BF16_MMV=1 LLAMA_BF16_T=256 LLAMA_BF16_BLOCKS=$b" -m $G "${gen[@]}"; done
    go fused_b12_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_BLOCKS=12" -m $I "${gen[@]}"
    go fused_v4_b12_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_BLOCKS=12 LLAMA_IDX8_VARIANT=4" -m $I "${gen[@]}"
    go fused_v4_b48_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_BLOCKS=48 LLAMA_IDX8_VARIANT=4" -m $I "${gen[@]}"
    go all_v4_b48_r$r "LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_BLOCKS=48 LLAMA_IDX8_VARIANT=4" -m $I "${gen[@]}"
  done
  echo G_DONE
} 2>&1 | tee $O/run_g.log
