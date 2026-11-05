#!/bin/bash
# PREDICTIONS H1-H3. As run_gen.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen5; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  L="LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1"
  for r in 1 2 3; do
    go gguf_r$r "X=1" -m $G "${gen[@]}"
    go fused_b12_r$r "$L LLAMA_IDX8_BLOCKS=12" -m $I "${gen[@]}"
    for t in 256 512; do for b in 6 12 24; do go v3_T${t}_b${b}_r$r "$L LLAMA_IDX8_VARIANT=3 LLAMA_IDX8_T=$t LLAMA_IDX8_BLOCKS=$b" -m $I "${gen[@]}"; done; done
    for t in 192 256; do for b in 6 12 24; do go mmv_T${t}_b${b}_r$r "LLAMA_BF16_MMV=1 LLAMA_BF16_T=$t LLAMA_BF16_BLOCKS=$b" -m $G "${gen[@]}"; done; done
  done
  echo H_DONE
} 2>&1 | tee $O/run_h.log
