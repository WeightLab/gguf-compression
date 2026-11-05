#!/bin/bash
# PREDICTIONS L1-L3. As run_gen.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen9; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  GQZ_BENCH=4 $P -m $G -f C1p.txt -np 8 -n 1 > $O/b4.out 2> $O/b4.err; echo "bench 4 exit $?"; grep BENCH4 $O/b4.err
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3; do
    go gguf_r$r "X=1" -m $G "${gen[@]}"
    for n in 3072 4608 6144 9216; do go mmv_small_n${n}_r$r "LLAMA_BF16_MMV=1 LLAMA_BF16_T=32 LLAMA_BF16_THREADS=$n" -m $G "${gen[@]}"; done
    for t in 96 192; do go mmv_T${t}_n6144_r$r "LLAMA_BF16_MMV=1 LLAMA_BF16_T=$t LLAMA_BF16_THREADS=6144" -m $G "${gen[@]}"; done
    go v3_fixed_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" -m $I "${gen[@]}"
    for t in 96 128 192 256 512; do go v3_T${t}_n6144_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_T=$t LLAMA_IDX8_THREADS=6144" -m $I "${gen[@]}"; done
    go v3_T256_n4608_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_T=256 LLAMA_IDX8_THREADS=4608" -m $I "${gen[@]}"
    go v3_T256_n9216_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_T=256 LLAMA_IDX8_THREADS=9216" -m $I "${gen[@]}"
  done
  echo L_DONE
} 2>&1 | tee $O/run_l.log
