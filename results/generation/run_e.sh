#!/bin/bash
# PREDICTIONS E1-E6. As run_gen.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen2; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(grep -E 'round [0-9]+ prompt' $O/$l.out | tail -1 | cut -c1-40), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-110)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  for r in 1 2; do go E1_bench_r$r "GQZ_BENCH=1" -m $G -f C1p.txt -np 32 -n 1; grep BENCH $O/E1_bench_r$r.err | cut -c1-120; done
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3; do
    go E2_gguf_r$r "X=1" -m $G "${gen[@]}"
    go E2_gguf_nofuse_r$r "GGML_CUDA_DISABLE_FUSION=1" -m $G "${gen[@]}"
    go E2_fused_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" -m $I "${gen[@]}"
    go E2_fused_nofuse_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 GGML_CUDA_DISABLE_FUSION=1" -m $I "${gen[@]}"
    for t in 64 128 192 256; do go E4_fusedT${t}_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_T=$t" -m $I "${gen[@]}"; done
    for t in 128 256 512; do go E4_slotT${t}_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_DECODE_T=$t" -m $I "${gen[@]}"; done
    go E5_fused2_r$r "LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1" -m $I "${gen[@]}"
    for ty in auto f32 bf16; do
      go E3_gguf_${ty}_r$r "GGML_CUDA_CUBLAS_COMPUTE_TYPE=$ty" -m $G -f C1p.txt -np 512 -n 1 -c 1024 -r 4
      go E3_slot_${ty}_r$r "LLAMA_GQZ_LIVE=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=$ty" -m $I -f C1p.txt -np 512 -n 1 -c 1024 -r 4
    done
    for ub in 512 1024 2048; do go E6_gguf_ub${ub}_r$r "X=1" -m $G -f C1p.txt -np 2048 -n 1 -c 4096 -b 2048 -ub $ub -r 3; done
  done
  grep -H 'tensors kept\|model buffer size' $O/E5_fused2_r1.err | cut -c1-140
  echo E_DONE
} 2>&1 | tee $O/run_e.log
