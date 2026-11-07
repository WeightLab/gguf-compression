#!/bin/bash
# After the Intel work: the same tree on CUDA gives the tokens of section 40-41, on the GTX 1050 Ti.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen38; mkdir -p $O; cd $W
export PATH=$HOME/cuda-12.6/bin:$PATH LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  for r in 1 2 3; do for c in "bf16 model-bf16.gguf X=1" "all model-idx8.gguf LLAMA_GQZ_LIVE=2:LLAMA_IDX8_FUSED=1" "f16n model-f16n-idx8.gguf LLAMA_GQZ_LIVE=2:LLAMA_IDX8_FUSED=1"; do set -- $c; env $(echo $3 | tr : ' ') $P -m $2 "${G[@]}" > $O/$1_r$r.out 2> $O/$1_r$r.err; rc=$?; echo "$1_r$r: exit $rc, tokens $(grep -m1 '^tokens' $O/$1_r$r.out | sha256sum | cut -c1-12), $(grep -E 'round 2 gen' $O/$1_r$r.out | sed -E 's/.*median_token_ms ([0-9.]+).*/\1/') ms"; done; done
  echo CUDA_CHECK_DONE
} 2>&1 | tee -a $O/check_cuda.log
