#!/bin/bash
# AQ4 alone: the prompt profile of run_aq.sh line 20, run after run_aq.sh was stopped (keep-alive 400x slower, RESULTS.md section 47). Same build, same files.
set -uo pipefail
W=${W:?}; COMMIT=${COMMIT:?}; SRC=${SRC:?}; LC=$SRC/build-cuda/bin; O=$W/gen43; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=$W/../gguf-models/models
declare -A F=([bf16]=model-bf16.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, AQ4 alone; $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  for f in q15_q6 q15_q4km bf16; do env LLAMA_PROF=1 GGML_CUDA_PROF=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np 512 -n 1 -c 1024 -ub 512 -r 2 > $O/prof_$f.out 2> $O/prof_$f.err; rc=$?; echo "prof $f: exit $rc"; done
  echo AQ4_DONE
} 2>&1 | tee -a $O/run_aq4.log
