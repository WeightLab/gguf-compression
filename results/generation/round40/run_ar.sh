#!/bin/bash
# PREDICTIONS AR1-AR4. Prompt profile by length, same build and files as run_aq4.sh.
set -uo pipefail
W=${W:?}; COMMIT=${COMMIT:?}; SRC=${SRC:?}; LC=$SRC/build-cuda/bin; O=$W/gen44; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=$W/../gguf-models/models
declare -A F=([bf16]=model-bf16.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, AR; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for n in 512 1024 2048 4000; do for f in q15_q6 q15_q4km bf16; do l=prof_${f}_$n
    env LLAMA_PROF=1 GGML_CUDA_PROF=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np $n -n 1 -c 4096 -ub 512 -r 2 > $O/$l.out 2> $O/$l.err; rc=$?
    echo "$l: exit $rc, $(grep -E 'round 1 prompt' $O/$l.out)"; done; done
  kill $M; echo AR_DONE
} 2>&1 | tee -a $O/run_ar.log
