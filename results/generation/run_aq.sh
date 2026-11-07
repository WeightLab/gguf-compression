#!/bin/bash
# PREDICTIONS AQ1-AQ4.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen43; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=$W/../gguf-models/models; L=$W/../gqz_gpu; LV="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf [bf16]=model-bf16.gguf [l8_q4km]=$G/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
run() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')$(grep -m1 GQZ_KEEPALIVE $O/$l.err | cut -c14-90)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3 4 5 6; do for k in 0 1; do
    for f in bf16 l1_q8 g2_q4km; do run ${f}_k${k}_r$r LLAMA_GQZ_KEEPALIVE=$k -m ${F[$f]} "${gen[@]}"; done
    run all_k${k}_r$r "LLAMA_GQZ_KEEPALIVE=$k $LV" -m model-idx8.gguf "${gen[@]}"
    run l8_k${k}_r$r LLAMA_GQZ_KEEPALIVE=$k -m ${F[l8_q4km]} --no-mmap -f C1p.txt -np 32 -n 32 -c 512 -r 2 -ngl 10 -t 4
  done; done
  kill $M
  echo "== prompts, shares"; for f in q15_q6 q15_q4km bf16; do env LLAMA_PROF=1 GGML_CUDA_PROF=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np 512 -n 1 -c 1024 -ub 512 -r 2 > $O/prof_$f.out 2> $O/prof_$f.err; rc=$?; echo "prof $f: exit $rc"; done
  echo AQ_DONE
} 2>&1 | tee -a $O/run_aq.log
