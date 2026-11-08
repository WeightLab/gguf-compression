#!/bin/bash
# PREDICTIONS AU1-AU5. Long prompt (A), generation on a long context (B), prompt on a long context (C).
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen47; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; BB=$LC/llama-bench; G=$W/../gguf-models/models
declare -A F=([bf16]=model-bf16.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
UP="GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=-1"
declare -A CASE=([A]="-np 4096 -n 1 -c 4608" [B]="-depth 4064 -np 32 -n 128 -c 4352" [B0]="-np 32 -n 128 -c 512" [C]="-depth 4096 -np 512 -n 1 -c 4608" [C0]="-np 512 -n 1 -c 4608")
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  echo "== shares"; for f in q15_q6 q15_q4km bf16; do for c in A B B0 C C0; do l=prof_${f}_$c
    env LLAMA_PROF=1 GGML_CUDA_PROF=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -ub 512 -r 2 ${CASE[$c]} > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc"; done; done
  echo "== times"; for r in 1 2; do for f in q15_q6 q15_q4km bf16; do for c in A B B0 C C0 Cup; do l=${f}_${c}_r$r; e=X=1; cc=$c; [ $c = Cup ] && { e="$UP"; cc=C; }
    env $e $P -m ${F[$f]} --no-mmap -f C1p.txt -ub 512 -r 3 ${CASE[$cc]} > $O/$l.out 2> $O/$l.err; rc=$?
    echo "$l: exit $rc, prompt $(grep -E 'round [0-9]+ prompt' $O/$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')gen $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done; done
  echo "== llama-bench"; for f in q15_q6 q15_q4km bf16; do $BB -m ${F[$f]} -p 512 -n 128 -d 0,4096 -ub 512 -fa 1 -r 3 -o md > $O/bench_$f.md 2> $O/bench_$f.err; rc=$?; echo "bench $f exit $rc"; cat $O/bench_$f.md; done
  kill $M; echo AU_DONE
} 2>&1 | tee -a $O/run_au.log
