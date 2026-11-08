#!/bin/bash
# PREDICTIONS AW1-AW4. Groups of 6 query heads per block for one-query attention.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen49; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench; G=$W/../gguf-models/models; A=$W/mm_libs; K=$SRC/ggml/src/ggml-cuda/fattn-tile.cuh
declare -A F=([bf16]=model-bf16.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cp $K $O/k.orig; sed -i 's|    const half2 \* K_h2 = (const half2 \*) (K + nb13\*sequence + nb12\*(head0 / gqa_ratio));|    const half2 * K_h2 = (const half2 *) (K + nb13*sequence + nb12*((head0 / gqa_ratio) ^ (ncols2 == 6 ? 1 : 0)));|' $K; echo "mutant lines: $(grep -c 'ncols2 == 6 ? 1 : 0' $K)"
  cmake --build $SRC/build-cuda --target llama-perplexity -j4 > $O/build_mut.log 2>&1; rc=$?; echo "mutant build exit $rc"; grep -m3 error $O/build_mut.log | cut -c1-170; mkdir -p $A/awmut; cp -a $LC/libggml-cuda.so* $A/awmut/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  echo "== exactness, batches of 1"; a=(-f C1p.txt -c 1024 -b 1 -ub 1 --chunks 1)
  for f in q15_q6 q15_q4km bf16; do
    CUDA_VISIBLE_DEVICES= $PP -m ${F[$f]} "${a[@]}" -t 4 -ngl 0 --kl-divergence-base $O/cpu.kld > $O/kl_${f}_cpu.log 2>&1; echo "$f CPU base exit $?"
    env GQZ_FA_G6=0 $PP -m ${F[$f]} "${a[@]}" -ngl 99 --kl-divergence-base $O/g0.kld > $O/kl_${f}_g0base.log 2>&1; echo "$f g0 base exit $?"
    for v in "new_vs_g0 X=1 g0" "new_vs_cpu X=1 cpu" "g0_vs_cpu GQZ_FA_G6=0 cpu" "mut_vs_g0 LD_LIBRARY_PATH=$A/awmut:$LD_LIBRARY_PATH g0"; do set -- $v
      env $2 $PP -m ${F[$f]} "${a[@]}" -ngl 99 --kl-divergence-base $O/$3.kld --kl-divergence > $O/kl_${f}_$1.log 2>&1; rc=$?
      echo "$f $1 exit $rc: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_${f}_$1.log | tr -s ' ' | tr '\n' ' ')"; done; rm -f $O/cpu.kld $O/g0.kld; done
  echo "== speed"; nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do for f in q15_q6 q15_q4km bf16; do for c in B B0; do for v in "g0 GQZ_FA_G6=0" "new X=1"; do set -- $v; l=${f}_${c}_$1_r$r
    [ $c = B ] && a2="-depth 4064 -np 32 -n 128 -c 4352" || a2="-np 32 -n 128 -c 512"
    env $2 $P -m ${F[$f]} --no-mmap -f C1p.txt -ub 512 -r 3 $a2 > $O/$l.out 2> $O/$l.err; rc=$?
    echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done; done; done
  for f in q15_q6 q15_q4km; do for v in "g0 GQZ_FA_G6=0" "new X=1"; do set -- $v; env $2 $BB -m ${F[$f]} -p 0 -n 128 -d 4096 -ub 512 -fa 1 -r 5 -o md > $O/bench_${f}_$1.md 2> $O/bench_${f}_$1.err; echo "bench $f $1 exit $?: $(grep tg128 $O/bench_${f}_$1.md)"; done; done
  kill $M; echo AW_DONE
} 2>&1 | tee -a $O/run_aw.log
