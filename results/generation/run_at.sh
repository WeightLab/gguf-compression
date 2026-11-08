#!/bin/bash
# PREDICTIONS AT1-AT3. One block per output tile on large attention grids.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen46; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; G=$W/../gguf-models/models
declare -A F=([bf16]=model-bf16.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
UP="GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=-1"; S49="GQZ_FA_PB_MAX=-1"
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  echo "== exactness"; a=(-f C1p.txt -c 2048 -b 2048 -ub 512 --chunks 1 -ngl 99)
  for f in q15_q6 q15_q4km bf16; do env $UP $PP -m ${F[$f]} "${a[@]}" --kl-divergence-base $O/c.kld > $O/kl_${f}_base.log 2>&1; rc=$?; echo "$f base exit $rc"
    $PP -m ${F[$f]} "${a[@]}" --kl-divergence-base $O/c.kld --kl-divergence > $O/kl_${f}_new.log 2>&1; rc=$?; echo "$f new exit $rc: $(grep -E 'Mean    KLD|Maximum KLD|Minimum KLD|Same top' $O/kl_${f}_new.log | tr -s ' ' | tr '\n' ' ')"; done; rm -f $O/c.kld
  echo "== speed"; nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do for f in q15_q6 q15_q4km bf16; do
    for n in 512 2048 4000; do for v in "s49 $S49" "new X=1"; do set -- $v; c=$1; shift; l=${f}_${n}_${c}_r$r
      env "$@" $P -m ${F[$f]} --no-mmap -f C1p.txt -np $n -n 1 -c 4096 -ub 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?
      echo "$l: exit $rc, $(grep -E 'round [0-9]+ prompt' $O/$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done
    for v in "s49 $S49" "new X=1"; do set -- $v; c=$1; shift; l=${f}_gen_${c}_r$r
      env "$@" $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?
      echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done; done
  kill $M; echo AT_DONE
} 2>&1 | tee -a $O/run_at.log
