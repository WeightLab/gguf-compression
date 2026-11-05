#!/bin/bash
# PREDICTIONS P1-P4: overflow to the CPU. As run_idx8.sh. The first run used 2 rounds, too few for the noise found; the second ROUNDS=5 OUT=results5.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/${OUT:-results4}; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
g=model-bf16.gguf; i=model-idx8.gguf
a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4)
ev() { local a b; a=$(grep -m1 'calculating perplexity' "$1" | cut -d' ' -f1); b=$(grep -m1 'seconds per pass' "$1" | cut -d' ' -f1); awk -v A="$a" -v B="$b" 'function s(x,p){split(x,p,".");return p[1]*60+p[2]+p[3]/1000} BEGIN{printf "%.3f", s(B)-s(A)}'; }
run() { local label=$1 live=$2 m=$3; shift 3; local log=$O/$label.log mon=$O/$label.gpu.csv
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,pstate --format=csv,noheader,nounits -lms 100 > $mon 2>&1 & local M=$!
  sleep 0.5
  env $live /usr/bin/time -v $LC/llama-perplexity -m "$m" "$@" > $log 2>&1; local rc=$?
  kill $M; wait $M 2>/dev/null
  echo "$label: exit $rc, eval $(ev $log) s, peak memory.used $(awk -F, '{if($5+0>m)m=$5+0}END{print m}' $mon) MiB, median memory.used during eval $(awk -F, '{print $5+0}' $mon | sort -n | awk '{v[NR]=$1}END{print v[int((NR+1)/2)]}') MiB, elapsed $(grep 'Elapsed (wall' $log | awk '{print $NF}'), peak RSS $(grep 'Maximum resident' $log | awk '{print $NF}') kB, $(grep -o 'offloaded [0-9]*/[0-9]* layers' $log | head -1), $(grep -o 'idx8 live: [0-9]* tensors kept.*' $log), $(grep -o 'GQZ2 live: [0-9]* layer decodes.*' $log | head -1), $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $log)"
}
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(lscpu | grep 'Model name' | sed 's/.*: *//')"
  [ "${ROUNDS:-2}" = 2 ] && for n in 14 0; do
    run ref$n "X=1" $g "${a[@]}" -ngl $n --load-mode none --kl-divergence-base b.kld
    run slot${n}_logits "LLAMA_GQZ_LIVE=1" $i "${a[@]}" -ngl $n --kl-divergence-base c.kld; echo "ngl $n slot: logits $(cmp -s b.kld c.kld && echo identical || echo DIFFERENT)"
  done
  rm -f b.kld c.kld
  for r in $(seq 1 ${ROUNDS:-2}); do for n in 99 21 14 7 0; do
    run n${n}_gguf_r$r "X=1" $g "${a[@]}" -ngl $n --load-mode none
    run n${n}_slot_r$r "LLAMA_GQZ_LIVE=1" $i "${a[@]}" -ngl $n
    run n${n}_fused_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" $i "${a[@]}" -ngl $n
  done; done
  echo NGLDONE
} 2>&1 | tee $O/run_ngl.log
