#!/bin/bash
# PREDICTIONS M1-M7: weights decoded during inference in llama.cpp. Desktop, CUDA build. LC = its bin directory, W = a scratch directory holding C1p.txt, model-bf16.gguf and
# model-f16.gguf; PY = a python with numpy and zstandard; REPO = a copy of this repo. Eval = log timestamp of "seconds per pass" less that of "calculating perplexity".
set -uo pipefail
LC=${LC:?}; W=${W:?}; PY=${PY:?}; REPO=${REPO:?}; COMMIT=${COMMIT:?}; O=$W/results; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
R=5; R1=3
args512=(-f C1p.txt -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99)
args1=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
ts() { grep -m1 "$2" "$1" | cut -d' ' -f1; }
ev() { local a b; a=$(ts "$1" 'calculating perplexity'); b=$(ts "$1" 'seconds per pass'); awk -v A="$a" -v B="$b" 'function s(x,p){split(x,p,".");return p[1]*60+p[2]+p[3]/1000} BEGIN{printf "%.3f", s(B)-s(A)}'; }
# one run, with its own monitor: label, env assignments in LIVE, the model, then llama-perplexity's arguments
run() { local label=$1 live=$2 m=$3; shift 3; local log=$O/$label.log mon=$O/$label.gpu.csv
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,pstate --format=csv,noheader,nounits -lms 200 > $mon 2>&1 & local M=$!
  sleep 0.5
  env $live /usr/bin/time -v $LC/llama-perplexity -m "$m" "$@" > $log 2>&1; local rc=$?
  kill $M; wait $M 2>/dev/null
  echo "$label: exit $rc, eval $(ev $log) s, peak memory.used $(awk -F, '{gsub(/ /,"",$5); if($5+0>m)m=$5+0}END{print m}' $mon) MiB, max sm clock $(awk -F, '{if($2+0>m)m=$2+0}END{print m}' $mon) MHz, elapsed $(grep 'Elapsed (wall' $log | awk '{print $NF}'), peak RSS $(grep 'Maximum resident' $log | awk '{print $NF}') kB, $(grep -o 'GQZ2 live: [0-9]* tensors kept.*' $log), $(grep -o 'GQZ2 live: [0-9]* layer decodes.*' $log), $(grep -o 'share a slot of [0-9.]* MiB' $log), $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $log)"
}
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active,memory.total --format=csv,noheader); $(lscpu | grep 'Model name' | sed 's/.*: *//'); text sha256 $(sha256sum C1p.txt | cut -c1-16)"
  for f in bf16 f16; do
    g=model-$f.gguf; z=$f.gqz
    if [ ! -f $z ]; then $PY $REPO/gguf_pack.py pack $g $z --block 256 > $O/pack_$f.log 2>&1; rc=$?; echo "pack $f: exit $rc, $(stat -c %s $g) -> $(stat -c %s $z) bytes"; fi
    $LC/llama-gqz-unpack $z r.gguf 4 > /dev/null; rc=$?; echo "$f restored: exit $rc, $(cmp -s r.gguf $g && echo IDENTICAL || echo DIFFERENT)"; rm -f r.gguf
    # logits and the check
    for b in 512 1; do
      a=args$b[@]
      run ${f}_b${b}_ref "X=1" $g "${!a}" --load-mode none --kl-divergence-base base.kld
      run ${f}_b${b}_live1_check "LLAMA_GQZ_LIVE=1 LLAMA_GQZ_GPU_CHECK=1" $z "${!a}" --kl-divergence-base c.kld; echo "${f} b$b live 1 check: logits $(cmp -s base.kld c.kld && echo identical || echo DIFFERENT), $(grep -c 'differs' $O/${f}_b${b}_live1_check.log) differing"
      run ${f}_b${b}_live2_logits "LLAMA_GQZ_LIVE=2" $z "${!a}" --kl-divergence-base c.kld; echo "${f} b$b live 2: logits $(cmp -s base.kld c.kld && echo identical || echo DIFFERENT)"
      rm -f base.kld c.kld
    done
    # times, modes in turn
    for r in $(seq 1 $R); do
      run ${f}_b512_gguf_r$r "X=1" $g "${args512[@]}" --load-mode none
      run ${f}_b512_gqz_r$r "X=1" $z "${args512[@]}"
      run ${f}_b512_live1_r$r "LLAMA_GQZ_LIVE=1" $z "${args512[@]}"
      run ${f}_b512_live2_r$r "LLAMA_GQZ_LIVE=2" $z "${args512[@]}"
    done
    for r in $(seq 1 $R1); do
      run ${f}_b1_gguf_r$r "X=1" $g "${args1[@]}" --load-mode none
      run ${f}_b1_live1_r$r "LLAMA_GQZ_LIVE=1" $z "${args1[@]}"
    done
    run ${f}_b512_live1_timed "LLAMA_GQZ_LIVE=1 LLAMA_GQZ_LIVE_TIME=1" $z "${args512[@]}"
    run ${f}_b1_live1_timed "LLAMA_GQZ_LIVE=1 LLAMA_GQZ_LIVE_TIME=1" $z "${args1[@]}"
  done
  echo LIVEDONE
} 2>&1 | tee $O/run_live.log
