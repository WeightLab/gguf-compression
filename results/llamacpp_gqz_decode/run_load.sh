#!/bin/bash
# PREDICTIONS L1-L6: GQZ2 decoded by GPU kernels inside llama.cpp. Desktop, CUDA build (LC = its bin directory), W = a scratch directory holding C1p.txt,
# PK/PK16 = containers, SHA = recorded sha256. The .gguf files are restored from the containers first (CPU decoder) and checked.
set -uo pipefail
LC=${LC:?}; W=${W:?}; PK=${PK:?}; PK16=${PK16:?}; SHA=${SHA:?}; COMMIT=${COMMIT:?}; T=$W/C1p.txt; O=$W/results; mkdir -p $O
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
sha() { grep -E "  (models/)?$1.gguf$" $SHA | head -1 | cut -c1-64; }
C=(-f $T -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99)
fields() { echo "peak RSS $(grep 'Maximum resident' $1 | awk '{print $NF}') kB, elapsed $(grep 'Elapsed (wall' $1 | awk '{print $NF}'), $(grep -o 'GQZ2: [0-9]* of them on the GPU.*' $1), $(grep -o '[0-9]* coded tensors decoded in [0-9.]* ms' $1), $(grep -o 'offloaded [0-9]*/[0-9]* layers' $1)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active --format=csv,noheader); text sha256 $(sha256sum $T | cut -c1-16)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,pstate --format=csv -lms 250 > $O/gpu_monitor.csv 2>&1 &
  MON=$!
  for s in Llama-3.2-1B-Instruct-Q8_0 Llama-3.2-1B-Instruct-Q6_K Llama-3.2-1B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-IQ4_XS bitnet_b1_58-large-TQ2_0 16_bitnet-2b4t-tq2_0 16_model-bf16; do
    n=${s#16_}; d=$PK; [ "$n" != "$s" ] && d=$PK16; z=$d/${s}_B256.gqz; g=$W/$n.gguf
    rm -f "$g"; $LC/llama-gqz-unpack $z $g 4 > /dev/null; rc=$?; got=$(sha256sum $g | cut -c1-64); echo "$n restored: exit $rc, $([ "$got" = "$(sha $n)" ] && echo IDENTICAL || echo "DIFFERENT $got")"
    /usr/bin/time -v $LC/llama-perplexity -m $g "${C[@]}" --load-mode none --kl-divergence-base $W/base.kld > $O/${n}_gguf_ref.log 2>&1; rc=$?; echo "$n reference .gguf: exit $rc, $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $O/${n}_gguf_ref.log)"
    LLAMA_GQZ_GPU_CHECK=1 /usr/bin/time -v $LC/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/c.kld > $O/${n}_check.log 2>&1; rc=$?
    echo "$n gqz GPU with check: exit $rc, logits $(cmp -s $W/base.kld $W/c.kld && echo identical || echo DIFFERENT), $(fields $O/${n}_check.log)"
    for r in 1 2 3 4 5; do
      /usr/bin/time -v $LC/llama-perplexity -m $g "${C[@]}" --load-mode none > $O/${n}_gguf_r$r.log 2>&1; rc=$?; echo "$n round $r gguf: exit $rc, $(fields $O/${n}_gguf_r$r.log)"
      /usr/bin/time -v $LC/llama-perplexity -m $z "${C[@]}" > $O/${n}_gpu_r$r.log 2>&1; rc=$?; echo "$n round $r gqz GPU: exit $rc, $(fields $O/${n}_gpu_r$r.log)"
      LLAMA_GQZ_NOGPU=1 /usr/bin/time -v $LC/llama-perplexity -m $z "${C[@]}" > $O/${n}_cpu_r$r.log 2>&1; rc=$?; echo "$n round $r gqz CPU: exit $rc, $(fields $O/${n}_cpu_r$r.log)"
    done
    LLAMA_GQZ_NOGPU=1 /usr/bin/time -v $LC/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/c2.kld > $O/${n}_cpu_logits.log 2>&1; rc=$?; echo "$n gqz CPU logits: exit $rc, $(cmp -s $W/base.kld $W/c2.kld && echo identical || echo DIFFERENT)"
    rm -f "${W:?}/base.kld" "${W:?}/c.kld" "${W:?}/c2.kld" "$g"
  done
  kill $MON
  echo LOADDONE
} 2>&1 | tee $O/run_load.log
