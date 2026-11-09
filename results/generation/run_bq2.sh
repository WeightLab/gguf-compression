#!/bin/bash
# PREDICTIONS BQ1-BQ3 (rerun). llama.cpp's MoE expert cache (--moe-cache-mib with -cmoe) on OLMoE, with llama-batched-bench.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-p]2?.sh|run_bm[78]?.sh|run_bq.sh|llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen71; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
bb() { local l=$1 e=$2 m=$3; shift 3
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/mem_$l.csv 2>&1 & local M=$!
  env $e $BB -m $m -c 1024 -npp 512 -ntg 128 -npl 1 -fa on "$@" > $O/bb_$l.out 2> $O/bb_$l.err; local rc=$?; kill $M
  echo "bb $l: exit $rc, max mem $(sort -n $O/mem_$l.csv | tail -1) MiB, $(grep -E '^\|\s+512' $O/bb_$l.out | tr -s ' ' | cut -c1-200) $(grep -m1 -i -E 'error|unknown|invalid' $O/bb_$l.err | cut -c1-120)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(free -g | awk '/Mem/ {print "RAM total", $2, "GiB, available", $7, "GiB"}')"
  echo "columns: | PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |"
  avail=$(free -g | awk '/Mem/ {print $7}'); LM=(); [ "$avail" -ge 20 ] && LM=(-lm none); echo "BF16 cache load mode: ${LM[*]:-mmap (default)} (available $avail GiB)"
  for r in 1 2; do
    bb plain_ngl5_r$r "" olmoe-bf16.gguf -ngl 5
    bb x3_ngl7_r$r "$L" olmoe-idx8.gguf -ngl 7
    for c in 1024 2048 2560; do bb cache${c}_r$r "" olmoe-bf16.gguf -ngl 99 -cmoe --moe-cache-mib $c "${LM[@]}"; done
    bb q4_ngl10_r$r "" olmoe-Q4_K_M.gguf -ngl 10
    bb q4_cache2048_r$r "" olmoe-Q4_K_M.gguf -ngl 99 -cmoe --moe-cache-mib 2048 -lm none
  done
  echo BQ2_DONE
} 2>&1 | tee -a $O/run_bq2.log
