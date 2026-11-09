#!/bin/bash
# PREDICTIONS BQ1-BQ4. llama.cpp's MoE expert cache (--moe-cache-mib, -cmoe) on OLMoE, against our layer ladder of section 75.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-p]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen70; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
tok() { local l=$1 e=$2 m=$3; shift 3
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/mem_$l.csv 2>&1 & local M=$!
  env $e $P -m $m -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?; kill $M
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), load_ms $(grep -m1 load_ms $O/tok_$l.out | cut -d' ' -f2), max mem $(sort -n $O/mem_$l.csv | tail -1) MiB, prompt $(grep -m1 -E 'round 1 prompt_ms' $O/tok_$l.out | sed -E 's/.*prompt_ms ([0-9.]+).*/\1/') ms, gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(free -g | awk '/Mem/ {print "RAM total", $2, "GiB, available", $7, "GiB"}')"
  avail=$(free -g | awk '/Mem/ {print $7}'); LM=(); [ "$avail" -ge 20 ] && LM=(-lm none); echo "BF16 load mode: ${LM[*]:-mmap (default)} (available $avail GiB)"
  for r in 1 2; do
    tok plain_ngl5_r$r "" olmoe-bf16.gguf -ngl 5
    tok x3_ngl7_r$r "$L" olmoe-idx8.gguf -ngl 7
    for c in 1024 2048 2560; do tok cache${c}_r$r "" olmoe-bf16.gguf -ngl 99 -cmoe --moe-cache-mib $c "${LM[@]}"; done
    tok q4_ngl10_r$r "" olmoe-Q4_K_M.gguf -ngl 10
    tok q4_cache2048_r$r "" olmoe-Q4_K_M.gguf -ngl 99 -cmoe --moe-cache-mib 2048 -lm none
  done
  echo BQ_DONE
} 2>&1 | tee -a $O/run_bq.log
