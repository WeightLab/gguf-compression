#!/bin/bash
# Timing repeats for an A/B of kernel versions (RESULTS.md section 16): R rounds; in each round every container
# runs once per version, versions alternating. Timing passes only (correctness: run_gpu_remote.sh).
#   PY=~/venv_gpu/bin/python TAG=x BACKEND=cupy KERNELS="2 3" R=5 ./run_gpu_repeats.sh
set -uo pipefail
PY=${PY:-python3}; TAG=${TAG:?}; BACKEND=${BACKEND:-cupy}; KERNELS=${KERNELS:-"2 3"}; R=${R:-5}
STEMS=${STEMS:-Llama-3.2-1B-Instruct-Q8_0 Llama-3.2-1B-Instruct-Q6_K Llama-3.2-1B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-IQ4_XS bitnet_b1_58-large-TQ2_0}
mkdir -p results/repeats
log=results/repeats/run_$TAG.log
{
  echo "$(date -u +%FT%TZ) tag $TAG backend $BACKEND kernels $KERNELS rounds $R, code from commit ${COMMIT:-unknown}, $(uname -srm), $($PY --version)"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu --format=csv -l 1 > results/repeats/gpu_monitor_$TAG.csv 2>&1 &
    MON=$!
  fi
  for r in $(seq 1 $R); do
    for stem in $STEMS; do
      want=$(grep -E "^[0-9a-f]{64}  models/$stem.gguf" model_sha256.txt | cut -c1-64)
      for B in 64 256; do
        for kv in $KERNELS; do
          out=results/repeats/${TAG}_${stem}_B${B}_v${kv}_r$r.json
          $PY gpu_decode.py packed/${stem}_B$B.gqz restored.gguf --backend $BACKEND --kernels $kv --json $out > /dev/null
          got=$(sha256sum restored.gguf | cut -c1-64)
          echo "$(date -u +%T) r$r $stem B=$B v$kv $([ "$want" = "$got" ] && echo IDENTICAL || echo DIFFERENT)"
        done
      done
    done
  done
  [ -n "${MON:-}" ] && kill $MON
  echo REPEATSDONE
} 2>&1 | tee $log
