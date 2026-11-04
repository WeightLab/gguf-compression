#!/bin/bash
# RESULTS section 23, round 3 (PREDICTIONS V12-V15): diagnostic kernels through gpu_v5_bench.py. GTX 1050 Ti.
set -uo pipefail
W=~/compression/gguf-v6; cd $W; O=results/gpu_v4; mkdir -p $O
PY=~/venv_gpu/bin/python
P=~/compression/gguf-models/models/packed
log=$O/run_v6.log
{ echo "$(date -u +%FT%TZ) kernels v4 round 3: commit $(cat COMMIT), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > $O/gpu_monitor_v6.csv 2>&1 &
  MON=$!
  $PY gpu_v5_bench.py /tmp/Llama-3.2-1B-Instruct-Q8_0_B256.gqz /tmp/Llama-3.2-1B-Instruct-IQ4_XS_B256.gqz \
    $P/Meta-Llama-3.1-8B-Instruct-Q8_0_B256.gqz $P/Meta-Llama-3.1-8B-Instruct-IQ4_XS_B256.gqz \
    --variants diag_notile diag_notable diag_norefill diag_nothing decode5_32 \
    --tmp /tmp/restored_bench.gguf --json $O/bench3.json > $O/bench3.out 2>&1; rc=$?; echo "$(date -u +%T) bench exit $rc"
  rm -f /tmp/restored_bench.gguf
  kill $MON
  echo V6DONE
} 2>&1 | tee $log
