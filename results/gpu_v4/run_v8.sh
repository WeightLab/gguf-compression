#!/bin/bash
# RESULTS section 23, round 5 (PREDICTIONS V19-V21): tests, gpu_v5_bench.py with decode7, GPU mutants. GTX 1050 Ti.
set -uo pipefail
W=~/compression/gguf-v8; cd $W; O=results/gpu_v4; mkdir -p $O
PY=~/venv_gpu/bin/python
P=~/compression/gguf-models/models/packed
for f in Llama-3.2-1B-Instruct-IQ4_XS Llama-3.2-1B-Instruct-Q8_0; do [ -f /tmp/${f}_B256.gqz ] || cp /mnt/f/gqz_ctl/${f}_B256.gqz /tmp/; done
log=$O/run_v8.log
{ echo "$(date -u +%FT%TZ) kernels v4 round 5: commit $(cat COMMIT), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > $O/gpu_monitor_v8.csv 2>&1 &
  MON=$!
  GQZ_BACKEND=cupy $PY -m pytest -q -p no:cacheprovider test_gpu_decode.py > $O/tests_cupy_v8.txt 2>&1; rc=$?; echo "$(date -u +%T) tests exit $rc $(tail -1 $O/tests_cupy_v8.txt)"
  $PY gpu_v5_bench.py /tmp/Llama-3.2-1B-Instruct-Q8_0_B256.gqz /tmp/Llama-3.2-1B-Instruct-IQ4_XS_B256.gqz \
    $P/Meta-Llama-3.1-8B-Instruct-Q8_0_B256.gqz $P/Meta-Llama-3.1-8B-Instruct-IQ4_XS_B256.gqz $P/Meta-Llama-3.1-8B-Instruct-IQ4_XS_B64.gqz \
    --variants decode7_64 decode7_32 decode7_16r decode6_16 decode5_32 decode5_16r \
    --tmp /tmp/restored_bench.gguf --json $O/bench5.json > $O/bench5.out 2>&1; rc=$?; echo "$(date -u +%T) bench exit $rc"
  rm -f /tmp/restored_bench.gguf
  GQZ_BACKEND=cupy $PY mutants_gpu.py > $O/mutants_gtx1050ti_v8.txt 2>&1; rc=$?; echo "$(date -u +%T) mutants exit $rc"
  rm -f /tmp/restored_bench.gguf
  kill $MON
  echo V8DONE
} 2>&1 | tee $log
