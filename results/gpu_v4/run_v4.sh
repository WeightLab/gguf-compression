#!/bin/bash
# RESULTS section 23 (PREDICTIONS V1-V6): kernels v4 candidates on the GTX 1050 Ti. Tests with the cupy backend, the
# bench (gpu_v4_bench.py) on Llama-3.2-1B and Llama-3.1-8B containers, then the GPU mutants. Code: the commit in the log.
set -uo pipefail
W=~/compression/gguf-v4; cd $W; O=results/gpu_v4; mkdir -p $O
PY=~/venv_gpu/bin/python
P=~/compression/gguf-models/models/packed
for f in Llama-3.2-1B-Instruct-IQ4_XS Llama-3.2-1B-Instruct-Q8_0; do [ -f /tmp/${f}_B256.gqz ] || cp /mnt/f/gqz_ctl/${f}_B256.gqz /tmp/; done
log=$O/run_v4.log
{ echo "$(date -u +%FT%TZ) kernels v4: commit $(cat COMMIT), $($PY --version), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > $O/gpu_monitor_v4.csv 2>&1 &
  MON=$!
  GQZ_BACKEND=cupy $PY -m pytest -q -p no:cacheprovider test_gpu_decode.py > $O/tests_cupy.txt 2>&1; echo "$(date -u +%T) tests exit $? $(tail -1 $O/tests_cupy.txt)"
  $PY gpu_v4_bench.py /tmp/Llama-3.2-1B-Instruct-Q8_0_B256.gqz /tmp/Llama-3.2-1B-Instruct-IQ4_XS_B256.gqz \
    $P/Meta-Llama-3.1-8B-Instruct-Q8_0_B256.gqz $P/Meta-Llama-3.1-8B-Instruct-IQ4_XS_B256.gqz $P/Meta-Llama-3.1-8B-Instruct-IQ4_XS_B64.gqz \
    $P/Meta-Llama-3.1-8B-Instruct-Q4_K_M_B256.gqz $P/Meta-Llama-3.1-8B-Instruct-Q6_K_B256.gqz \
    --tmp /tmp/restored_bench.gguf --json $O/bench.json > $O/bench.out 2>&1; echo "$(date -u +%T) bench exit $?"
  rm -f /tmp/restored_bench.gguf
  GQZ_BACKEND=cupy $PY mutants_gpu.py > $O/mutants_gtx1050ti.txt 2>&1; echo "$(date -u +%T) mutants exit $?"
  kill $MON
  echo V4DONE
} 2>&1 | tee $log
