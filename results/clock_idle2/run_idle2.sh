#!/bin/bash
# PREDICTIONS I1-I3: idle periods without load, six rounds, with nvidia-smi at 4 Hz. GTX 1050 Ti. Code: commit in the log.
set -uo pipefail
W=~/compression/gguf-idle2; cd $W; O=results/clock_idle2; mkdir -p $O
PY=~/venv_gpu/bin/python
{ echo "$(date -u +%FT%TZ) idle2: commit $(cat COMMIT), $($PY --version), $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > $O/gpu_monitor_idle2.csv 2>&1 &
  MON=$!
  $PY clock_idle.py --idle-only --rounds 6 --probes 1500 --json $O/trials.json > $O/trials.out 2>&1; echo "$(date -u +%T) idle2 exit $?"
  kill $MON
  echo "$(date -u +%FT%TZ) $(nvidia-smi --query-gpu=display_mode,display_active --format=csv,noheader)"
  echo IDLE2DONE
} 2>&1 | tee $O/run_idle2.log
