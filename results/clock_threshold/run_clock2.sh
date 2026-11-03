#!/bin/bash
# RESULTS section 20 (PREDICTIONS T1-T5): the driver's clock thresholds (clock_threshold.py) and the IQ4_XS gap
# (clock_probe.py, Llama-3.2-1B and Llama-3.1-8B IQ4_XS, B = 256), GTX 1050 Ti. Code: this repo at the commit in the log.
set -uo pipefail
W=~/compression/gguf-clock2; cd $W; O=results/clock_threshold; mkdir -p $O
PY=~/venv_gpu/bin/python
ONE=/tmp/Llama-3.2-1B-Instruct-IQ4_XS_B256.gqz; [ -f $ONE ] || cp /mnt/f/gqz_ctl/Llama-3.2-1B-Instruct-IQ4_XS_B256.gqz $ONE
EIGHT=~/compression/gguf-models/models/packed/Meta-Llama-3.1-8B-Instruct-IQ4_XS_B256.gqz
sha() { grep -hE "models/$1.gguf$" ~/compression/gguf-models-ctl/model_sha256.txt ~/compression/gguf-models/model_sha256.txt 2>/dev/null | head -1 | cut -c1-64; }
log=$O/run_clock2.log
one() {  # tag container stem options...
  local tag=$1 src=$2 stem=$3; shift 3
  $PY clock_probe.py $src restored.gguf --json $O/$tag.json "$@" > $O/$tag.out 2>&1
  local got; got=$(sha256sum restored.gguf | cut -c1-64)
  echo "$(date -u +%T) $tag $([ -n "$(sha $stem)" ] && [ "$(sha $stem)" = "$got" ] && echo IDENTICAL || echo "DIFFERENT (or no reference sha: '$(sha $stem)')") $(tail -1 $O/$tag.out | sed 's|.*: ||')"
}
{ echo "$(date -u +%FT%TZ) clock thresholds + IQ4_XS: commit $(cat COMMIT), $($PY --version), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > $O/gpu_monitor_clock2.csv 2>&1 &
  MON=$!
  $PY clock_threshold.py --rounds 3 --json $O/trials.json > $O/trials.out 2>&1; echo "$(date -u +%T) thresholds exit $?"
  for r in 1 2 3; do
    one r${r}_1B_plain $ONE Llama-3.2-1B-Instruct-IQ4_XS
    one r${r}_8B_plain $EIGHT Meta-Llama-3.1-8B-Instruct-IQ4_XS
    one r${r}_8B_keep $EIGHT Meta-Llama-3.1-8B-Instruct-IQ4_XS --keepalive
    one r${r}_1B_keep $ONE Llama-3.2-1B-Instruct-IQ4_XS --keepalive
  done
  kill $MON; rm -f restored.gguf
  echo CLOCK2DONE
} 2>&1 | tee $log
