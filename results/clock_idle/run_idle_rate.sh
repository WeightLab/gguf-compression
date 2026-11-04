#!/bin/bash
# RESULTS section 22 (PREDICTIONS L1-L5, W1-W4): long waits and duty cycles (clock_idle.py), then clock_probe.py
# on Llama-3.2-1B and Llama-3.1-8B, IQ4_XS and Q8_0 (B = 256), plain and with keep-alive, five rounds alternating.
# GTX 1050 Ti. Code: this repo at the commit in the log.
set -uo pipefail
W=~/compression/gguf-clock3; cd $W; O=results/clock_idle; mkdir -p $O
PY=~/venv_gpu/bin/python
for f in Llama-3.2-1B-Instruct-IQ4_XS Llama-3.2-1B-Instruct-Q8_0; do [ -f /tmp/${f}_B256.gqz ] || cp /mnt/f/gqz_ctl/${f}_B256.gqz /tmp/; done
src() { case $1 in 1B_*) echo /tmp/Llama-3.2-1B-Instruct-${1#1B_}_B256.gqz;; 8B_*) echo ~/compression/gguf-models/models/packed/Meta-Llama-3.1-8B-Instruct-${1#8B_}_B256.gqz;; esac; }
stem() { case $1 in 1B_*) echo Llama-3.2-1B-Instruct-${1#1B_};; 8B_*) echo Meta-Llama-3.1-8B-Instruct-${1#8B_};; esac; }
sha() { grep -hE "models/$1.gguf$" ~/compression/gguf-models-ctl/model_sha256.txt ~/compression/gguf-models/model_sha256.txt 2>/dev/null | head -1 | cut -c1-64; }
log=$O/run_idle_rate.log
one() {  # tag model options...
  local tag=$1 m=$2; shift 2
  $PY clock_probe.py $(src $m) restored.gguf --json $O/$tag.json "$@" > $O/$tag.out 2>&1
  local got; got=$(sha256sum restored.gguf | cut -c1-64)
  [ -f $O/weights_$m.json ] || $PY -c "
import json, gguf_read as g
d = g.read('restored.gguf'); q = [t for t in d['tensors'] if t['type_name'] != 'F32']
json.dump({'quantized_weights': sum(t['n'] for t in q), 'quantized_bytes': sum(t['nbytes'] for t in q)}, open('$O/weights_$m.json', 'w'))"
  echo "$(date -u +%T) $tag $([ -n "$(sha $(stem $m))" ] && [ "$(sha $(stem $m))" = "$got" ] && echo IDENTICAL || echo "DIFFERENT (or no reference sha)") $(tail -1 $O/$tag.out | sed 's|.*: ||')"
}
{ echo "$(date -u +%FT%TZ) clock idle + rate: commit $(cat COMMIT), $($PY --version), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > $O/gpu_monitor_idle.csv 2>&1 &
  MON=$!
  $PY clock_idle.py --rounds 2 --json $O/trials.json > $O/trials.out 2>&1; echo "$(date -u +%T) idle exit $?"
  for r in 1 2 3 4 5; do
    for m in 1B_IQ4_XS 8B_IQ4_XS 1B_Q8_0 8B_Q8_0; do
      one r${r}_${m}_plain $m
      one r${r}_${m}_keep $m --keepalive
    done
  done
  kill $MON; rm -f restored.gguf
  echo IDLERATEDONE
} 2>&1 | tee $log
