# RESULTS section 19 (PREDICTIONS K1-K6): SM clock around the v3 kernels, Llama-3.2-1B and Llama-3.1-8B Q8_0
# (B = 256), GTX 1050 Ti. Code: this repo at the commit named in the log, plus clock_probe.py (sha256 in the log).
set -uo pipefail
W=~/compression/gguf-clock; cd $W; mkdir -p results
PY=~/venv_gpu/bin/python
ONE=/tmp/Llama-3.2-1B-Instruct-Q8_0_B256.gqz; [ -f $ONE ] || cp /mnt/f/gqz_ctl/Llama-3.2-1B-Instruct-Q8_0_B256.gqz $ONE
EIGHT=~/compression/gguf-models/models/packed/Meta-Llama-3.1-8B-Instruct-Q8_0_B256.gqz
sha() { grep -E "models/$1.gguf$" ~/compression/gguf-models-ctl/model_sha256.txt | cut -c1-64; }
log=results/run_clock.log
one() {  # tag container stem options...
  local tag=$1 src=$2 stem=$3; shift 3
  $PY clock_probe.py $src restored.gguf --json results/$tag.json "$@" > results/$tag.out 2>&1
  local got; got=$(sha256sum restored.gguf | cut -c1-64)
  echo "$(date -u +%T) $tag $([ "$(sha $stem)" = "$got" ] && echo IDENTICAL || echo DIFFERENT) $(tail -1 results/$tag.out | sed 's|.*: ||')"
}
{ echo "$(date -u +%FT%TZ) clock probe: commit $COMMIT, clock_probe.py sha256 $(sha256sum clock_probe.py | cut -c1-64), $($PY --version), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 250 > results/gpu_monitor_clock.csv 2>&1 &
  MON=$!
  $PY clock_probe.py --calibrate --json results/calibrate.json && echo "$(date -u +%T) calibrate done"
  for r in 1 2 3; do
    one r${r}_1B_plain $ONE Llama-3.2-1B-Instruct-Q8_0
    one r${r}_8B_plain $EIGHT Meta-Llama-3.1-8B-Instruct-Q8_0
    one r${r}_1B_gap $ONE Llama-3.2-1B-Instruct-Q8_0 --gap 0.8
    one r${r}_8B_keep $EIGHT Meta-Llama-3.1-8B-Instruct-Q8_0 --keepalive
    one r${r}_1B_keep $ONE Llama-3.2-1B-Instruct-Q8_0 --keepalive
  done
  one r4_1B_noprobe $ONE Llama-3.2-1B-Instruct-Q8_0 --no-probe
  one r4_8B_noprobe $EIGHT Meta-Llama-3.1-8B-Instruct-Q8_0 --no-probe
  $PY clock_probe.py --calibrate --json results/calibrate_end.json && echo "$(date -u +%T) calibrate_end done"
  kill $MON; rm -f restored.gguf
  echo CLOCKDONE
} 2>&1 | tee $log
