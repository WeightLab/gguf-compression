#!/bin/bash
# GPU decoder session on a remote machine (RESULTS.md section 13). Run from a folder holding the decoder's
# .py files, packed/*.gqz (section 10 containers) and model_sha256.txt:
#   PY=~/venv_gpu/bin/python TAG=gtx1050ti BACKEND=cupy [STEMS="stem ..."] [KERNELS="1 2"] ./run_gpu_remote.sh
# Writes results/: conditions, tests, a GPU monitor sampled once a second (nvidia-smi when present), and for
# each container a timing pass and a --check-cpu pass, with the restored file's SHA-256 against the record.
set -uo pipefail
PY=${PY:-python3}; TAG=${TAG:?}; BACKEND=${BACKEND:-cupy}
KERNELS=${KERNELS:-1}
STEMS=${STEMS:-Llama-3.2-1B-Instruct-Q8_0 Llama-3.2-1B-Instruct-Q6_K Llama-3.2-1B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-IQ4_XS bitnet_b1_58-large-TQ2_0}
mkdir -p results
log=results/run_$TAG.log
{
  echo "$(date -u +%FT%TZ) tag $TAG backend $BACKEND, code from commit ${COMMIT:-unknown}, $(uname -srm), $($PY --version)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv 2>/dev/null
  $PY -m pip freeze 2>/dev/null > results/pip_freeze_$TAG.txt
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu --format=csv -l 1 > results/gpu_monitor_$TAG.csv 2>&1 &
    MON=$!
  fi
  echo "tests: GQZ_BACKEND=$BACKEND $PY -m pytest -q test_gpu_decode.py test_gguf_pack.py"
  if $PY -c "import pytest" 2>/dev/null; then
    GQZ_BACKEND=$BACKEND $PY -m pytest -q -p no:cacheprovider test_gpu_decode.py test_gguf_pack.py 2>&1 | tail -3
  else
    echo "SKIP: pytest not installed in this environment, tests not run"
  fi
  for stem in $STEMS; do
    want=$(grep -E "^[0-9a-f]{64}  models/$stem.gguf" model_sha256.txt | cut -c1-64)
    for B in 64 256; do
      for pass in time check; do
        for kv in $KERNELS; do  # versions alternate within each container and pass
          flag=; [ $pass = check ] && flag=--check-cpu
          sfx=$pass; [ "$KERNELS" != 1 ] && sfx=v${kv}_$pass
          echo "$(date -u +%T) cmd: $PY gpu_decode.py packed/${stem}_B$B.gqz restored.gguf --backend $BACKEND --kernels $kv $flag --json results/${TAG}_${stem}_B${B}_$sfx.json"
          /usr/bin/time -f "$pass v$kv: %e s wall, peak RSS %M KB" $PY gpu_decode.py packed/${stem}_B$B.gqz restored.gguf --backend $BACKEND --kernels $kv $flag --json results/${TAG}_${stem}_B${B}_$sfx.json | grep -E '"kernel_s"|"wall_s"|all_equal|backend|Error'
          got=$(sha256sum restored.gguf | cut -c1-64)
          echo "$stem B=$B $pass v$kv: sha256 recorded $want restored $got $([ "$want" = "$got" ] && echo IDENTICAL || echo DIFFERENT)"
        done
      done
    done
  done
  [ -n "${MON:-}" ] && kill $MON
  echo REMOTEDONE
} 2>&1 | tee $log
