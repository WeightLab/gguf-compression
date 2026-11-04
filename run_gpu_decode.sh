#!/bin/bash
# GPU decoder on every section-10 container (RESULTS.md section 11), with the first kernels (pinned 2026-11-04, when the default became v5). Usage: ./run_gpu_decode.sh TAG [backend] [device]
# TAG names the device in the result files (e.g. pocl, gtx1050ti). Pass 1 times the decode; pass 2 adds
# --check-cpu (each tensor also decoded by gguf_pack.py and compared). The restored file is overwritten
# at each run (models/packed/gpu_restored.gguf, ignored by git) and checked by SHA-256 against the original.
set -uo pipefail
tag=$1; be=${2:-opencl}; dev=${3:-0}
py=${PY:-.venv/bin/python}
mkdir -p results/gpu_decode
out=models/packed/gpu_restored.gguf
log=results/gpu_decode/run_$tag.log
{
  echo "$(date -u +%FT%TZ), commit $(git log -1 --format=%h)$(git diff --quiet HEAD -- gpu_kernels.py gpu_decode.py 2>/dev/null && git ls-files --error-unmatch gpu_kernels.py >/dev/null 2>&1 || echo ' + uncommitted gpu_kernels.py/gpu_decode.py, committed with these results'), $(uname -srm), $($py --version), backend $be device $dev"
  for stem in Llama-3.2-1B-Instruct-Q8_0 Llama-3.2-1B-Instruct-Q6_K Llama-3.2-1B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-IQ4_XS bitnet_b1_58-large-TQ2_0; do
    for B in 64 256; do
      gqz=models/packed/${stem}_B$B.gqz
      for pass in time check; do
        flag=; [ $pass = check ] && flag=--check-cpu
        echo "cmd: $py gpu_decode.py $gqz $out --backend $be --device $dev --kernels 1 $flag --json results/gpu_decode/${tag}_${stem}_B${B}_$pass.json"
        /usr/bin/time -f "$pass: %e s wall, peak RSS %M KB" $py gpu_decode.py $gqz $out --backend $be --device $dev --kernels 1 $flag --json results/gpu_decode/${tag}_${stem}_B${B}_$pass.json | grep -E '"kernel_s"|"wall_s"|all_equal|backend'
        a=$(sha256sum models/$stem.gguf | cut -d' ' -f1); b=$(sha256sum $out | cut -d' ' -f1)
        echo "$stem B=$B $pass: sha256 original $a restored $b $([ $a = $b ] && echo IDENTICAL || echo DIFFERENT)"
      done
    done
  done
  echo GPUDONE
} 2>&1 | tee $log
