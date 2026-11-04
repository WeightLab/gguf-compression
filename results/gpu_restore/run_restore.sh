#!/bin/bash
# PREDICTIONS R1-R7 and the GPU half of F3: whole restores with v3 and v5, alternating, on the GTX 1050 Ti. Run from a copy of the repo at commit COMMIT (file).
# O = result directory, BS = block sizes (second run, PREDICTIONS R9-R10: O=results/gpu_restore/run2 BS=256). PK = directory of the Llama-3.2-1B and bitnet-large containers, PK16 = directory of the 16_* containers, SHA = recorded sha256 file, PY = python with cupy.
set -uo pipefail
PY=${PY:?}; PK=${PK:?}; PK16=${PK16:?}; SHA=${SHA:?}; O=${O:-results/gpu_restore}; BS=${BS:-256 64}; mkdir -p $O
TMP=/tmp/restored_r.gguf
sha() { grep -E "  (models/)?$1.gguf$" $SHA | head -1 | cut -c1-64; }
{ echo "$(date -u +%FT%TZ) commit $(cat COMMIT), cupy $($PY -c 'import cupy;print(cupy.__version__)'), $($PY --version), $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active --format=csv -lms 500 > $O/gpu_monitor.csv 2>&1 &
  MON=$!
  GQZ_BACKEND=cupy $PY -m pytest -q -p no:cacheprovider test_gpu_decode.py > $O/tests_cupy.txt 2>&1; rc=$?; echo "$(date -u +%T) tests cupy exit $rc: $(tail -1 $O/tests_cupy.txt)"
  for r in 1 2 3; do
    for s in Llama-3.2-1B-Instruct-{Q8_0,Q6_K,Q4_K_M,IQ4_XS} bitnet_b1_58-large-TQ2_0 16_bitnet-2b4t-tq2_0 16_model-bf16; do
      want=$(sha ${s#16_})
      d=$PK; [ "${s:0:3}" = 16_ ] && d=$PK16
      for B in $BS; do
        # the order of v3 and v5 changes with the round
        vs="3 5"; [ $((r % 2)) = 0 ] && vs="5 3"
        for v in $vs; do
          flag=; [ $r = 1 ] && [ $v = 5 ] && flag=--check-cpu
          out=$O/${s}_B${B}_v${v}_r$r.json
          /usr/bin/time -f "%e s wall, peak RSS %M kB" $PY gpu_decode.py $d/${s}_B$B.gqz $TMP --backend cupy --kernels $v $flag --json $out > $O/last.out 2> $O/last.err; rc=$?
          got=$(sha256sum $TMP | cut -c1-64); rm -f $TMP
          echo "$(date -u +%T) $s B=$B v$v round $r: exit $rc, $([ "$got" = "$want" ] && echo IDENTICAL || echo "DIFFERENT $got") $flag, $(tail -1 $O/last.err)$($PY -c "import json;d=json.load(open('$out'));print(', kernel_s %.4f'%d['kernel_s'])" 2>/dev/null)"
          [ $rc = 0 ] || tail -5 $O/last.err
        done
      done
    done
  done
  GQZ_BACKEND=cupy $PY mutants_gpu.py > $O/mutants_gtx1050ti.txt 2>&1; rc=$?; echo "$(date -u +%T) mutants cupy exit $rc: $(grep -c ' caught' $O/mutants_gtx1050ti.txt) caught, $(grep -c MISSED $O/mutants_gtx1050ti.txt) missed"
  grep MISSED $O/mutants_gtx1050ti.txt
  rm -f $O/last.out $O/last.err
  kill $MON
  echo RESTOREDONE
} 2>&1 | tee $O/run_restore.log
