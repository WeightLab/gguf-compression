#!/bin/bash
# PREDICTIONS I4-I5. Intel box, OpenCL. Run from a copy of the repo with COMMIT, PK = directory of the bitnet-large containers, PY = python with pyopencl, PT = directory with pytest (pip --target).
set -uo pipefail
PY=${PY:?}; PK=${PK:?}; PT=${PT:?}; O=results/gpu_restore_intel; TMP=/tmp/r_intel.gguf
want=$(grep -E 'bitnet_b1_58-large-TQ2_0.gguf$' results/gpu_restore/sha256.txt | cut -c1-64); s=bitnet_b1_58-large-TQ2_0
{ echo "$(date -u +%FT%TZ) commit $(cat COMMIT), $($PY --version), $(lscpu | grep 'Model name' | sed 's/  */ /g'), $(clinfo 2>/dev/null | grep -m1 -E 'Device Name' | sed 's/  */ /g'), $(clinfo 2>/dev/null | grep -m1 'Driver Version' | sed 's/  */ /g'), free $(free -m | awk '/Mem/{print $7}') MiB"
  PYTHONPATH=$PT $PY -m pytest -q -p no:cacheprovider test_gpu_decode.py -k 'v3 or v5' > $O/tests.txt 2>&1; rc=$?; echo "$(date -u +%T) tests v3, v5: exit $rc: $(tail -1 $O/tests.txt)"
  for r in 1 2 3; do for B in 256 64; do vs="3 5"; [ $((r % 2)) = 0 ] && vs="5 3"; for v in $vs; do
    out=$O/${s}_B${B}_v${v}_r$r.json
    $PY gpu_decode.py $PK/${s}_B$B.gqz $TMP --backend opencl --kernels $v --json $out > /dev/null 2> $O/last.err; rc=$?; got=$(sha256sum $TMP | cut -c1-64); rm -f "$TMP"
    echo "$(date -u +%T) B=$B v$v round $r: exit $rc, $([ "$got" = "$want" ] && echo IDENTICAL || echo "DIFFERENT $got"), $($PY -c "import json;d=json.load(open('$out'));print('kernel_s %.4f'%d['kernel_s'])" 2>/dev/null)"
    [ $rc = 0 ] || tail -3 $O/last.err
  done; done; done
  rm -f $O/last.err; echo INTELDONE
} 2>&1 | tee $O/run_intel.log
