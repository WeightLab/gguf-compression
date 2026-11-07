#!/bin/bash
# The fused shuffles in the build for 5 architectures: exact on the GTX 1050 Ti, and only sm_61's kernel has them.
set -uo pipefail
W=${W:?}; COMMIT=${COMMIT:?}; SRC=${SRC:?}; CL=$W/clean; O=$W/gen41; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
D=$SRC/ggml/src/ggml-cuda
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT"; for f in idx8-kernels.inc idx8-live.cu; do cp $D/$f $CL/ggml/src/ggml-cuda/; done
  cmake --build $CL/build-cuda --target llama-gqz-prof -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1; CB=$CL/build-cuda/bin
  cuobjdump -sass -fun fused_mmvf_idx8_v3g16 $CB/libggml-cuda.so.0 2>/dev/null > $O/sass.txt
  python3 - $O/sass.txt <<'PY'
import re, sys
with open(sys.argv[1]) as f:
    for sec in re.split(r"(?=\n\s*Fatbin (?:elf|ptx) code:)", f.read()):
        a = re.search(r"arch = (\S+)", sec)
        if a and "/*" in sec:
            print(a[1], "shuffle instructions (SHFL):", len(re.findall(r"\bSHFL\b", sec)), "barriers (BAR):", len(re.findall(r"\bBAR\.SYNC\b|\bWARPSYNC\b|\bBAR\b", sec)), "instructions:", len(re.findall(r"/\*[0-9a-f]{4,}\*/", sec)))
PY
  LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$CB:$LD_LIBRARY_PATH $CB/llama-gqz-prof -m model-f16n-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk.out 2> $O/chk.err; rc=$?; echo "check: exit $rc, $(grep -c IDX8_CHECK $O/chk.err) tensors, $(grep IDX8_CHECK $O/chk.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"
  echo AO_DONE
} 2>&1 | tee -a $O/run_ao.log
