#!/bin/bash
# PREDICTIONS BL1-BL2. Measurement build with no exponent decode in v3g16_body (wrong output by design; timing floor only).
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-k]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen65; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "$l: exit $rc, gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cp $K $O/k.orig
  python3 - $K <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
i = s.index("static __device__ __forceinline__ void v3g16_body(")
a = s.index("            while (have < 16) {\n", i)
b = s.index("            #pragma unroll\n            for (int q = 0; q < 16; q += 8) {", a)
s = s[:a] + "            while (have < 16) row[have++] = 120;  // BL: no decode, a constant exponent (measurement only)\n" + s[b:]
open(p, "w").write(s)
print("nodecode applied")
PY
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_nodecode.log 2>&1; echo "build nodecode exit $?"; mkdir -p $A/nodecode; cp -a $LC/libggml-cuda.so* $A/nodecode/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build.log 2>&1; echo "build exit $?"
  for r in 1 2; do
    tok q15_plain_r$r X=1 q15-bf16.gguf
    tok q15_coded_r$r "$L" q15-idx8.gguf
    tok q15_nodecode_r$r "$L LD_LIBRARY_PATH=$A/nodecode:$LD_LIBRARY_PATH" q15-idx8.gguf
    tok granite_coded_r$r "$L" granite-idx8.gguf
    tok granite_nodecode_r$r "$L LD_LIBRARY_PATH=$A/nodecode:$LD_LIBRARY_PATH" granite-idx8.gguf
  done
  echo BL_DONE
} 2>&1 | tee -a $O/run_bl.log
