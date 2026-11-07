#!/bin/bash
# Mutant of idx8_fused.cl for PREDICTIONS IN8: the low mantissa bits one place off on F16, the lowest bit flipped on BF16. Builds a separate binary in the desktop's OpenCL tree, then restores the source and the build.
set -uo pipefail
W=${W:?}; K=$W/cl/ggml/src/ggml-opencl/kernels/idx8_fused.cl; cp $K $W/cl_out/k.orig
sed -i 's/((w \& (ushort) 0x7F) << 3)/((w \& (ushort) 0x7F) << 2)/; s/as_float16(convert_uint16(w) << 16)/as_float16(convert_uint16(w ^ (ushort) 1) << 16)/' $K; cmp -s $K $W/cl_out/k.orig && { echo "mutant not applied"; exit 1; }
cmake --build $W/cl/b --target llama-gqz-prof -j4 > $W/cl_out/bm.log 2>&1; rc=$?; echo "mutant build exit $rc"; cp $W/cl/b/bin/llama-gqz-prof $W/cl_out/llama-gqz-prof-mut
cp $W/cl_out/k.orig $K; touch $K; cmake --build $W/cl/b --target llama-gqz-prof -j4 > $W/cl_out/bm2.log 2>&1; rc=$?; echo "restored build exit $rc"
