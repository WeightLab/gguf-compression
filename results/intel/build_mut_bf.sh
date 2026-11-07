#!/bin/bash
# Mutant of the plain BF16 kernels: values one bit off in place, in the one-row and the tiled kernel. A separate binary in the desktop's OpenCL tree; sources restored after.
set -uo pipefail
W=${W:?}; K=$W/cl/ggml/src/ggml-opencl/kernels; A=$K/mul_mv_f16_f32_1row.cl; B=$K/mul_mm_f16_f32_l4_lm.cl; cp $A $W/cl_out/a.orig; cp $B $W/cl_out/b.orig
sed -i 's/convert_uint8(a8) << 16/convert_uint8(a8) << 15/' $A; sed -i 's/as_float(((uint) (v)) << 16)/as_float(((uint) (v)) << 15)/' $B; cmp -s $A $W/cl_out/a.orig && { echo "not applied"; exit 1; }; cmp -s $B $W/cl_out/b.orig && { echo "not applied"; exit 1; }
cmake --build $W/cl/b --target llama-gqz-prof -j4 > $W/cl_out/bm3.log 2>&1; rc=$?; echo "mutant build exit $rc"; cp $W/cl/b/bin/llama-gqz-prof $W/cl_out/llama-gqz-prof-mutbf
cp $W/cl_out/a.orig $A; cp $W/cl_out/b.orig $B; touch $A $B; cmake --build $W/cl/b --target llama-gqz-prof -j4 > $W/cl_out/bm4.log 2>&1; rc=$?; echo "restored build exit $rc"
