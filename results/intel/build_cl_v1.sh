#!/bin/bash
# PREDICTIONS LW. OpenCL build of llama.cpp v1.0.0 + gqz_stream_v1.patch for the Intel box, made on another x86-64 Linux
# machine (same glibc): SSE 4.2 only (the J3455 has no AVX), static. Khronos OpenCL headers (HDR); LIB is any
# libOpenCL.so to link against; the binary loads the Intel box's own libOpenCL.so.1 at run time.
# Then section 43's mutant (build_mut.sh): the low mantissa bits one place off on F16, the lowest bit flipped on BF16,
# in idx8_fused.cl, as a separate binary; the source is restored after.
#   env TAR=<git archive v1.0.0 .tar.gz> PATCH=<gqz_stream_v1.patch> HDR=<headers dir> LIB=<libOpenCL.so> W=<work dir>
#       COMMIT=<repo commit> bash build_cl_v1.sh
set -uo pipefail
TAR=${TAR:?}; PATCH=${PATCH:?}; HDR=${HDR:?}; LIB=${LIB:?}; W=${W:?}; COMMIT=${COMMIT:?}
C=$W/cl; O=$W/cl_out; mkdir -p $O
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp v1.0.0 $(sha256sum $TAR | cut -c1-16) + gqz_stream_v1.patch $(sha256sum $PATCH | cut -c1-16); $(gcc --version | head -1); $(cmake --version | head -1); glibc $(ldd --version | head -1 | awk '{print $NF}')"
  rm -rf $C; mkdir -p $C; tar -xzf $TAR -C $C && (cd $C && patch -p1 --no-backup-if-mismatch < $PATCH > $O/patch.log 2>&1); rc=$?; echo "patch exit $rc"; [ $rc = 0 ] || exit 1
  cmake -S $C -B $C/b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF -DGGML_SSE42=ON -DLLAMA_CURL=OFF -DOpenCL_INCLUDE_DIR=$HDR -DOpenCL_LIBRARY=$LIB > $O/cmake.log 2>&1; rc=$?; echo "configure exit $rc"; [ $rc = 0 ] || { tail -15 $O/cmake.log; exit 1; }
  t0=$(date +%s); cmake --build $C/b --target llama-gqz-prof llama-perplexity -j3 > $O/build.log 2>&1; rc=$?; echo "build exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || { grep -E 'error|Error' $O/build.log | head -10 | cut -c1-180; exit 1; }
  cp $C/b/bin/llama-gqz-prof $C/b/bin/llama-perplexity $O/
  K=$C/ggml/src/ggml-opencl/kernels/idx8_fused.cl; cp $K $O/k.orig
  sed -i 's/((w \& (ushort) 0x7F) << 3)/((w \& (ushort) 0x7F) << 2)/; s/as_float16(convert_uint16(w) << 16)/as_float16(convert_uint16(w ^ (ushort) 1) << 16)/' $K
  cmp -s $K $O/k.orig && { echo "mutant not applied"; exit 1; }
  cmake --build $C/b --target llama-gqz-prof -j3 > $O/bm.log 2>&1; rc=$?; echo "mutant build exit $rc"; cp $C/b/bin/llama-gqz-prof $O/llama-gqz-prof-mut
  cp $O/k.orig $K; touch $K; rm $O/k.orig
  cmp -s $O/llama-gqz-prof $O/llama-gqz-prof-mut && echo "WARNING: mutant binary equals the plain one"
  for f in llama-gqz-prof llama-gqz-prof-mut llama-perplexity; do echo "$(sha256sum $O/$f | cut -c1-16) $(stat -c %s $O/$f) $f"; done
  ldd $O/llama-gqz-prof | awk '{print $1}' | tr '\n' ' '; echo; echo CL_BUILD_DONE
} 2>&1 | tee -a $O/build_cl_v1.log
