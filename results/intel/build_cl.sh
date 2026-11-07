#!/bin/bash
# OpenCL build for the Intel box, made on a faster machine: llama.cpp 8f97d82da + gqz_stream.patch, SSE 4.2 only (the J3455 has no AVX). Headers and ICD loader from Khronos at fixed tags.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PATCH=${PATCH:?}; C=$W/cl; O=$W/cl_out; mkdir -p $O
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(gcc --version | head -1); $(cmake --version | head -1); $(lsb_release -ds 2>/dev/null); glibc $(ldd --version | head -1 | awk '{print $NF}')"
  if [ ! -d $W/cl_deps/inst/lib ] && [ ! -d $W/cl_deps/inst/lib64 ]; then rm -rf $W/cl_deps; mkdir -p $W/cl_deps; cd $W/cl_deps
    git clone -q --depth 1 -b v2024.10.24 https://github.com/KhronosGroup/OpenCL-Headers; rc=$?; echo "headers clone exit $rc"
    git clone -q --depth 1 -b v2024.10.24 https://github.com/KhronosGroup/OpenCL-ICD-Loader; rc=$?; echo "loader clone exit $rc"
    cmake -S OpenCL-Headers -B bh -DCMAKE_INSTALL_PREFIX=$W/cl_deps/inst -DBUILD_TESTING=OFF > /dev/null 2>&1; cmake --install bh > /dev/null 2>&1
    cmake -S OpenCL-ICD-Loader -B bl -DCMAKE_PREFIX_PATH=$W/cl_deps/inst -DCMAKE_INSTALL_PREFIX=$W/cl_deps/inst -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null 2>&1
    cmake --build bl -j4 > /dev/null 2>&1; cmake --install bl > /dev/null 2>&1; echo "loader installed: $(ls $W/cl_deps/inst/lib*/libOpenCL.so 2>/dev/null | wc -l)"
  fi
  cd $W; rm -rf $C; mkdir -p $C; git -C $SRC archive 8f97d82da | tar -x -C $C; (cd $C && git init -q . && git apply $PATCH 2> /dev/null); rc=$?; echo "patch exit $rc"; [ $rc = 0 ] || exit 1
  cmake -S $C -B $C/b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF -DGGML_SSE42=ON -DLLAMA_CURL=OFF -DCMAKE_PREFIX_PATH=$W/cl_deps/inst > $O/cmake.log 2>&1; rc=$?; echo "configure exit $rc"; [ $rc = 0 ] || { tail -15 $O/cmake.log; exit 1; }
  t0=$(date +%s); cmake --build $C/b --target llama-gqz-prof llama-perplexity llama-batched-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || { grep -E 'error|Error' $O/build.log | head -10 | cut -c1-180; exit 1; }
  ls -l $C/b/bin | awk '{print $5, $NF}' | tail -8; ldd $C/b/bin/llama-gqz-prof | awk '{print $1}' | tr '\n' ' '; echo; echo CL_BUILD_DONE
} 2>&1 | tee -a $O/build_cl.log
