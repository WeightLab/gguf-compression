#!/bin/bash
# PREDICTIONS S14-S15, and a clean build for the check before renting: llama.cpp 8f97d82da + gqz_stream.patch, for Pascal, Ampere and Hopper.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen25; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; CU=$TK/lib64; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs; H=$O/sass_loops.py; G=$W/../gguf-models/models; L=$W/../gqz_gpu
gen=(-m model-bf16.gguf --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
line() { echo "$1: exit $2, tokens $(tok $O/$1.out), $(grep -E 'round [0-9]+ gen' $O/$1.out | tail -1 | cut -c1-70)"; }
sass() { for k in fused_mmvf_idx8_v3g16 mmv_bf16; do cuobjdump -sass -fun $k $2 2>/dev/null > $O/sass_$1_$k.txt; python3 $H $O/sass_$1_$k.txt; done; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "== S15 builds"; cp $K $O/k.orig
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_pad0.log 2>&1; rc=$?; echo "build pad 0: exit $rc"; [ $rc = 0 ] || exit 1
  mkdir -p $A/pad0; cp -a $LC/libggml-cuda.so* $A/pad0/
  sed -i 's/^#define GQZ_MMV_PAD 0/#define GQZ_MMV_PAD 800/' $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_pad.log 2>&1; rc=$?; echo "build pad 800: exit $rc"; [ $rc = 0 ] || { cp $O/k.orig $K; exit 1; }
  mkdir -p $A/pad; cp -a $LC/libggml-cuda.so* $A/pad/
  cp $O/k.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo "== static"; sass pad0 $A/pad0/libggml-cuda.so.0; sass pad $A/pad/libggml-cuda.so.0
  echo "== S15 speed"
  for r in 1 2 3 4 5; do for v in pad0 pad; do l=s15_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P "${gen[@]}" > $O/$l.out 2> $O/$l.err; rc=$?; line $l $rc; done; done
  echo "== clean tree"; C=$W/clean; rm -rf $C; mkdir -p $C; git -C $SRC archive 8f97d82da | tar -x -C $C; rc=$?; echo "archive exit $rc"
  (cd $C && git init -q . && git apply $O/gqz_stream.patch); rc=$?; echo "patch exit $rc"; [ $rc = 0 ] || exit 1
  cmake -S $C -B $C/build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=$TK -DCMAKE_CUDA_COMPILER=$TK/bin/nvcc "-DCMAKE_CUDA_ARCHITECTURES=61;80;86;89;90" > $O/clean_cmake.log 2>&1; rc=$?; echo "configure exit $rc"; [ $rc = 0 ] || exit 1
  t0=$(date +%s); timeout 10800 cmake --build $C/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/clean_build.log 2>&1; rc=$?; echo "clean build exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
  CB=$C/build-cuda/bin; sass clean $CB/libggml-cuda.so.0
  echo "== clean against the working build, same GTX 1050 Ti"
  for r in 1 2 3; do for v in work clean; do
    if [ $v = work ]; then B=$LC; else B=$CB; fi
    l=cl_${v}_mmv_r$r; env LD_LIBRARY_PATH=$B:$LD_LIBRARY_PATH $B/llama-gqz-prof "${gen[@]}" > $O/$l.out 2> $O/$l.err; rc=$?; line $l $rc
    l=cl_${v}_all_r$r; env LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LD_LIBRARY_PATH=$B:$LD_LIBRARY_PATH $B/llama-gqz-prof -m model-idx8.gguf --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?; line $l $rc
    l=cl_${v}_q8_r$r; env LD_LIBRARY_PATH=$B:$LD_LIBRARY_PATH $B/llama-gqz-prof -m $L/Llama-3.2-1B-Instruct-Q8_0.gguf --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?; line $l $rc
  done; done
  echo Z_DONE
} 2>&1 | tee -a $O/run_z.log
