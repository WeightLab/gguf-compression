#!/bin/bash
# PREDICTIONS AK3.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen37; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; A=$W/mm_libs
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-batched-bench llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1; mkdir -p $A/q5new; cp -a $LC/libggml-cuda.so* $A/q5new/
  C="-c 3200 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 4,5,6,8,16,32"
  for r in 1 2 3 4 5; do for t in Q5_K_M Q5_K_S; do for v in q5on q5new; do l=c_${t}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $BB -m model-$t.gguf $C > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc"; done; done; done
  echo AL_DONE
} 2>&1 | tee -a $O/run_al.log
