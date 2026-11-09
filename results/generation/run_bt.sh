#!/bin/bash
# PREDICTION BT1. LLAMA_IDX8_X3_COLS on by default.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-s]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen74; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
bb() { local l=$1 e=$2; env $e $BB -m q15-idx8.gguf -c 4096 -npp 128 -ntg 64 -npl 1,2,4 -fa on > $O/bb_$l.out 2> $O/bb_$l.err; echo "bb $l: exit $?"; grep -E '^\|\s+128' $O/bb_$l.out | tr -s ' ' | sed 's/^/    /'; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-batched-bench llama-bench llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  bb default "$L"; bb cols0 "$L LLAMA_IDX8_X3_COLS=0"
  echo BT_DONE
} 2>&1 | tee -a $O/run_bt.log
