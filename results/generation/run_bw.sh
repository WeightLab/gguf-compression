#!/bin/bash
# PREDICTION BW1. Row kernel defaults (section 80).
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-v]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen76; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
bb() { local l=$1 e=$2; env $e $BB -m q15-idx8.gguf -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on > $O/bb_$l.out 2> $O/bb_$l.err; echo "bb $l: exit $?"; grep -E '^\|\s+128' $O/bb_$l.out | tr -s ' ' | sed 's/^/    /'; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-batched-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  for r in 1 2; do bb default_r$r "$L"; done
  echo BW_DONE
} 2>&1 | tee -a $O/run_bw.log
