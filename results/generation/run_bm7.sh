#!/bin/bash
# PREDICTION BM7. The store allocator: requests of 4 MiB or more on their own (new) against every request in 16 MiB blocks (LLAMA_GQZ_STORE_BLOCKS=1).
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-l]2?.sh|run_bm.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen67; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
tok() { local l=$1 e=$2 m=$3; shift 3
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/mem_$l.csv 2>&1 & local M=$!
  env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?; kill $M
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), $(grep -m1 'live store' $O/tok_$l.err | cut -d: -f2), max memory $(sort -n $O/mem_$l.csv | tail -1) MiB, gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  for r in 1 2; do
    for m in q3_17 q15; do
      tok ${m}_idx8_old_r$r "$L LLAMA_GQZ_STORE_BLOCKS=1" $m-idx8.gguf; tok ${m}_idx8_new_r$r "$L" $m-idx8.gguf
      tok ${m}_x3_old_r$r "$L LLAMA_IDX8_X3=1 LLAMA_GQZ_STORE_BLOCKS=1" $m-idx8.gguf; tok ${m}_x3_new_r$r "$L LLAMA_IDX8_X3=1" $m-idx8.gguf
    done
    tok q3_17_plain_r$r "" q3_17-bf16.gguf
  done
  echo BM7_DONE
} 2>&1 | tee -a $O/run_bm7.log
