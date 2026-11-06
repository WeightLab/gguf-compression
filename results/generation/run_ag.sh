#!/bin/bash
# PREDICTIONS AG1-AG3.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen32; mkdir -p $O/dump; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; L1=$W/../gqz_gpu/Llama-3.2-1B-Instruct-Q8_0.gguf
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  echo "== AG1"; LLAMA_GQZ_COPYLOG=1 $P -m model-bf16.gguf --no-mmap -f C1p.txt -np 32 -n 8 -c 512 -r 1 > $O/cl_sync.out 2> $O/cl_sync.err; rc=$?; echo "sync exit $rc"; grep GQZ_COPY $O/cl_sync.err | tail -24
  LLAMA_GQZ_COPYLOG=1 LLAMA_GQZ_INPUT_ASYNC=1 $P -m model-bf16.gguf --no-mmap -f C1p.txt -np 32 -n 8 -c 512 -r 1 > $O/cl_async.out 2> $O/cl_async.err; rc=$?; echo "async exit $rc"; grep GQZ_COPY $O/cl_async.err | tail -24
  echo "== AG2 layers"
  d() { rm -f $O/dump/$1*; env LLAMA_GQZ_LAYERS=$O/dump/$1 "${@:2}" $P -m model-bf16.gguf --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1 > $O/$1.out 2> $O/$1.err; local rc=$?; echo "$1: exit $rc, $(ls -l $O/dump/$1 2>/dev/null | awk '{print $5}') bytes"; }
  d a X=1; d b X=1; d c LLAMA_GQZ_INPUT_ASYNC=1; d e LLAMA_GQZ_PERTURB=1e-7
  cmp $O/dump/a $O/dump/b; rc=$?; echo "sync vs sync: cmp exit $rc"; cmp $O/dump/a $O/dump/c; rc=$?; echo "sync vs async: cmp exit $rc"; cmp $O/dump/a $O/dump/e > /dev/null; rc=$?; echo "sync vs perturbed: cmp exit $rc"; rm -f $O/dump/*
  echo "== AG2 speed"
  run() { local l=$1 m=$2; shift 2; env "$@" $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6 7 8; do for a in "sync X=1" "async LLAMA_GQZ_INPUT_ASYNC=1"; do set -- $a; run bf16_$1_r$r model-bf16.gguf $2; run q8_$1_r$r $L1 $2; run idx8_$1_r$r model-idx8.gguf LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $2; done; done
  echo "== AG3"; for r in $(seq 1 10); do run prof_r$r model-bf16.gguf LLAMA_PROF=1; done
  echo AG_DONE
} 2>&1 | tee -a $O/run_ag.log
