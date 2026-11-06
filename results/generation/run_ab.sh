#!/bin/bash
# PREDICTIONS X1-X6. Libraries of run_aa.sh; b12's rebuilt with the shape log, kept as bs12 and bs11 for the log only.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen27; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; K=$D/idx8-kernels.inc; A=$W/mm_libs; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_b12.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  for m in model-idx8.gguf model-f16-idx8.gguf model-f16n-idx8.gguf; do env $L LLAMA_IDX8_SHAPE=1 $P -m $m --no-mmap -f C1p.txt -np 8 -n 1 -c 512 -r 1 > $O/shape_$m.out 2> $O/shape_$m.err; rc=$?; echo "shape $m: exit $rc"
    grep IDX8_SHAPE $O/shape_$m.err | awk '{print $NF, $(NF-2)}' | sort -n | uniq -c | awk '{print "  luts", $2, "shared", $3, "tensors", $1}' | head -40; done
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local fam=$1 m=$2 v=$3 g=$4 t=$5 l=$1_${3}_g${4}_T${5}_r$6; env $L LLAMA_IDX8_T=$t LLAMA_IDX8_BLOCKS=$g LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6; do
    for c in "b12 24 256" "b12 18 256" "b12 12 256" "b12 30 256" "b11 24 256" "b11 30 256" "b11 36 256" "b11 48 256" "b10 30 256" "b10 36 256" "b11 60 128"; do set -- $c; run f16n model-f16n-idx8.gguf $1 $2 $3 $r; done
    for c in "b12 24 256" "b12 30 256" "b11 30 256" "b11 36 256" "b11 48 256" "b10 36 256" "b11 60 128" "b10 60 128"; do set -- $c; run bf16 model-idx8.gguf $1 $2 $3 $r; done
    for c in "b12 24 256" "b11 30 256" "b10 36 256"; do set -- $c; run f16 model-f16-idx8.gguf $1 $2 $3 $r; done
  done
  echo AB_DONE
} 2>&1 | tee -a $O/run_ab.log
