#!/bin/bash
# PREDICTION BM8. x3 builder on all host threads: exactness and load time.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-l]2?.sh|run_bm7?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen68; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; X="LLAMA_IDX8_X3=1"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
dcnt() { grep X3_DECODE_CHECK $1 | awk '{w+=$(NF-3); x+=$(NF-1)} END {print "decode_x3", w, "weights,", x, "wrong"}'; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), load_ms $(grep -m1 load_ms $O/tok_$l.out | cut -d' ' -f2), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(nproc) host threads"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  for m in q15 granite; do
    env $L $X LLAMA_IDX8_CHECK=1 $P -m $m-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_$m.out 2> $O/chk_$m.err; echo "check x3 $m: exit $?, $(cnt $O/chk_$m.err); $(dcnt $O/chk_$m.err)"
  done
  for r in 1 2; do for m in q15 granite; do tok ${m}_idx8_r$r "$L" $m-idx8.gguf; tok ${m}_x3_r$r "$L $X" $m-idx8.gguf; done; done
  echo BM8_DONE
} 2>&1 | tee -a $O/run_bm8.log
