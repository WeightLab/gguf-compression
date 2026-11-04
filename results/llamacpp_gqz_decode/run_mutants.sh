#!/bin/bash
# PREDICTION L7: mutants of the CUDA decoder and of its parsing, each built and run on two .gqz at B = 256 (Q4_K_M; bitnet-large, whose 5-trit groups leave short last blocks) with LLAMA_GQZ_GPU_CHECK=1; the sources are restored and rebuilt at the end.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; PK=${PK:?}; O=$W/results; LC=$SRC/build-cuda/bin; T=$W/C1p.txt; FILES="Llama-3.2-1B-Instruct-Q4_K_M bitnet_b1_58-large-TQ2_0"
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
A=$SRC/ggml/src/ggml-cuda/gqz-decode.cu; Bf=$SRC/src/llama-gqz.cpp; cp $A $W/a.orig; cp $Bf $W/b.orig
C=(-f $T -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99)
build() { cmake --build $SRC/build-cuda --target llama-perplexity -j4 > $W/b.log 2>&1; }
{ echo "$(date -u +%FT%TZ) llama.cpp 8f97d82da + working tree"
  build; rc=$?; echo "build exit $rc"
  for m in $FILES; do
    $LC/llama-perplexity -m $PK/${m}_B256.gqz "${C[@]}" --kl-divergence-base $W/base_$m.kld > $O/mut_base_$m.log 2>&1; rc=$?; echo "no mutant, $m: exit $rc, $(grep -o '[0-9]* of them on the GPU' $O/mut_base_$m.log)"
  done
  while IFS='@' read -r name file old new; do
    cp $W/a.orig $A; cp $W/b.orig $Bf
    F=$A; [ "$file" = b ] && F=$Bf
    OLD="$old" NEW="$new" python3 - "$F" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
assert s.count(o) == 1, o
open(sys.argv[1], "w").write(s.replace(o, n))
PY
    [ $? = 0 ] || { echo "$name: FAIL, mutation not applied"; continue; }
    build; rc=$?; [ $rc = 0 ] || { echo "$name: FAIL, build exit $rc"; continue; }
    tag=$(echo "$name" | tr -c 'a-zA-Z0-9\n' _)
    for m in $FILES; do
      rm -f "${W:?}/m.kld"
      LLAMA_GQZ_GPU_CHECK=1 $LC/llama-perplexity -m $PK/${m}_B256.gqz "${C[@]}" --kl-divergence-base $W/m.kld > $O/mut_${tag}_$m.log 2>&1; rc=$?
      echo "$name, $m: exit $rc, check: $(grep -o 'GPU decode differs[a-z A-Z]*\|bad code lengths\|oversubscribed code\|invalid[a-z ]*' $O/mut_${tag}_$m.log | head -1), $(grep -o '[0-9]* of them on the GPU' $O/mut_${tag}_$m.log), logits $(cmp -s $W/base_$m.kld $W/m.kld && echo identical || echo DIFFERENT)"
    done
  done <<'M'
first code off by one@a@if (count[l] == 0) { first[l] = (uint32_t) code; rank[l] = r; }@if (count[l] == 0) { first[l] = (uint32_t) code + 1; rank[l] = r; }
tail flag lost@b@s.has_tail = n > s.B && n % s.B != 0;@s.has_tail = 0;
map of FP16 values skipped@a@timed(a.st, [&] { map_values<<<groups(f.n), GQZ_WG>>>(sym, vals, f.n, out); });@return sym;
Q4_K dispatched as Q5_K@a@case 1: timed(st, [&] { repack2_q4_k<<<@case 1: timed(st, [&] { repack2_q5_k<<<
stream padding removed@a@a.up(s.bits, s.bits_bytes, rem + STREAM_PAD)@a.up(s.bits, s.bits_bytes, rem)
rule always decode7_64 (speed only; output must stay equal)@a@else if (bps < SHORT_CODES) decode7_32<<<g@else if (false) decode7_32<<<g
copy to the host skipped@a@check(cudaMemcpy(dst, out, dst_bytes, cudaMemcpyDeviceToHost));@(void) out;
scratch reused while in use@a@g_free.erase(g_free.begin() + best);@(void) best;
every tensor oom (falls back to the CPU; logits must stay identical)@a@const auto t0 = clk::now();@if (type >= 0) return "oom"; const auto t0 = clk::now();
M
  cp $W/a.orig $A; cp $W/b.orig $Bf; build; rc=$?; echo "restored, build exit $rc"
  for m in $FILES; do rm -f "${W:?}/base_$m.kld"; done; rm -f "${W:?}/m.kld"
  echo MUTDONE
} 2>&1 | tee $O/run_mutants.log
