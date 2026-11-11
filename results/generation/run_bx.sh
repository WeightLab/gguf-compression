#!/bin/bash
# PREDICTIONS BX (section 81). Why one warp per row is faster in mmvq on Pascal: one quantized product of a chosen
# type and shape (mmvq_shapes/mmvq_shapes.cpp), timed with libggml-cuda built at 1, 2 and 4 warps per block (one
# column), over row lengths K and row counts N. Rewrites GQZ_MMVQ_NWARPS in mmvq.cu as run_q.sh did, keeps one library
# per value, and puts the tree back: the source with a fresh time stamp (so the next build recompiles it) and the
# library saved at the start, checked by sha256, right after the builds (the runs load the copies in gen77/libs).
#   env SRC=<patched llama.cpp tree> W=<work dir> COMMIT=<repo commit> bash run_bx.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|qat_blockwise|stock_control|autoquant" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen77; mkdir -p $O/wcache; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
K_SRC=$SRC/ggml/src/ggml-cuda/mmvq.cu; A=$O/libs; mkdir -p $A/orig
LIB=libggml-cuda.so.0.27.0
B=$(dirname "$0")/mmvq_shapes
build() { local name=$1 n=$2; cp $O/mmvq.cu.orig $K_SRC; sed -i "s/^#define GQZ_MMVQ_NWARPS 0$/#define GQZ_MMVQ_NWARPS $n/" $K_SRC
  [ "$(grep -c "^#define GQZ_MMVQ_NWARPS $n$" $K_SRC)" = 1 ] || { echo "build $name: FAIL, macro"; return 1; }
  if [ -n "${3:-}" ]; then python3 - "$K_SRC" "$3" "$4" <<'PY' || { echo "build $name: FAIL, mutant"; return 1; }
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
  fi
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target ggml-cuda -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; echo "$name: $(sha256sum $A/$name/$LIB | cut -c1-16)"; }
restore() { cp $O/mmvq.cu.orig $K_SRC; cp $A/orig/$LIB $LC/$LIB; local s=$(sha256sum $LC/$LIB | cut -d' ' -f1)
  [ "$s" = "$ORIG_SHA" ] && echo "restored: library sha256 $s (same as at the start)" || echo "RESTORE FAILED: $s"; }
WIDTH="512 1024 1536 2048 2304 2560 3072 4096 5120 6144 8192 8960 12288 16384"   # K at N 4096
ROWS="256 1024 16384 65536"                                                      # N at K 2048
TYPES="q4_K q6_K q8_0"
run() { local lib=$1 t=$2 k=$3 n=$4 r=$5; local out=$O/bx_${lib}_${t}_K${k}_N${n}_r$r
  env LD_LIBRARY_PATH=$A/$lib:$LC:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $O/mmvq_shapes $t $k $n $O/wcache > $out.json 2> $out.err; local rc=$?
  echo "$lib $t K $k N $n r$r: exit $rc, $(grep -o '"us_median": [0-9.]*' $out.json), $(grep -o '"rel_l2": [0-9.e+-]*' $out.json), $(grep -m1 -o 'threads [0-9]*, rows per block [0-9]*, small_k [0-9]' $out.err)"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $SRC rev-parse --short HEAD) + gqz_stream.patch ($(git -C $SRC status --short | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*'); $(g++ --version | head -1)"
cp $K_SRC $O/mmvq.cu.orig; cp -a $LC/libggml-cuda.so* $A/orig/; ORIG_SHA=$(sha256sum $A/orig/$LIB | cut -d' ' -f1); echo "original library sha256 $ORIG_SHA"
g++ -O2 -std=c++17 $B/mmvq_shapes.cpp -I$SRC/ggml/include -L$LC -lggml -lggml-base -lggml-cuda -o $O/mmvq_shapes > $O/build_bench.log 2>&1; rc=$?; echo "bench build: exit $rc"; [ $rc = 0 ] || exit 1
build nw1 1 || { restore; exit 1; }
build nw2 2 || { restore; exit 1; }
build nw4 4 || { restore; exit 1; }
build mutant 4 'for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {' 'for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x - 1; kbx += blocks_per_iter) {' || { restore; exit 1; }
restore
for l in orig nw1 nw2 nw4 mutant; do cuobjdump --dump-resource-usage $A/$l/$LIB 2>/dev/null | grep -A1 'mul_mat_vec_q' > $O/res_$l.txt; echo "res $l: $(wc -l < $O/res_$l.txt) lines"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -lms 1000 > $O/clock.csv 2>&1 & CLK=$!
for t in $TYPES; do for k in 1536 2048; do run mutant $t $k 4096 0; run nw4 $t $k 4096 0; done; done
V=(nw1 nw2 nw4)
for r in 1 2 3; do
  for t in $TYPES; do
    for s in $(for k in $WIDTH; do echo "$k:4096"; done) $(for n in $ROWS; do echo "2048:$n"; done); do
      k=${s%:*}; n=${s#*:}
      for i in 0 1 2; do run ${V[$(( (i + r) % 3 ))]} $t $k $n $r; done
    done
  done
done
kill $CLK
echo BX_DONE
} 2>&1 | tee -a $O/run_bx.log
