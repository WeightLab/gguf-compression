#!/bin/bash
# PREDICTIONS CA (section 84). Warps and rows per block at one column, plain products and products with fusion apart
# (mmvq_ca/mmvq_ca.patch on top of section 81's source). Phase A: single products of five types, plain and gate/up
# pairs (mmvq_shapes mode glu, fused by the backend), with orig, the patch with every macro 0 (ca0), nine variants
# w<W>r<R> (W warps, R rows, plain and fused alike) and one mutant; `ca_table.py choose` picks per type and mode the
# variant with the lowest geometric mean of time / orig. Phase B builds that rule, times it on the same products, and
# per token on fourteen models with orig, ca0 and two uniform variants. The shared build is put back after each build
# step and checked by sha256.
#   env SRC=<patched llama.cpp tree> W=<work dir> B=<dir with mmvq_shapes.cpp, mmvq_ca.patch, ca_table.py> COMMIT=<repo commit> bash run_ca.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|qat_blockwise|stock_control|autoquant" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; B=${B:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen80; P7=$W/gen77; mkdir -p $O/libs $O/wcache; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
K_SRC=$SRC/ggml/src/ggml-cuda/mmvq.cu; A=$O/libs; LIB=libggml-cuda.so.0.27.0
ORIG_SHA=$(sha256sum $P7/libs/orig/$LIB | cut -d' ' -f1)
libdir() { [ "$1" = orig ] && echo $P7/libs/orig || echo $A/$1; }
# build NAME UW UR FW FR [OLD NEW]: the four macros as expressions of t, and an optional mutant replacement
build() { local name=$1; shift; cp $P7/mmvq.cu.orig $K_SRC; patch -s $K_SRC < $B/mmvq_ca.patch || { echo "build $name: FAIL, patch"; return 1; }
  python3 - "$K_SRC" "$@" <<'PY' || { echo "build $name: FAIL, edit"; return 1; }
import sys
p, uw, ur, fw, fr, *mut = sys.argv[1:]
s = open(p).read()
for name, val in zip(("GQZ_CA_UW", "GQZ_CA_UR", "GQZ_CA_FW", "GQZ_CA_FR"), (uw, ur, fw, fr)):
    old = f"#define {name}(t) 0\n"
    assert s.count(old) == 1, old
    s = s.replace(old, f"#define {name}(t) {val}\n")
if mut:
    assert s.count(mut[0]) == 1, mut[0]
    s = s.replace(mut[0], mut[1])
open(p, "w").write(s)
PY
  cp $K_SRC $O/mmvq_$name.cu
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target ggml-cuda -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; echo "$name: $(sha256sum $A/$name/$LIB | cut -c1-16)"
  cuobjdump --dump-resource-usage $A/$name/$LIB 2>/dev/null | grep -A1 'mul_mat_vec_q' > $O/res_$name.txt; }
restore() { cp $P7/mmvq.cu.orig $K_SRC; cp $P7/libs/orig/$LIB $LC/$LIB; local s=$(sha256sum $LC/$LIB | cut -d' ' -f1)
  [ "$s" = "$ORIG_SHA" ] && echo "restored: library sha256 $s (same as at the start)" || echo "RESTORE FAILED: $s"; }
bench() { local lib=$1 t=$2 mode=$3 k=$4 n=$5 r=$6; local out=$O/ca_${lib}_${t}_${mode}_K${k}_N${n}_r$r
  env LD_LIBRARY_PATH=$(libdir $lib):$LC:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $O/mmvq_shapes $t $k $n $O/wcache 21 $mode > $out.json 2> $out.err; local rc=$?
  echo "$lib $t $mode K $k N $n r$r: exit $rc, $(grep -o '"us_median": [0-9.]*' $out.json), $(grep -o '"rel_l2": [0-9.e+-]*' $out.json), $(grep -o '"out_fnv": "[0-9a-f]*"' $out.json), $(grep -m1 -o 'threads [0-9]*, rows per block [0-9]*, small_k [0-9].*' $out.err)"; }
G=$W/../gguf-models/models; Q3=$HOME/compression/ta
declare -A F=([q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf
  [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf [g2_q6]=$G/gemma-2-2b-it-Q6_K.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_iq4]=$G/gemma-2-2b-it-IQ4_XS.gguf
  [q3_q4k]=$Q3/aq_pure_Q4_K.gguf [q3_q5k]=$Q3/aq_pure_Q5_K.gguf [q3_q6k]=$Q3/aq_pure_Q6_K.gguf [q3_q8]=$Q3/aq_pure_Q8_0.gguf [q3_q4km]=$Q3/aq_Q4_K_M-C3.gguf [q3_q5km]=$Q3/aq_Q5_K_M-C3.gguf)
FILES="q15_q4km q15_q6 q15_q8 q15_iq4 g2_q4km g2_q6 g2_q8 g2_iq4 q3_q4k q3_q5k q3_q6k q3_q8 q3_q4km q3_q5km"
gen() { local name=$1 lib=$2 f=$3; local out=$O/$name
  env LD_LIBRARY_PATH=$(libdir $lib):$LC:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $LC/llama-gqz-prof -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2 > $out.out 2> $out.err; local rc=$?
  gzip -f $out.err; echo "$name: exit $rc, tokens $(grep -m1 '^tokens' $out.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $out.out | tail -1 | cut -c1-70)"; }
TYPES="q4_K q5_K q6_K q8_0 iq4_xs"
SHAPES="plain:1536:1536 plain:2048:1024 plain:2304:2048 plain:6144:2048 plain:8960:1536 plain:9216:2304 glu:1536:8960 glu:2048:6144 glu:2304:9216"
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $SRC rev-parse --short HEAD) + gqz_stream.patch ($(git -C $SRC status --short | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*'); $(g++ --version | head -1)"
echo "original library sha256 $ORIG_SHA; current $(sha256sum $LC/$LIB | cut -d' ' -f1); mmvq.cu.orig $(sha256sum $P7/mmvq.cu.orig | cut -c1-16); mmvq_ca.patch $(sha256sum $B/mmvq_ca.patch | cut -c1-16)"
for f in $FILES; do echo "$(sha256sum ${F[$f]} | cut -c1-16) $f $(basename ${F[$f]})"; done
g++ -O2 -std=c++17 $B/mmvq_shapes.cpp -I$SRC/ggml/include -L$LC -lggml -lggml-base -lggml-cuda -o $O/mmvq_shapes > $O/build_bench.log 2>&1; rc=$?; echo "bench build: exit $rc"; [ $rc = 0 ] || exit 1
build ca0 0 0 0 0 || { restore; exit 1; }
for v in 1:1 1:2 1:4 1:8 2:1 2:2 2:4 4:1 4:2 4:4; do IFS=: read w r <<< "$v"; build w${w}r${r} $w $r $w $r || { restore; exit 1; }; done
# mutant: the host sizes the grid of a fused product as a plain one (4 rows) while the kernel does 1 row per block
build mutf 1 4 1 1 'nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters, fused);' 'nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters, false);' || { restore; exit 1; }
restore
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -lms 1000 > $O/clock.csv 2>&1 & CLK=$!
echo "== phase A $(date -u +%T)"
V=(orig ca0 w1r1 w1r2 w1r4 w1r8 w2r1 w2r2 w2r4 w4r1 w4r2 w4r4); NV=${#V[@]}
for r in 1 2 3; do j=0
  for t in $TYPES; do for s in $SHAPES; do IFS=: read mode k n <<< "$s"; j=$((j + 1))
    for i in $(seq 0 $((NV - 1))); do bench ${V[$(( (i + r + j) % NV ))]} $t $mode $k $n $r; done
  done; done
done
for s in $SHAPES; do IFS=: read mode k n <<< "$s"; bench mutf q4_K $mode $k $n 0; done
echo "== choose $(date -u +%T)"
python3 $B/ca_table.py choose $O $O/ca_rule.h; rc=$?; echo "choose: exit $rc"; cat $O/ca_rule.h
[ $rc = 0 ] || { kill $CLK; exit 1; }
mapfile -t RX < <(sed -E 's/^#define GQZ_CA_[UF][WR]\(t\) //' $O/ca_rule.h)
build rule "${RX[0]}" "${RX[1]}" "${RX[2]}" "${RX[3]}" || { restore; kill $CLK; exit 1; }
restore
echo "== phase B $(date -u +%T)"
for r in 11 12 13; do for t in $TYPES; do for s in $SHAPES; do IFS=: read mode k n <<< "$s"
  if [ $((r % 2)) = 1 ]; then bench orig $t $mode $k $n $r; bench rule $t $mode $k $n $r; else bench rule $t $mode $k $n $r; bench orig $t $mode $k $n $r; fi
done; done; done
C=(orig rule ca0 w2r2 w1r4)
for r in 1 2 3; do for f in $FILES; do
  for i in 0 1 2 3 4; do c=${C[$(( (i + r) % 5 ))]}; gen ${f}_${c}_r$r $c $f; done
done; done
kill $CLK
python3 $B/ca_table.py table $O > $O/ca_table.txt 2>&1; echo "table: exit $?"
echo "final library sha256 $(sha256sum $LC/$LIB | cut -d' ' -f1)"
echo CA_DONE
} 2>&1 | tee -a $O/run_ca.log
