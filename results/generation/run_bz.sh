#!/bin/bash
# PREDICTIONS BZ (section 83). Rows per block at one column below Volta: libraries at 1, 2 and 4 warps with 2 or 4
# rows per block (every K, small_k overridden), built from section 81's source; single products at the K of the
# models; then six models per token with nw1 (the current default) and three row variants. The shared build is put
# back right after the builds and checked by sha256.
#   env SRC=<patched llama.cpp tree> W=<work dir> COMMIT=<repo commit> bash run_bz.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|qat_blockwise|stock_control|autoquant" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen79; P7=$W/gen77; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
K_SRC=$SRC/ggml/src/ggml-cuda/mmvq.cu; A=$P7/libs; LIB=libggml-cuda.so.0.27.0
ORIG_SHA=$(sha256sum $A/orig/$LIB | cut -d' ' -f1)
OLD='                if (small_k) {
                    return nwarps;
                }'
build() { local name=$1 n=$2 rows=$3; cp $P7/mmvq.cu.orig $K_SRC; sed -i "s/^#define GQZ_MMVQ_NWARPS 0$/#define GQZ_MMVQ_NWARPS $n/" $K_SRC
  [ "$(grep -c "^#define GQZ_MMVQ_NWARPS $n$" $K_SRC)" = 1 ] || { echo "build $name: FAIL, macro"; return 1; }
  python3 - "$K_SRC" "$OLD" "                if (table_id == MMVQ_PARAMETERS_PASCAL) { // BZ: rows per block at one column
                    return $rows;
                }
$OLD" <<'PY' || { echo "build $name: FAIL, edit"; return 1; }
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
  cp $K_SRC $O/mmvq_$name.cu
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target ggml-cuda -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; echo "$name: $(sha256sum $A/$name/$LIB | cut -c1-16)"; }
restore() { cp $P7/mmvq.cu.orig $K_SRC; cp $A/orig/$LIB $LC/$LIB; local s=$(sha256sum $LC/$LIB | cut -d' ' -f1)
  [ "$s" = "$ORIG_SHA" ] && echo "restored: library sha256 $s (same as at the start)" || echo "RESTORE FAILED: $s"; }
bench() { local lib=$1 t=$2 k=$3 n=$4 r=$5; local out=$O/bz_${lib}_${t}_K${k}_N${n}_r$r
  env LD_LIBRARY_PATH=$A/$lib:$LC:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $P7/mmvq_shapes $t $k $n $P7/wcache > $out.json 2> $out.err; local rc=$?
  echo "$lib $t K $k N $n r$r: exit $rc, $(grep -o '"us_median": [0-9.]*' $out.json), $(grep -o '"out_fnv": "[0-9a-f]*"' $out.json), $(grep -m1 -o 'threads [0-9]*, rows per block [0-9]*, small_k [0-9]' $out.err)"; }
G=$W/../gguf-models/models; Q3=$HOME/compression/ta
declare -A F=([q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q3_q4k]=$Q3/aq_pure_Q4_K.gguf [q3_q6k]=$Q3/aq_pure_Q6_K.gguf [q3_q8]=$Q3/aq_pure_Q8_0.gguf)
FILES="q15_q4km q15_q6 q15_q8 q3_q4k q3_q6k q3_q8"
gen() { local name=$1 lib=$2 f=$3; local out=$O/$name
  env LD_LIBRARY_PATH=$A/$lib:$LC:$LD_LIBRARY_PATH $LC/llama-gqz-prof -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2 > $out.out 2> $out.err; local rc=$?
  gzip -f $out.err; echo "$name: exit $rc, tokens $(grep -m1 '^tokens' $out.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $out.out | tail -1 | cut -c1-70)"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $SRC rev-parse --short HEAD) + gqz_stream.patch ($(git -C $SRC status --short | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
echo "original library sha256 $ORIG_SHA; current $(sha256sum $LC/$LIB | cut -d' ' -f1)"
for f in $FILES; do echo "$(sha256sum ${F[$f]} | cut -c1-16) $f $(basename ${F[$f]})"; done
for b in nw1r2:1:2 nw1r4:1:4 nw2r2:2:2 nw2r4:2:4 nw4r2:4:2 nw4r4b:4:4; do IFS=: read name n rows <<< "$b"; build $name $n $rows || { restore; exit 1; }; done
restore
for l in nw1r2 nw1r4 nw2r2 nw2r4 nw4r2 nw4r4b; do cuobjdump --dump-resource-usage $A/$l/$LIB 2>/dev/null | grep -A1 'mul_mat_vec_q' > $O/res_$l.txt; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -lms 1000 > $O/clock.csv 2>&1 & CLK=$!
V=(nw1 nw2 nw4 nw1r2 nw1r4 nw2r2 nw2r4 nw4r2 nw4r4b)
for r in 1 2 3; do
  for t in q4_K q6_K q8_0; do for k in 1536 2048 6144 8960; do
    for i in 0 1 2 3 4 5 6 7 8; do bench ${V[$(( (i + r) % 9 ))]} $t $k 4096 $r; done
  done; done
done
C=(nw1 nw1r4 nw2r2 nw4r4b)
for r in 1 2 3; do for f in $FILES; do
  for i in 0 1 2 3; do c=${C[$(( (i + r) % 4 ))]}; gen ${f}_${c}_r$r $c $f; done
done; done
kill $CLK
echo "final library sha256 $(sha256sum $LC/$LIB | cut -d' ' -f1)"
echo BZ_DONE
} 2>&1 | tee -a $O/run_bz.log
