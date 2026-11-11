#!/bin/bash
# PREDICTIONS BY (section 82). What the per-block cost of 4-warp mmvq blocks is, and where the 1-warp gain sits in
# whole models. Two interventions built from the same source as run_bx.sh's libraries (gen77/libs: nw1, nw4):
#   nw4nored  4 warps, warps 1-3 return after their loop and warp 0 sums only its own part (wrong result by design:
#             timing only, its check must fail);
#   nw4r4     4 warps with 4 rows per block at one column for every K (llama.cpp's small_k form, forced).
# Then models: per-token time with nw1, nw4, and nw4 with LLAMA_MMVQ_SMALL_K=0, 3 rounds in turn, and one per-node
# profile of each (LLAMA_PROF=1 GGML_CUDA_PROF=1, a wait after each node). The shared build is put back right after
# the builds and checked by sha256.
#   env SRC=<patched llama.cpp tree> W=<work dir> COMMIT=<repo commit> bash run_by.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|qat_blockwise|stock_control|autoquant" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen78; P7=$W/gen77; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
K_SRC=$SRC/ggml/src/ggml-cuda/mmvq.cu; A=$P7/libs; LIB=libggml-cuda.so.0.27.0
ORIG_SHA=$(sha256sum $A/orig/$LIB | cut -d' ' -f1)
build() { local name=$1 n=$2; shift 2; cp $P7/mmvq.cu.orig $K_SRC; sed -i "s/^#define GQZ_MMVQ_NWARPS 0$/#define GQZ_MMVQ_NWARPS $n/" $K_SRC
  [ "$(grep -c "^#define GQZ_MMVQ_NWARPS $n$" $K_SRC)" = 1 ] || { echo "build $name: FAIL, macro"; return 1; }
  while [ $# -ge 2 ]; do python3 - "$K_SRC" "$1" "$2" <<'PY' || { echo "build $name: FAIL, edit"; return 1; }
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
    shift 2; done
  cp $K_SRC $O/mmvq_$name.cu
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target ggml-cuda -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; echo "$name: $(sha256sum $A/$name/$LIB | cut -c1-16)"; }
restore() { cp $P7/mmvq.cu.orig $K_SRC; cp $A/orig/$LIB $LC/$LIB; local s=$(sha256sum $LC/$LIB | cut -d' ' -f1)
  [ "$s" = "$ORIG_SHA" ] && echo "restored: library sha256 $s (same as at the start)" || echo "RESTORE FAILED: $s"; }
bench() { local lib=$1 t=$2 k=$3 n=$4 r=$5; local out=$O/by_${lib}_${t}_K${k}_N${n}_r$r
  env LD_LIBRARY_PATH=$A/$lib:$LC:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $P7/mmvq_shapes $t $k $n $P7/wcache > $out.json 2> $out.err; local rc=$?
  echo "$lib $t K $k N $n r$r: exit $rc, $(grep -o '"us_median": [0-9.]*' $out.json), $(grep -o '"rel_l2": [0-9.e+-]*' $out.json), $(grep -m1 -o 'threads [0-9]*, rows per block [0-9]*, small_k [0-9]' $out.err)"; }
G=$W/../gguf-models/models; Q3=$HOME/compression/ta
declare -A F=([q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q3_q4k]=$Q3/aq_pure_Q4_K.gguf [q3_q6k]=$Q3/aq_pure_Q6_K.gguf [q3_q8]=$Q3/aq_pure_Q8_0.gguf)
FILES="q15_q4km q15_q6 q15_q8 q3_q4k q3_q6k q3_q8"
gen() { local name=$1 lib=$2 f=$3; shift 3; local out=$O/$name
  env LD_LIBRARY_PATH=$A/$lib:$LC:$LD_LIBRARY_PATH "$@" $LC/llama-gqz-prof -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2 > $out.out 2> $out.err; local rc=$?
  gzip -f $out.err; echo "$name: exit $rc, tokens $(grep -m1 '^tokens' $out.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $out.out | tail -1 | cut -c1-70)"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $SRC rev-parse --short HEAD) + gqz_stream.patch ($(git -C $SRC status --short | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
echo "original library sha256 $ORIG_SHA; current $(sha256sum $LC/$LIB | cut -d' ' -f1)"
for f in $FILES; do echo "$(sha256sum ${F[$f]} | cut -c1-16) $f $(basename ${F[$f]})"; done
build nw4nored 4 '    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];' '    if (threadIdx.y > 0) { return; } // BY intervention: no cross-warp sum
    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];' '            for (int l = 0; l < nwarps-1; ++l) {' '            for (int l = 0; l < 0; ++l) { // BY intervention' || { restore; exit 1; }
build nw4r4 4 '                if (small_k) {
                    return nwarps;
                }' '                if (small_k || table_id == MMVQ_PARAMETERS_PASCAL) { // BY intervention: rows per block = warps
                    return nwarps;
                }' || { restore; exit 1; }
restore
for l in nw4nored nw4r4; do cuobjdump --dump-resource-usage $A/$l/$LIB 2>/dev/null | grep -A1 'mul_mat_vec_q' > $O/res_$l.txt; echo "res $l: $(wc -l < $O/res_$l.txt) lines"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -lms 1000 > $O/clock.csv 2>&1 & CLK=$!
V=(nw1 nw4 nw4nored nw4r4)
for r in 1 2 3; do
  for t in q4_K q6_K q8_0; do for k in 1024 2048 3072 4096 8192; do
    for i in 0 1 2 3; do bench ${V[$(( (i + r) % 4 ))]} $t $k 4096 $r; done
  done; done
done
C=(nw1 nw4 nw4sk0)
for r in 1 2 3; do for f in $FILES; do
  for i in 0 1 2; do c=${C[$(( (i + r) % 3 ))]}
    case $c in nw4sk0) gen ${f}_${c}_r$r nw4 $f LLAMA_MMVQ_SMALL_K=0 ;; *) gen ${f}_${c}_r$r $c $f X=1 ;; esac
  done
done; done
for f in $FILES; do
  gen prof_${f}_nw1 nw1 $f LLAMA_PROF=1 GGML_CUDA_PROF=1
  gen prof_${f}_nw4 nw4 $f LLAMA_PROF=1 GGML_CUDA_PROF=1
  gen prof_${f}_nw4sk0 nw4 $f LLAMA_PROF=1 GGML_CUDA_PROF=1 LLAMA_MMVQ_SMALL_K=0
done
kill $CLK
echo "final library sha256 $(sha256sum $LC/$LIB | cut -d' ' -f1)"
echo BY_DONE
} 2>&1 | tee -a $O/run_by.log
