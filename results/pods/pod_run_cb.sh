#!/bin/bash
# One rented GPU (PREDICTIONS CB and KB): section 84's warps and rows per block on the GENERIC table (Ampere, Ada), and
# section 85's KV cache types. llama.cpp 8f97d82da: stock (ref) for the KV study, gqz_stream.patch (ours) plus
# mmvq_ca.patch variants for the products. Uploaded as bundle/pod_run.sh (pod_session.sh runs that name), with
# gqz_stream.patch, mmvq_ca.patch, mmvq_shapes.cpp, ca_table.py, run_ka.sh, ka_table.py, C1p.txt.
set -uo pipefail
W=/workspace; B=$W/bundle; O=$W/out; mkdir -p $O; LOG=$O/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
MAXH=${MAXH:-2}
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep $((MAXH * 3600)); echo "self stop after $MAXH h" >> "$LOG"; { runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"; } ) > /dev/null 2>&1 &
log "gpu: $(nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm --format=csv,noheader); cpu: $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); disk $(df -h $W | awk 'NR==2{print $4}') free"
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
export PATH=/usr/local/cuda/bin:$PATH
if ! command -v nvcc > /dev/null; then
  log "no nvcc: installing the CUDA toolkit"
  apt-get update -qq && apt-get install -y -qq cuda-toolkit-12-8 > $O/apt_cuda.log 2>&1 || { log "FATAL: no nvcc"; exit 1; }
fi
log "nvcc: $(nvcc --version | tail -2 | head -1); $(g++ --version | head -1)"
command -v cmake > /dev/null || { apt-get update -qq; apt-get install -y -qq cmake > /dev/null 2>&1; }
command -v patch > /dev/null || { apt-get update -qq; apt-get install -y -qq patch > /dev/null 2>&1; }
COMMIT=$(cat $B/COMMIT 2>/dev/null || echo unknown); log "repo commit $COMMIT"
nvidia-smi -q > $O/nvidia_smi_q.txt 2>&1

log "== downloads (in the background)"
python3 -m venv $W/venv && $W/venv/bin/pip install -q huggingface_hub > $O/pip.log 2>&1
(
$W/venv/bin/python - $W/models <<'PY'
import sys
from huggingface_hub import hf_hub_download
d = sys.argv[1]
for repo, rev, files in (
    ("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "9eadc66189c7641e1ddd226b8267a9119b2ce2d4",
     ["Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "Qwen2.5-1.5B-Instruct-Q6_K.gguf", "Qwen2.5-1.5B-Instruct-Q8_0.gguf", "Qwen2.5-1.5B-Instruct-IQ4_XS.gguf"]),
    ("bartowski/gemma-2-2b-it-GGUF", "855f67caed130e1befc571b52bd181be2e858883",
     ["gemma-2-2b-it-Q4_K_M.gguf", "gemma-2-2b-it-Q6_K.gguf", "gemma-2-2b-it-Q8_0.gguf", "gemma-2-2b-it-IQ4_XS.gguf"]),
    ("Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077", ["Qwen3-1.7B-Q8_0.gguf"]),
):
    for f in files:
        hf_hub_download(repo, f, revision=rev, local_dir=d)
        print("downloaded", repo, rev, f, flush=True)
hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", revision="927b3642933080f1b0e811e2f916e14c292992f9", repo_type="dataset", local_dir=d)
print("downloaded wikitext-2-raw-v1.zip", flush=True)
PY
echo "downloads exit $?"
) > $O/downloads.log 2>&1 &
DL=$!

log "== llama.cpp at 8f97d82da, stock and patched"
[ -d $W/ref ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp $W/ref
(cd $W/ref && git checkout -q 8f97d82da) || { log "FATAL: checkout"; exit 1; }
[ -d $W/ours ] || { cp -a $W/ref $W/ours && (cd $W/ours && git apply $B/gqz_stream.patch) || { log "FATAL: patch"; exit 1; }; }
build() { local d=$1; shift; cmake -S $W/$d -B $W/$d/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CC -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake_$d.log 2>&1 &&
  cmake --build $W/$d/build --target "$@" -j$(nproc) > $O/build_$d.log 2>&1; }
t0=$(date +%s); build ours ggml-cuda llama-gqz-prof; rc=$?; log "patched build exit $rc, $(( $(date +%s) - t0 )) s"
[ $rc = 0 ] || { grep -m5 -i error $O/build_ours.log | cut -c1-200 | tee -a $LOG; exit 1; }
# the stock build runs while the variants recompile mmvq.cu alone, and ends before any timing
( t0=$(date +%s); build ref llama-perplexity llama-bench; rc=$?; log "stock build exit $rc, $(( $(date +%s) - t0 )) s" ) &
REF=$!

log "== section 84 on this GPU"
LC=$W/ours/build/bin; K_SRC=$W/ours/ggml/src/ggml-cuda/mmvq.cu; A=$W/libs; mkdir -p $A/orig $O/wcache
cp $K_SRC $O/mmvq.cu.orig; cp -a $LC/libggml-cuda.so* $A/orig/
LIB=$(cd $A/orig && ls libggml-cuda.so.*.*.* | head -1); log "library $LIB, orig $(sha256sum $A/orig/$LIB | cut -c1-16), mmvq.cu $(sha256sum $K_SRC | cut -c1-16)"
g++ -O2 -std=c++17 $B/mmvq_shapes.cpp -I$W/ours/ggml/include -L$LC -lggml -lggml-base -lggml-cuda -o $W/mmvq_shapes > $O/build_bench.log 2>&1; log "bench build: exit $?"
libdir() { echo $A/$1; }
vbuild() { local name=$1; shift; cp $O/mmvq.cu.orig $K_SRC; patch -s $K_SRC < $B/mmvq_ca.patch || { log "build $name: FAIL, patch"; return 1; }
  python3 - "$K_SRC" "$@" <<'PY' || { log "build $name: FAIL, edit"; return 1; }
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
  local t0=$(date +%s); cmake --build $W/ours/build --target ggml-cuda -j$(nproc) > $O/build_$name.log 2>&1; local rc=$?
  log "build $name: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/
  cuobjdump --dump-resource-usage $A/$name/$LIB 2>/dev/null | grep -A1 'mul_mat_vec_q' > $O/res_$name.txt; }
restore() { cp $O/mmvq.cu.orig $K_SRC; cp $A/orig/$LIB $LC/$LIB; }
bench() { local lib=$1 t=$2 mode=$3 k=$4 n=$5 r=$6; local out=$O/ca_${lib}_${t}_${mode}_K${k}_N${n}_r$r
  env LD_LIBRARY_PATH=$(libdir $lib):$LC:${LD_LIBRARY_PATH:-} LLAMA_MMVQ_LOG=1 MMVQ_MIN_MB=256 MMVQ_MAX_COPIES=512 $W/mmvq_shapes $t $k $n $O/wcache 21 $mode > $out.json 2> $out.err
  echo "$lib $t $mode K $k N $n r$r: exit $?, $(grep -o '"M": [0-9]*' $out.json), $(grep -o '"us_median": [0-9.]*' $out.json), $(grep -o '"rel_l2": [0-9.e+-]*' $out.json), $(grep -m1 -o 'threads [0-9]*, rows per block [0-9]*, small_k [0-9].*' $out.err)" >> $O/bench.log; }
vbuild ca0 0 0 0 0 || exit 1
for v in 1:1 1:2 1:4 1:8 2:1 2:2 2:4 4:1 4:2 4:4; do IFS=: read w r <<< "$v"; vbuild w${w}r${r} $w $r $w $r || exit 1; done
vbuild mutf 1 4 1 1 'nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters, fused);' 'nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters, false);' || exit 1
restore
wait $REF; grep -E '^GGML_CUDA_FA_(ALL_)?QUANTS' $W/ref/build/CMakeCache.txt | tee -a $LOG
[ -x $W/ref/build/bin/llama-perplexity ] || { grep -m5 -i error $O/build_ref.log | cut -c1-200 | tee -a $LOG; log "stock build failed"; }
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2 > $O/clock.csv 2>&1 &
CLK=$!
TYPES="q4_K q5_K q6_K q8_0 iq4_xs"
SHAPES="plain:1536:1536 plain:2048:1024 plain:2304:2048 plain:6144:2048 plain:8960:1536 plain:9216:2304 glu:1536:8960 glu:2048:6144 glu:2304:9216"
log "phase A"
V=(orig ca0 w1r1 w1r2 w1r4 w1r8 w2r1 w2r2 w2r4 w4r1 w4r2 w4r4); NV=${#V[@]}
for r in 1 2 3; do j=0
  for t in $TYPES; do for s in $SHAPES; do IFS=: read mode k n <<< "$s"; j=$((j + 1))
    for i in $(seq 0 $((NV - 1))); do bench ${V[$(( (i + r + j) % NV ))]} $t $mode $k $n $r; done
  done; done
done
for s in $SHAPES; do IFS=: read mode k n <<< "$s"; bench mutf q4_K $mode $k $n 0; done
python3 $B/ca_table.py choose $O $O/ca_rule.h >> $LOG 2>&1; log "choose: exit $?"; cat $O/ca_rule.h >> $LOG
mapfile -t RX < <(sed -E 's/^#define GQZ_CA_[UF][WR]\(t\) //' $O/ca_rule.h)
vbuild rule "${RX[0]}" "${RX[1]}" "${RX[2]}" "${RX[3]}" || exit 1
restore
log "phase B"
for r in 11 12 13; do for t in $TYPES; do for s in $SHAPES; do IFS=: read mode k n <<< "$s"
  if [ $((r % 2)) = 1 ]; then bench orig $t $mode $k $n $r; bench rule $t $mode $k $n $r; else bench rule $t $mode $k $n $r; bench orig $t $mode $k $n $r; fi
done; done; done
wait $DL; log "$(tail -1 $O/downloads.log)"
(cd $W/models && sha256sum *.gguf) > $O/sha256.txt; cat $O/sha256.txt >> $LOG
G=$W/models
declare -A F=([q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf
  [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf [g2_q6]=$G/gemma-2-2b-it-Q6_K.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_iq4]=$G/gemma-2-2b-it-IQ4_XS.gguf)
FILES="q15_q4km q15_q6 q15_q8 q15_iq4 g2_q4km g2_q6 g2_q8 g2_iq4"
gen() { local name=$1 lib=$2 f=$3; local out=$O/$name
  env LD_LIBRARY_PATH=$(libdir $lib):$LC:${LD_LIBRARY_PATH:-} LLAMA_MMVQ_LOG=1 $LC/llama-gqz-prof -m ${F[$f]} --no-mmap -f $B/C1p.txt -np 32 -n 128 -c 512 -r 2 > $out.out 2> $out.err; local rc=$?
  gzip -f $out.err; log "$name: exit $rc, tokens $(grep -m1 '^tokens' $out.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $out.out | tail -1 | cut -c1-70)"; }
C=(orig rule ca0 w2r2 w1r4)
for r in 1 2 3; do for f in $FILES; do
  for i in 0 1 2 3 4; do c=${C[$(( (i + r) % 5 ))]}; gen ${f}_${c}_r$r $c $f; done
done; done
kill $CLK
python3 $B/ca_table.py table $O > $O/ca_table.txt 2>&1; log "table: exit $?"

log "== section 85 on this GPU"
mkdir -p $W/text && (cd $W/text && python3 -c "import zipfile; zipfile.ZipFile('$G/wikitext-2-raw-v1.zip').extractall('.')" && cp wikitext-2-raw/wiki.test.raw wiki.txt) && log "wiki.txt $(sha256sum $W/text/wiki.txt | cut -c1-16)"
env S=$W/ref M=$G/Qwen3-1.7B-Q8_0.gguf T=$W/text O=$O/kv TEXTS=wiki CTXS="4096 16384 32768" DEPTHS=0,4096,16384,32768 SCORED=16384 COMMIT=$COMMIT bash $B/run_ka.sh > /dev/null 2>&1
log "run_ka: $(tail -1 $O/kv/run_ka.log)"
python3 $B/ka_table.py $O/kv > $O/kv/ka_table.txt 2>&1; log "ka table: exit $?"
log "ALL_DONE"
