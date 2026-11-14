#!/bin/bash
# One rented GPU (PREDICTIONS BV4-BV8): the x3 product by 1-8 vectors with one warp per row (LLAMA_IDX8_X3_ROWS) against the
# old columns kernel, the slot path and plain BF16, by number of parallel sequences. llama.cpp 8f97d82da with gqz_stream.patch only; models as pod_run.sh.
# Uploaded as bundle/pod_run.sh (pod_session.sh runs that name), with gqz_stream.patch, idx8_gguf.py, df11pack, C1p.txt.
set -uo pipefail
W=/workspace; B=$W/bundle; O=$W/out; mkdir -p $O
LOG=$O/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
MAXH=${MAXH:-3}
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep $((MAXH * 3600)); echo "self stop after $MAXH h" >> "$LOG"; { runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"; } ) > /dev/null 2>&1 &
log "gpu: $(nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm --format=csv,noheader); cpu: $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); disk $(df -h $W | awk 'NR==2{print $4}') free"
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
export PATH=/usr/local/cuda/bin:$PATH
if ! command -v nvcc > /dev/null; then
  log "no nvcc: installing the CUDA toolkit"
  apt-get update -qq && apt-get install -y -qq cuda-toolkit-12-8 > $O/apt_cuda.log 2>&1 || { log "FATAL: no nvcc"; exit 1; }
fi
log "nvcc: $(nvcc --version | tail -2 | head -1)"
command -v cmake > /dev/null || { apt-get update -qq; apt-get install -y -qq cmake > /dev/null 2>&1; }
nvidia-smi -q > $O/nvidia_smi_q.txt 2>&1

log "== llama.cpp at 8f97d82da, reference and patched"
[ -d $W/ref ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp $W/ref
(cd $W/ref && git checkout -q 8f97d82da) || { log "FATAL: checkout"; exit 1; }
[ -d $W/ours ] || { cp -a $W/ref $W/ours && (cd $W/ours && git apply $B/gqz_stream.patch) || { log "FATAL: patch"; exit 1; }; }
build() { local d=$1; shift; cmake -S $W/$d -B $W/$d/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CC -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake_$d.log 2>&1 &&
  cmake --build $W/$d/build --target "$@" -j$(nproc) > $O/build_$d.log 2>&1; }
t0=$(date +%s); build ours llama-bench llama-gqz-prof llama-batched-bench; rc=$?; log "patched build exit $rc, $(( $(date +%s) - t0 )) s"
[ $rc = 0 ] || { grep -m5 -i error $O/build_ours.log | cut -c1-200 | tee -a $LOG; exit 1; }
LC=$W/ours/build/bin

log "== models"
python3 -m venv --system-site-packages $W/venv && $W/venv/bin/pip install -q numpy sentencepiece 'transformers==4.57.6' 'protobuf<5' safetensors huggingface_hub > $O/pip.log 2>&1; log "pip exit $?"
PY=$W/venv/bin/python
chmod +x $B/df11pack; $B/df11pack --version > /dev/null 2>&1 || log "df11pack binary does not run here"
get() { local k=$1 repo=$2 rev=$3; [ -f $W/$k-bf16.gguf ] && return
  $PY - "$W/hf_$k" "$repo" "$rev" <<'PY' >> $LOG 2>&1
import sys
from huggingface_hub import snapshot_download
d, repo, rev = sys.argv[1:4]
snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE*", "*.model"])
print("downloaded", repo, rev)
PY
  PYTHONPATH=$W/ours/gguf-py $PY $W/ours/convert_hf_to_gguf.py $W/hf_$k --outtype bf16 --outfile $W/$k-bf16.gguf > $O/convert_$k.log 2>&1; log "convert $k exit $?"
  PYTHONPATH=$W/ours/gguf-py $PY $B/idx8_gguf.py --stages export compress pack --src $W/$k-bf16.gguf --work $W/idx8_$k --out $W/$k-idx8.gguf --df11pack $B/df11pack > $O/idx8_$k.log 2>&1; log "idx8 $k exit $?"
  rm -rf $W/hf_$k $W/idx8_$k/st $W/idx8_$k/df11; }
get q15 Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
(cd $W && sha256sum q15-bf16.gguf q15-idx8.gguf ) > $O/sha256.txt 2>&1
(cd $W && ls -l *.gguf | awk '{print $5, $NF}') >> $LOG

log "== x3 and columns"
P=$LC/llama-gqz-prof; BB=$LC/llama-batched-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; cd $W
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
ccnt() { for n in 8 3; do grep "X3_COLS_CHECK .* nc $n:" $1 | awk -v n=$n '{w+=$(NF-3); x+=$(NF-1); t++} END {printf "nc %d: %d tensors, %d weights, %d wrong; ", n, t, w, x}'; done; }
bb() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on "$@" > $O/bb_$l.out 2> $O/bb_$l.err; local rc=$?
  log "bb $l: exit $rc"; grep -E '^\|\s+128' $O/bb_$l.out | tr -s ' ' | sed 's/^/    /' | tee -a $LOG; }
R="LLAMA_IDX8_X3_ROWS=2 LLAMA_IDX8_X3_COLS=8"
env $L $R LLAMA_IDX8_CHECK=1 $P -m $W/q15-idx8.gguf -f $B/C1p.txt -np 8 -n 1 > $O/chk_q15.out 2> $O/chk_q15.err; log "check q15 rows: exit $?, $(cnt $O/chk_q15.err); $(ccnt $O/chk_q15.err)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2 > $O/clock.csv 2>&1 &
M=$!
for r in 1 2; do
  bb q15_plain_r$r "" $W/q15-bf16.gguf
  bb q15_rows8_r$r "$L LLAMA_IDX8_X3_ROWS=1 LLAMA_IDX8_X3_COLS=8" $W/q15-idx8.gguf
  bb q15_rows8one_r$r "$L $R" $W/q15-idx8.gguf
  bb q15_cols8_r$r "$L LLAMA_IDX8_X3_ROWS=0 LLAMA_IDX8_X3_COLS=8" $W/q15-idx8.gguf
  bb q15_slot_r$r "$L LLAMA_IDX8_X3_COLS=0" $W/q15-idx8.gguf
done
kill $M
log "ALL_DONE"
