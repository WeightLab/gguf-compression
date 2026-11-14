#!/bin/bash
# One rented GPU, end to end (PREDICTIONS BG): llama.cpp 8f97d82da with and without gqz_stream.patch built for this GPU,
# Qwen2.5-1.5B-Instruct and granite-3.1-1b-a400m-instruct converted to BF16 GGUF and idx8, Qwen2.5 quantized to Q4_K_M,
# then autotune.py on each (switches, checks, reference comparison). Bundle in /workspace/bundle (pod_session.sh uploads it):
# gqz_stream.patch, autotune.py, idx8_gguf.py, df11pack (binary), C1p.txt, this script.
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
t0=$(date +%s); build ref llama-bench llama-quantize; log "reference build exit $?, $(( $(date +%s) - t0 )) s"
t0=$(date +%s); build ours llama-bench llama-perplexity llama-gqz-prof llama-idx8-check; rc=$?; log "patched build exit $rc, $(( $(date +%s) - t0 )) s"
[ $rc = 0 ] || { grep -m5 -i error $O/build_ours.log | cut -c1-200 | tee -a $LOG; exit 1; }
LC=$W/ours/build/bin; REF=$W/ref/build/bin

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
get granite ibm-granite/granite-3.1-1b-a400m-instruct 0da7a48b0276d500ce5922fd2b33944091fc6c09
[ -f $W/q15-Q4_K_M.gguf ] || { $REF/llama-quantize $W/q15-bf16.gguf $W/q15-Q4_K_M.gguf Q4_K_M $(nproc) > $O/quantize.log 2>&1; log "quantize exit $?"; }
(cd $W && sha256sum q15-bf16.gguf q15-idx8.gguf granite-bf16.gguf granite-idx8.gguf q15-Q4_K_M.gguf) > $O/sha256.txt 2>&1
(cd $W && ls -l *.gguf | awk '{print $5, $NF}') >> $LOG

log "== autotune"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2 > $O/clock.csv 2>&1 &
M=$!
cd $B
for job in "q15_bf16 --model $W/q15-bf16.gguf --coded $W/q15-idx8.gguf" "granite_bf16 --model $W/granite-bf16.gguf --coded $W/granite-idx8.gguf" "q15_q4km --model $W/q15-Q4_K_M.gguf"; do
  set -- $job; n=$1; shift
  t0=$(date +%s); python3 autotune.py --bin $LC --ref-bin $REF --text C1p.txt --out $O/$n "$@" > $O/$n.stdout 2>&1; rc=$?
  log "autotune $n: exit $rc, $(( $(date +%s) - t0 )) s; alerts: $(sed -n '/^## Alerts/,$p' $O/$n/report.md 2>/dev/null | tail -n +3 | wc -l)"
done
kill $M
log "ALL_DONE"
