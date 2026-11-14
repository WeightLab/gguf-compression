#!/bin/bash
# One rented GPU (PREDICTIONS AT, section 88): autotune as of section 87 (best of three processes, warps x rows
# switches, KV cache step) with our patch on three quantized files, and a second run on one of them. llama.cpp 8f97d82da
# + gqz_stream.patch. Uploaded as bundle/pod_run.sh (pod_session.sh runs that name), with gqz_stream.patch,
# autotune.py, C1p.txt, COMMIT.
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
COMMIT=$(cat $B/COMMIT 2>/dev/null || echo unknown); export COMMIT; log "repo commit $COMMIT; C1p.txt $(sha256sum $B/C1p.txt | cut -c1-16)"
nvidia-smi -q > $O/nvidia_smi_q.txt 2>&1

log "== downloads (in the background)"
python3 -m venv $W/venv && $W/venv/bin/pip install -q huggingface_hub > $O/pip.log 2>&1
(
$W/venv/bin/python - $W/models <<'PY'
import sys
from huggingface_hub import hf_hub_download
d = sys.argv[1]
for repo, rev, files in (
    ("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "9eadc66189c7641e1ddd226b8267a9119b2ce2d4", ["Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"]),
    ("bartowski/gemma-2-2b-it-GGUF", "855f67caed130e1befc571b52bd181be2e858883", ["gemma-2-2b-it-Q4_K_M.gguf"]),
    ("Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077", ["Qwen3-1.7B-Q8_0.gguf"]),
):
    for f in files:
        hf_hub_download(repo, f, revision=rev, local_dir=d)
        print("downloaded", repo, rev, f, flush=True)
PY
echo "downloads exit $?"
) > $O/downloads.log 2>&1 &
DL=$!

log "== llama.cpp at 8f97d82da + gqz_stream.patch"
[ -d $W/ours ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp $W/ours
(cd $W/ours && git checkout -q 8f97d82da && git apply $B/gqz_stream.patch) || { log "FATAL: checkout or patch"; exit 1; }
t0=$(date +%s)
cmake -S $W/ours -B $W/ours/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CC -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake.log 2>&1 &&
  cmake --build $W/ours/build --target llama-bench llama-perplexity llama-gqz-prof -j$(nproc) > $O/build.log 2>&1; rc=$?
log "build exit $rc, $(( $(date +%s) - t0 )) s; $(grep -E '^GGML_CUDA_FA_QUANTS' $W/ours/build/CMakeCache.txt)"
[ $rc = 0 ] || { grep -m5 -i error $O/build.log | cut -c1-200 | tee -a $LOG; exit 1; }
wait $DL; log "$(tail -1 $O/downloads.log)"
(cd $W/models && sha256sum *.gguf) > $O/sha256.txt; cat $O/sha256.txt >> $LOG
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2 > $O/clock.csv 2>&1 &
CLK=$!
G=$W/models
run_at() { local tag=$1 m=$2; log "autotune $tag start"
  python3 $B/autotune.py --bin $W/ours/build/bin --model $m --text $B/C1p.txt --out $O/at_$tag > $O/at_$tag.stdout 2> $O/at_$tag.stderr; local rc=$?
  log "autotune $tag: exit $rc"; grep -E "LLAMA_MMVQ_(PLAIN|FUSED) \(|^Suggested|slower at depth" $O/at_$tag/report.md | cut -c1-400 | tee -a $LOG
  grep -v '^# ' $O/at_$tag/best_plain.env | tee -a $LOG; rm -f $O/at_$tag/base.kld $O/at_$tag/kv_base.kld; }
run_at q15_q4km $G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
run_at g2_q4km $G/gemma-2-2b-it-Q4_K_M.gguf
run_at q3_q8 $G/Qwen3-1.7B-Q8_0.gguf
run_at g2_q4km_again $G/gemma-2-2b-it-Q4_K_M.gguf
kill $CLK
log "ALL_DONE"
