#!/bin/bash
# One rented GPU (PREDICTIONS BN): the x3 form (LLAMA_IDX8_X3) against idx8 coded and plain BF16, and the granite prompt warm-up
# of section 70 (CUDA_MODULE_LOADING=EAGER, 10 repetitions). llama.cpp 8f97d82da with gqz_stream.patch only; models as pod_run.sh.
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
t0=$(date +%s); build ours llama-bench llama-gqz-prof; rc=$?; log "patched build exit $rc, $(( $(date +%s) - t0 )) s"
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
get granite ibm-granite/granite-3.1-1b-a400m-instruct 0da7a48b0276d500ce5922fd2b33944091fc6c09
(cd $W && sha256sum q15-bf16.gguf q15-idx8.gguf granite-bf16.gguf granite-idx8.gguf ) > $O/sha256.txt 2>&1
(cd $W && ls -l *.gguf | awk '{print $5, $NF}') >> $LOG

log "== x3"
P=$LC/llama-gqz-prof; BB=$LC/llama-bench; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; X="LLAMA_IDX8_X3=1"; cd $W
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
dcnt() { grep X3_DECODE_CHECK $1 | awk '{w+=$(NF-3); x+=$(NF-1)} END {print "decode_x3", w, "weights,", x, "wrong"}'; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f $B/C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  log "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), load_ms $(grep -m1 load_ms $O/tok_$l.out | cut -d' ' -f2), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  log "bench $l: exit $rc, $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d d%d %.2f samples %s;' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts'], ' '.join('%.1f' % x for x in j['samples_ts'])), end=' ')
" 2>/dev/null)"; }
for m in q15 granite; do
  env $L $X LLAMA_IDX8_CHECK=1 $P -m $W/$m-idx8.gguf -f $B/C1p.txt -np 8 -n 1 > $O/chk_$m.out 2> $O/chk_$m.err; log "check x3 $m: exit $?, $(cnt $O/chk_$m.err); $(dcnt $O/chk_$m.err)"
done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2 > $O/clock.csv 2>&1 &
M=$!
for r in 1 2; do for m in q15 granite; do tok ${m}_plain_r$r "" $W/$m-bf16.gguf; tok ${m}_idx8_r$r "$L" $W/$m-idx8.gguf; tok ${m}_x3_r$r "$L $X" $W/$m-idx8.gguf; done; done
for r in 1 2; do for m in q15 granite; do
  bench ${m}_plain_r$r "" $W/$m-bf16.gguf -p 512 -n 128 -r 3
  bench ${m}_idx8_r$r "$L" $W/$m-idx8.gguf -p 512 -n 128 -r 3
  bench ${m}_x3_r$r "$L $X" $W/$m-idx8.gguf -p 512 -n 128 -r 3
done; done
log "== granite prompt warm-up (section 70)"
for r in 1 2; do
  bench warm_idx8_r$r "$L" $W/granite-idx8.gguf -p 512 -n 0 -r 10
  bench warm_idx8_eager_r$r "$L CUDA_MODULE_LOADING=EAGER" $W/granite-idx8.gguf -p 512 -n 0 -r 10
  bench warm_x3_r$r "$L $X" $W/granite-idx8.gguf -p 512 -n 0 -r 10
  bench warm_plain_r$r "" $W/granite-bf16.gguf -p 512 -n 0 -r 10
done
kill $M
log "ALL_DONE"
