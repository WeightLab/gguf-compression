#!/bin/bash
# One rented GPU (PREDICTIONS BP): mixed-precision-quantization's Qwen3-0.6B files (sessions K, L, N, QAT runs 3-4) and llama.cpp's
# files of similar size, in llama.cpp 8f97d82da with and without gqz_stream.patch: KLD against the BF16 file on the same GPU, speed,
# and the files with BF16 tensors also coded (idx8 file, x3 in VRAM by default). Uploaded as bundle/pod_run.sh with gqz_stream.patch,
# idx8_gguf.py, df11pack, C1p.txt, sha256.txt and the GGUF files in their work/ subfolders (list in sha256.txt).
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
t0=$(date +%s); build ours llama-bench llama-gqz-prof llama-perplexity; rc=$?; log "patched build exit $rc, $(( $(date +%s) - t0 )) s"
[ $rc = 0 ] || { grep -m5 -i error $O/build_ours.log | cut -c1-200 | tee -a $LOG; exit 1; }
LC=$W/ours/build/bin; REF=$W/ref/build/bin
t0=$(date +%s); build ref llama-bench llama-perplexity; log "reference build exit $?, $(( $(date +%s) - t0 )) s"

log "== files"
python3 -m venv --system-site-packages $W/venv && $W/venv/bin/pip install -q numpy > $O/pip.log 2>&1; log "pip exit $?"
PY=$W/venv/bin/python; chmod +x $B/df11pack
(cd $B && sha256sum -c sha256.txt) > $O/sha256_check.txt 2>&1; log "sha256 check exit $?"
BF=$B/llamacpp_m3/model-bf16.gguf
CODE="session_l_gguf/l_T1_k-bf16_emb session_k_gguf/k_Q8_0_k-bf16 session_k_gguf/k_Q4_K_M_k-exact r4_gguf/m_l_Q8_0_k-bf16_emb r4_gguf/q_m_l_Q8_0_k-bf16_emb-qat llamacpp_m3/model-bf16"
REST="r4_gguf/m_l_Q6_K-def_k-only_emb r4_gguf/q_m_l_Q6_K-def_k-only_emb-qat m_gguf/m_l_Q4_K_M-def_k-only_emb m_gguf/q_m_l_Q4_K_M-def_k-only_emb-qat n_gguf/n_4.00_k-only_emb llamacpp_m3/Q8_0 llamacpp_m3/Q6_K-imat-defemb llamacpp_m3/Q4_K_M-imat-defemb llamacpp_m3/Q3_K_S-imat-defemb"
for f in $CODE; do n=$(basename $f); PYTHONPATH=$W/ours/gguf-py $PY $B/idx8_gguf.py --stages export compress pack --src $B/$f.gguf --work $W/idx8_$n --out $W/$n-idx8.gguf --df11pack $B/df11pack > $O/idx8_$n.log 2>&1; log "idx8 $n: exit $?, $(stat -c %s $W/$n-idx8.gguf 2>/dev/null) bytes"; rm -rf $W/idx8_$n; done
(cd $W && sha256sum *-idx8.gguf) > $O/sha256_idx8.txt 2>&1

log "== checks, KLD, speed"
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; cd $W
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
dcnt() { grep X3_DECODE_CHECK $1 | awk '{w+=$(NF-3); x+=$(NF-1)} END {print "decode_x3", w, "weights,", x, "wrong"}'; }
for f in $CODE; do n=$(basename $f)
  env $L LLAMA_IDX8_CHECK=1 $LC/llama-gqz-prof -m $W/$n-idx8.gguf -f $B/C1p.txt -np 8 -n 1 > $O/chk_$n.out 2> $O/chk_$n.err; log "check $n coded: exit $?, $(cnt $O/chk_$n.err); $(dcnt $O/chk_$n.err)"
done
a=(-f $B/C1p.txt -c 512 -b 512 -ub 512 -ngl 99)
$LC/llama-perplexity -m $BF "${a[@]}" --kl-divergence-base $W/base.kld > $O/kl_base.log 2>&1; log "kld base (BF16, ours, GPU): exit $?, $(grep -m1 -E 'Final estimate' $O/kl_base.log)"
kl() { local l=$1 e=$2 bin=$3 m=$4; env $e $bin/llama-perplexity -m $m "${a[@]}" --kl-divergence-base $W/base.kld --kl-divergence > $O/kl_$l.log 2>&1; local rc=$?
  log "kld $l: exit $rc: $(grep -E 'Mean    KLD|Maximum KLD|Same top|Mean PPL\(Q\)' $O/kl_$l.log | tr -s ' ' | tr '\n' ' ')"; }
for f in $CODE $REST; do n=$(basename $f); kl ${n}_ours "" $LC $B/$f.gguf; kl ${n}_ref "" $REF $B/$f.gguf; done
for f in $CODE; do n=$(basename $f); kl ${n}_coded "$L" $LC $W/$n-idx8.gguf; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2 > $O/clock.csv 2>&1 &
M=$!
bench() { local l=$1 e=$2 bin=$3 m=$4; env $e $bin/llama-bench -m $m -p 512 -n 128 -r 3 -fa 1 -o jsonl > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  log "bench $l: exit $rc, $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d %.2f+-%.2f;' % (j['n_prompt'], j['n_gen'], j['avg_ts'], j['stddev_ts']), end=' ')
" 2>/dev/null)"; }
for r in 1 2; do
  for f in $CODE $REST; do n=$(basename $f); bench ${n}_ours_r$r "" $LC $B/$f.gguf; bench ${n}_ref_r$r "" $REF $B/$f.gguf; done
  for f in $CODE; do n=$(basename $f); bench ${n}_coded_r$r "$L" $LC $W/$n-idx8.gguf; bench ${n}_coded_idx8_r$r "$L LLAMA_IDX8_X3=0" $LC $W/$n-idx8.gguf; done
done
kill $M
log "ALL_DONE"
