#!/bin/bash
# Fourth MI300X droplet (2026-11-26): setup, the patched llama.cpp HIP build, idx8-kernels' pod/run_mi300x3.sh (half-stage
# v4, DF11 bits), then results/amd/run_am7.sh (llama.cpp launch switches, kernel trace). Run in tmux on a fresh ROCm 10.2
# droplet with /root/g/{repo,in} and /root/k/{idx8-kernels,df11-kernels}/cuda shipped. Ends with S4_DONE.
set -uo pipefail
G=/root/g; O=$G/out_s4; mkdir -p $O /root/x/bin /root/w; LOG=$O/s4.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
log "start; gguf $(cat $G/repo/COMMIT), idx8 $(cat /root/k/idx8-kernels/cuda/COMMIT), df11 $(cat /root/k/df11-kernels/cuda/COMMIT)"
for i in $(seq 120); do fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1 || break; sleep 5; done   # do-agent's install
python3 -c "import ensurepip" 2>/dev/null || apt-get install -y -qq python3-venv >> $LOG 2>&1
command -v cmake > /dev/null || apt-get install -y -qq cmake >> $LOG 2>&1
V=/root/x/venv; [ -x $V/bin/python ] || python3 -m venv --system-site-packages $V
$V/bin/pip install -q -U pip >> $LOG 2>&1
$V/bin/pip install -q --pre "torch==2.16.0.dev20261125+rocm10.2" --index-url https://download.pytorch.org/whl/nightly/rocm10.2 \
    --extra-index-url https://pypi.org/simple >> $LOG 2>&1 || $V/bin/pip install -q --pre torch \
    --index-url https://download.pytorch.org/whl/nightly/rocm10.2 --extra-index-url https://pypi.org/simple >> $LOG 2>&1
$V/bin/pip install -q numpy cupy-rocm-7-0 huggingface_hub safetensors pyarrow accelerate 'transformers==5.17.0' tqdm zstandard sentencepiece protobuf >> $LOG 2>&1
$V/bin/python -c "import torch, cupy; print('torch', torch.__version__, torch.version.hip, 'cupy', cupy.__version__)" 2>&1 | tee -a $LOG
cp $G/repo/bin/df11pack /root/x/bin/
P=$G/w/v1-gqz; mkdir -p $P; tar -xzf $G/in/llama-v1.0.0.tar.gz -C $P
(cd $P && patch -p1 --no-backup-if-mismatch < $G/repo/llamacpp_gqz/gqz_stream_v1.patch > $O/patch_apply.log 2>&1) || { log "FATAL: patch"; exit 1; }
t0=$(date +%s)
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S $P -B $P/build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx942 -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF > $O/cmake.log 2>&1 && cmake --build $P/build-hip --target llama-bench llama-perplexity llama-gqz-prof -j20 > $O/build.log 2>&1
log "build: exit $?, $(( $(date +%s) - t0 )) s"
(cd /root/k/idx8-kernels/cuda && VENV=$V DF11=/root/k/df11-kernels/cuda bash pod/run_mi300x3.sh) > $O/mi300x3.stdout 2>&1; log "run_mi300x3.sh: exit $?"
(cd $G/repo && bash results/amd/run_am7.sh) > $O/am7.stdout 2>&1; log "run_am7.sh: exit $?"
log "S4_DONE"
