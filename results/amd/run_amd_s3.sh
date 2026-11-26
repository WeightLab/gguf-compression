#!/bin/bash
# Third MI300X droplet (2026-11-26): AM3-AM6 and AMA with gqz_stream_v1.patch as of 2bf2a6a7 (GPU path enabled on HIP:
# CMake and ROCm buffer names), not built before. Run in tmux on a fresh droplet (ROCm 10.2 image) from /root/g/repo.
# Setup, builds, a gate (the live idx8 check must print check lines, or nothing else runs), then run_amd.sh with
# SKIP_AM2=1 (AM2 was complete in attempt 2), then run_at_amd.sh. Ends with S3_DONE.
set -uo pipefail
G=/root/g; O=$G/out3; mkdir -p $O $G/w /root/x /root/w; LOG=$O/s3.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
log "start; repo $(cat $G/repo/COMMIT)"
python3 -c "import ensurepip" 2>/dev/null || apt-get install -y -qq python3-venv >> $LOG 2>&1
V=/root/x/venv; [ -x $V/bin/python ] || python3 -m venv $V
$V/bin/pip install -q -U pip >> $LOG 2>&1
# torch for convert_hf_to_gguf.py only (CPU wheel: the GPU is not used there); cupy not needed in AM3-AM6
$V/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu >> $LOG 2>&1
$V/bin/pip install -q numpy huggingface_hub safetensors zstandard 'transformers==5.17.0' sentencepiece protobuf >> $LOG 2>&1
$V/bin/pip freeze > $O/pip_freeze.txt
# Qwen3-8B safetensors for AM6 (same revision as idx8-kernels' sessions), in the background during the builds
( $V/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_dir='/root/w/src8', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*', 'vocab.json', 'merges.txt'], max_workers=16)" > $O/download8.log 2>&1; echo "download8 exit $?" >> $O/download8.log ) &
DL=$!
# The two Llama files of AM5 (run_amd.sh downloads them in AM2, skipped here)
mkdir -p $G/w/models
$V/bin/python - $G/w/models <<'PY' >> $LOG 2>&1
import sys
from huggingface_hub import hf_hub_download
for f in ("Llama-3.2-1B-Instruct-Q8_0.gguf", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"):
    hf_hub_download("bartowski/Llama-3.2-1B-Instruct-GGUF", f, revision="067b946cf014b7c697f3654f621d577a3e3afd1c", local_dir=sys.argv[1])
    print("downloaded", f, flush=True)
PY
(cd $G/w/models && sha256sum Llama-3.2-1B-Instruct-Q8_0.gguf Llama-3.2-1B-Instruct-Q4_K_M.gguf) | tee -a $LOG
S=$G/w/v1-stock; P=$G/w/v1-gqz
if [ -x $P/build-hip/bin/llama-gqz-prof ] && [ -x $S/build-hip/bin/llama-bench ]; then log "builds present: reused"; else
for t in $S $P; do rm -rf $t; mkdir -p $t; tar -xzf $G/in/llama-v1.0.0.tar.gz -C $t; done
(cd $P && patch -p1 --no-backup-if-mismatch < $G/repo/llamacpp_gqz/gqz_stream_v1.patch > $O/patch_apply.log 2>&1) || { log "FATAL: patch"; exit 1; }
command -v cmake > /dev/null || apt-get install -y -qq cmake >> $LOG 2>&1
build() { local tree=$1 targets=$2 t0=$(date +%s)
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S $tree -B $tree/build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx942 \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake_$(basename $tree).log 2>&1 &&
    cmake --build $tree/build-hip --target $targets -j10 > $O/build_$(basename $tree).log 2>&1; local rc=$?
  log "build $(basename $tree): exit $rc, $(( $(date +%s) - t0 )) s"; return $rc; }
build $S "llama-bench llama-perplexity" & B1=$!
build $P "llama-bench llama-perplexity llama-gqz-unpack llama-gqz-prof llama-idx8-check"; rp=$?
wait $B1
fi; rp=${rp:-0}
[ $rp = 0 ] || { grep -m8 "error:" $O/build_v1-gqz.log | cut -c1-220 | tee -a $LOG; log "FATAL: patched build"; exit 1; }
# Gate: the idx8 live path must run on the GPU (attempt 2 decoded on the CPU and printed no check lines). The check
# runs in the fused path only (idx8-live.cu: fused_check), so the gate uses LIVE=2 + FUSED (s3 attempt 1 used LIVE=1).
BP=$P/build-hip/bin
LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $G/in/model-idx8.gguf -f $G/in/C1p.txt -np 8 -n 1 -ngl 99 > $O/gate.out 2> $O/gate.err; rc=$?
n=$(grep -c -E "(IDX8|X3_DECODE|X3_COLS)_CHECK " $O/gate.err); log "gate: exit $rc, $n check lines; $(grep -m2 -i -E 'live|decoded at load' $O/gate.err | cut -c1-160 | paste -sd' ')"
[ "$n" -gt 0 ] || { log "FATAL: the live path did not run; nothing else run"; exit 1; }
wait $DL; log "$(tail -1 $O/download8.log)"
# AM3-AM6 (run_amd.sh reuses these builds and skips AM2), then AMA
mkdir -p $G/w/models
( cd $G/repo && SKIP_AM2=1 O=$G/out_am bash results/amd/run_amd.sh ) > $O/run_amd.stdout 2>&1; log "run_amd.sh: exit $?"
( cd $G/repo && O=$G/out_at bash results/amd/run_at_amd.sh ) > $O/run_at.stdout 2>&1; log "run_at_amd.sh: exit $?"
log "S3_DONE"
