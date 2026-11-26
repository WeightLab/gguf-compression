#!/bin/bash
# PREDICTIONS AMA (2026-11-26): autotune on the MI300X (HIP build of v1.0.0 + gqz_stream_v1.patch), after run_amd.sh.
# A small dense file and a MoE file as downloaded (stock llama.cpp through --ref-bin, and our build with its defaults),
# then tuned; and the Qwen3-0.6B BF16 file with its idx8 file. Run in tmux on the droplet; ends with AMA_DONE.
set -uo pipefail
IN=${IN:-/root/g/in}; REPO=${REPO:-/root/g/repo}; W=${W:-/root/g/w}; O=${O:-/root/g/out_at}; mkdir -p $O $W/models
PY=${PY:-/root/x/venv/bin/python}; BS=$W/v1-stock/build-hip/bin; BP=$W/v1-gqz/build-hip/bin
LOG=$O/run_at.log; log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
log "start; repo $(cat $REPO/COMMIT); autotune $(sha256sum $REPO/autotune/autotune.py | cut -c1-16)"
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c -t 2>&1 | grep -v -E "^\s*$|JPEG|VCN"; sleep 2; done) > $O/gpu_monitor.txt 2>&1 &
MON=$!
$PY - $W/models <<'PY' >> $LOG 2>&1
import sys
from huggingface_hub import HfApi, hf_hub_download
d = sys.argv[1]
for repo, rev, f in (
    ("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "9eadc66189c7641e1ddd226b8267a9119b2ce2d4", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"),
    ("bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF", None, "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"),
):
    rev = rev or HfApi().model_info(repo).sha
    hf_hub_download(repo, f, revision=rev, local_dir=d)
    print("downloaded", repo, rev, f, flush=True)
PY
(cd $W/models && sha256sum Qwen2.5-1.5B-Instruct-Q4_K_M.gguf DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf) | tee -a $LOG
at() { local tag=$1; shift; log "autotune $tag start"
  (cd $O && COMMIT=$(cat $REPO/COMMIT) timeout 5400 python3 $REPO/autotune/autotune.py --bin $BP --ref-bin $BS "$@" --text $IN/C1p.txt \
     --out $O/at_$tag > $O/at_$tag.stdout 2> $O/at_$tag.stderr); local rc=$?
  log "autotune $tag: exit $rc"
  grep -E "^Suggested|GPU check|tokens|KLD|stock|Alerts|kept|chosen" $O/at_$tag/report.md 2>/dev/null | head -20 | cut -c1-300 | tee -a $LOG
  grep -v '^# ' $O/at_$tag/best_plain.env 2>/dev/null | tee -a $LOG; rm -f $O/at_$tag/*.kld; }
at dense_q15_q4km --model $W/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
at moe_dscv2lite_q4km --model $W/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf
at idx8_qwen3_06b --model $IN/model-bf16.gguf --coded $IN/model-idx8.gguf
kill $MON; log "AMA_DONE"
