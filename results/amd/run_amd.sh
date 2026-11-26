#!/bin/bash
# First AMD run of gguf-compression (PREDICTIONS AM, 2026-11-26): one MI300X (gfx942, wave64), ROCm 10.2. Run in tmux on
# the droplet, after idx8-kernels' pod/run_mi300x2.sh (it leaves /root/x/venv with numpy, cupy, torch, and the Qwen3-8B
# safetensors in /root/w/src8). Writes $O; ends with AM_DONE.
#   AM1 builds: stock v1.0.0 and v1.0.0 + llamacpp_gqz/gqz_stream_v1.patch, GGML_HIP for gfx942
#   AM2 gpu_decode.py through cupy (HIP) on the five section-10 files at B = 256: byte for byte, kernel time
#   AM3 GQZ2 in llama.cpp: unpack byte for byte; KLD of the .gqz (decoded at load, and LLAMA_GQZ_LIVE=1) to the .gguf
#   AM4 idx8 coded in VRAM (Qwen3-0.6B): LLAMA_IDX8_CHECK, tokens and KLD plain against coded; a ballot mutant
#   AM5 speed, llama-bench: stock and patched on the plain files, idx8 coded (per layer and fused), 3 rounds alternated
#   AM6 Qwen3-8B BF16: converted, idx8 file written, check, KLD, speed (the size where the MI300X is not launch-bound)
# Inputs in $IN: llama-v1.0.0.tar.gz (git archive v1.0.0), model-bf16.gguf, model-idx8.gguf, 16_model-bf16_B256.gqz,
# C1p.txt; the repo bundle in $REPO (gguf-compression at its commit, mixed-precision-quantization's scripts/idx8_gguf.py).
set -uo pipefail
IN=${IN:-/root/g/in}; REPO=${REPO:-/root/g/repo}; W=${W:-/root/g/w}; O=${O:-/root/g/out}; mkdir -p $W $O
PY=${PY:-/root/x/venv/bin/python}; J=$(nproc)
LOG=$O/run_amd.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
step() { local name=$1; shift; env "$@" > $O/$name.out 2> $O/$name.err; local rc=$?; log "$name: exit $rc"; return $rc; }
kld() { grep -E 'Mean +KLD|Same top' $O/$1.out | tr -s ' ' | paste -sd' '; }
checks() { grep -E '(IDX8|X3_DECODE|X3_COLS)_CHECK ' $O/$1.err | awk -F' wrong' '{n=split($1,a," "); w+=a[n]; c++} END {print c+0 " checks, " w+0 " wrong"}'; }
pgrep -x "llama-bench|llama-perplexity" > /dev/null && { echo "another run is active"; exit 1; }

log "start; repo $(cat $REPO/COMMIT 2>/dev/null); $(nproc) CPUs; $(ls -d /opt/rocm/core-* | tail -1)"
$PY -c "import zstandard" 2>/dev/null || $(dirname $PY)/pip install -q zstandard >> $LOG 2>&1   # gguf_pack.py on Python < 3.14
DF=$REPO/bin/df11pack; log "df11pack: $($DF --version 2>&1)"
(cd $IN && sha256sum *) > $O/inputs.sha256; cat $O/inputs.sha256 | cut -c1-16,65- | tee -a $LOG
{ amd-smi version; amd-smi static -g 0 | head -60; hipconfig --version; cmake --version | head -1; } > $O/env.txt 2>&1
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c -t 2>&1 | grep -v -E "^\s*$|JPEG|VCN"; sleep 2; done) > $O/gpu_monitor.txt 2>&1 &
MON=$!
finish() { kill $MON 2>/dev/null; log "AM_DONE"; exit 0; }

# ---------------------------------------------------------------- AM1 builds (in the background while AM2 runs)
S=$W/v1-stock; P=$W/v1-gqz
if [ -x $P/build-hip/bin/llama-gqz-prof ] && [ -x $S/build-hip/bin/llama-bench ]; then
  log "builds present: reused ($P has the HIP fixes of attempt 1, now in gqz_stream_v1.patch)"; SKIPB=1
else SKIPB=0
  for t in $S $P; do rm -rf $t; mkdir -p $t; tar -xzf $IN/llama-v1.0.0.tar.gz -C $t; done
  (cd $P && patch -p1 --no-backup-if-mismatch < $REPO/llamacpp_gqz/gqz_stream_v1.patch > $O/patch_apply.log 2>&1) || { log "FATAL: patch"; finish; }
fi
command -v cmake > /dev/null || apt-get install -y -qq cmake > /dev/null 2>&1
build() { local tree=$1 targets=$2 t0=$(date +%s)
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S $tree -B $tree/build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx942 \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake_$(basename $tree).log 2>&1 &&
    cmake --build $tree/build-hip --target $targets -j$((J / 2)) > $O/build_$(basename $tree).log 2>&1; local rc=$?
  echo "build $(basename $tree): exit $rc, $(( $(date +%s) - t0 )) s" >> $O/builds.txt; return $rc; }
if [ $SKIPB = 0 ]; then
( build $S "llama-bench llama-perplexity" ) &
B1=$!
( build $P "llama-bench llama-perplexity llama-gqz-unpack llama-gqz-prof llama-idx8-check" ) &
B2=$!
else B1=; B2=; fi

# ---------------------------------------------------------------- AM2 gpu_decode.py through cupy
if [ "${SKIP_AM2:-0}" = 1 ]; then log "AM2 skipped (SKIP_AM2=1: done in an earlier attempt)"; else
log "== AM2 downloads and containers"
mkdir -p $W/models
$PY - $W/models <<'PY' >> $LOG 2>&1
import sys
from huggingface_hub import hf_hub_download
d = sys.argv[1]
for repo, rev, f in (
    ("bartowski/Llama-3.2-1B-Instruct-GGUF", "067b946cf014b7c697f3654f621d577a3e3afd1c", "Llama-3.2-1B-Instruct-Q8_0.gguf"),
    ("bartowski/Llama-3.2-1B-Instruct-GGUF", "067b946cf014b7c697f3654f621d577a3e3afd1c", "Llama-3.2-1B-Instruct-Q6_K.gguf"),
    ("bartowski/Llama-3.2-1B-Instruct-GGUF", "067b946cf014b7c697f3654f621d577a3e3afd1c", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
    ("bartowski/Llama-3.2-1B-Instruct-GGUF", "067b946cf014b7c697f3654f621d577a3e3afd1c", "Llama-3.2-1B-Instruct-IQ4_XS.gguf"),
    ("gianni-cor/bitnet_b1_58-large-TQ2_0", "e3131d78f06395ab62f7e7fb6c9ae9c00d829db0", "bitnet_b1_58-large-TQ2_0.gguf"),
):
    hf_hub_download(repo, f, revision=rev, local_dir=d)
    print("downloaded", repo, rev, f, flush=True)
PY
for s in bitnet_b1_58-large-TQ2_0; do [ -f $W/models/$s.gguf ] || { [ -f $IN/$s.gguf ] && cp $IN/$s.gguf $W/models/ && log "$s: from $IN (its Hugging Face repo answered 401 on 2026-11-26)"; }; done
(cd $W/models && sha256sum *.gguf) > $O/models.sha256
# The SHA-256 of section 10's files (results/model_sha256.txt): the downloads must be those files.
grep -E "models/(Llama-3.2-1B-Instruct-(Q8_0|Q6_K|Q4_K_M|IQ4_XS)|bitnet_b1_58-large-TQ2_0)\.gguf" $REPO/results/model_sha256.txt \
  | sed 's|models/||' | sort -k2 > $O/models_expected.sha256
sort -k2 $O/models.sha256 | diff - $O/models_expected.sha256 > /dev/null && log "downloads: SHA-256 as section 10" || log "downloads: SHA-256 DIFFERENT from section 10"
STEMS="Llama-3.2-1B-Instruct-Q8_0 Llama-3.2-1B-Instruct-Q6_K Llama-3.2-1B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-IQ4_XS bitnet_b1_58-large-TQ2_0"
PK=()
for s in $STEMS; do
  [ -s $W/models/${s}_B256.gqz ] && [ -f $O/../out/pack_$s.out ] && grep -q "pack:" $O/../out/pack_$s.out 2>/dev/null && continue
  ( cd $REPO && /usr/bin/time -f "$s pack: %e s" $PY gguf_pack.py pack $W/models/$s.gguf $W/models/${s}_B256.gqz --block 256 > $O/pack_$s.out 2>&1 ) &
  PK+=($!)
done
wait "${PK[@]}"
for s in $STEMS; do log "pack $s: $(tail -1 $O/pack_$s.out)"; done
log "== AM2 gpu_decode.py, cupy (HIP)"
for s in $STEMS; do
  for pass in time check; do
    flag=; [ $pass = check ] && flag=--check-cpu
    (cd $REPO && /usr/bin/time -f "%e s wall" $PY gpu_decode.py $W/models/${s}_B256.gqz $W/restored.gguf --backend cupy $flag \
       --json $O/gpu_decode_${s}_$pass.json > $O/gpu_decode_${s}_$pass.out 2>&1); rc=$?
    a=$(sha256sum $W/models/$s.gguf | cut -c1-64); b=$(sha256sum $W/restored.gguf | cut -c1-64); rm -f $W/restored.gguf
    log "gpu_decode $s $pass: exit $rc, $([ "$a" = "$b" ] && echo IDENTICAL || echo DIFFERENT), $(grep -o '"kernel_s": [0-9.e-]*\|"wall_s": [0-9.e-]*\|"all_equal": [a-z]*' $O/gpu_decode_${s}_$pass.json 2>/dev/null | paste -sd' ')"
  done
done

fi
[ -n "$B1" ] && { wait $B1; wait $B2; }; cat $O/builds.txt 2>/dev/null | tee -a $LOG
BS=$S/build-hip/bin; BP=$P/build-hip/bin
[ -x $BP/llama-gqz-prof ] || { log "patched build failed: $(grep -m5 -i error $O/build_v1-gqz.log | cut -c1-240)"; finish; }

# ---------------------------------------------------------------- AM3 GQZ2
log "== AM3 GQZ2"
BF16=$IN/model-bf16.gguf; IDX8=$IN/model-idx8.gguf; GQZ=$IN/16_model-bf16_B256.gqz; TXT=$IN/C1p.txt
step unpack $BP/llama-gqz-unpack $GQZ $W/unpacked.gguf
cmp -s $W/unpacked.gguf $BF16 && log "llama-gqz-unpack: same bytes as model-bf16.gguf" || log "llama-gqz-unpack: DIFFERENT"; rm -f $W/unpacked.gguf
PPL=(-f $TXT -c 512 --chunks 8 -fa 1)
step kld_cpu_ref HIP_VISIBLE_DEVICES= $BP/llama-perplexity -m $BF16 "${PPL[@]}" -ngl 0 -b 1 -ub 1 --kl-divergence-base $W/cpu.kld
step kld_gpu_base $BP/llama-perplexity -m $BF16 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu.kld
step kld_gpu_vs_cpu $BP/llama-perplexity -m $BF16 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/cpu.kld --kl-divergence
log "BF16 on the GPU against the CPU reference: $(kld kld_gpu_vs_cpu)"
step kld_gqz_load $BP/llama-perplexity -m $GQZ "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu.kld --kl-divergence
log "gqz decoded at load against the .gguf: $(kld kld_gqz_load)"
step kld_gqz_live LLAMA_GQZ_LIVE=1 $BP/llama-perplexity -m $GQZ "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu.kld --kl-divergence
log "gqz LLAMA_GQZ_LIVE=1 against the .gguf: $(kld kld_gqz_live)"
grep -h "GQZ2" $O/kld_gqz_load.err | head -3 | cut -c1-200 >> $LOG

# ---------------------------------------------------------------- AM4 idx8 coded in VRAM
log "== AM4 idx8"
step idx8_cpu_check $BP/llama-idx8-check $IDX8 $BF16 $J
log "llama-idx8-check (CPU decoder): $(tail -1 $O/idx8_cpu_check.out | cut -c1-200)"
for e in "live1:LLAMA_GQZ_LIVE=1" "live2_fused:LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; do
  tag=${e%%:*}; envs=${e#*:}
  step check_$tag $envs LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $IDX8 -f $TXT -np 8 -n 1 -ngl 99
  log "LLAMA_IDX8_CHECK $tag: $(checks check_$tag)"
  step kld_idx8_$tag $envs $BP/llama-perplexity -m $IDX8 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu.kld --kl-divergence
  log "idx8 $tag against the .gguf: $(kld kld_idx8_$tag)"
done
step tokens_plain $BP/llama-gqz-prof -m $BF16 -f $TXT -np 32 -n 64 -c 512 -r 1 -ngl 99
step tokens_coded LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $BP/llama-gqz-prof -m $IDX8 -f $TXT -np 32 -n 64 -c 512 -r 1 -ngl 99
a=$(grep -m1 '^tokens' $O/tokens_plain.out); b=$(grep -m1 '^tokens' $O/tokens_coded.out)
log "tokens plain against coded (fused): $([ -n "$a" ] && [ "$a" = "$b" ] && echo SAME || echo "DIFFERENT or missing")"
# Mutant: the ballot of the x3 kernels without the wave64 shift (the 2026-11-26 fix undone); its check must find wrong weights
# if the x3 path runs here with escapes in the upper half-wave.
M=$W/v1-mutant; rm -rf $M; cp -a $P $M
sed -i 's/#define BALLOT32(p) ((unsigned)((unsigned long long)__ballot(p) >> (warpSize == 64 ? (threadIdx.x \& 32) : 0)))/#define BALLOT32(p) ((unsigned)__ballot(p))/' \
  $M/ggml/src/ggml-cuda/idx8-kernels.inc
if cmp -s $P/ggml/src/ggml-cuda/idx8-kernels.inc $M/ggml/src/ggml-cuda/idx8-kernels.inc; then log "mutant NOT applied"
else
  (cmake --build $M/build-hip --target llama-gqz-prof -j$J > $O/build_mutant.log 2>&1); log "mutant build: exit $?"
  for e in "live1:LLAMA_GQZ_LIVE=1" "live2_fused:LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; do tag=${e%%:*}; envs=${e#*:}
    step mutant_check_$tag $envs LLAMA_IDX8_CHECK=1 $M/build-hip/bin/llama-gqz-prof -m $IDX8 -f $TXT -np 8 -n 1 -ngl 99
    log "MUTANT LLAMA_IDX8_CHECK $tag: $(checks mutant_check_$tag)"
  done
fi
grep -h -E "x3|X3" $O/check_live1.err | head -5 | cut -c1-200 >> $LOG

# ---------------------------------------------------------------- AM5 speed (Qwen3-0.6B)
log "== AM5 speed, llama-bench -p 512 -n 128 -fa 1 -r 3, 3 rounds alternated"
bench() { local name=$1 bin=$2 m=$3; shift 3; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $bin/llama-bench -m $m -r 3 -o jsonl -p 512 -n 128 -fa 1 -ngl 99 "$@" > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  log "$name: exit $rc, $(grep -o '"n_prompt": [0-9]*\|"n_gen": [0-9]*\|"avg_ts": [0-9.]*' $O/b_$name.jsonl | paste -sd' ')"; }
for r in 1 2 3; do
  bench bf16_stock_r$r $BS $BF16 X=0 --
  bench bf16_patched_r$r $BP $BF16 X=0 --
  bench idx8_live1_r$r $BP $IDX8 LLAMA_GQZ_LIVE=1 --
  bench idx8_fused_r$r $BP $IDX8 LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 --
  bench gqz_live1_r$r $BP $GQZ LLAMA_GQZ_LIVE=1 --
  bench q8_stock_r$r $BS $W/models/Llama-3.2-1B-Instruct-Q8_0.gguf X=0 --
  bench q8_patched_r$r $BP $W/models/Llama-3.2-1B-Instruct-Q8_0.gguf X=0 --
  bench q4km_stock_r$r $BS $W/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf X=0 --
  bench q4km_patched_r$r $BP $W/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf X=0 --
done

# ---------------------------------------------------------------- AM6 Qwen3-8B BF16
log "== AM6 Qwen3-8B"
B8=$W/qwen3-8b-bf16.gguf; I8=$W/qwen3-8b-idx8.gguf
if [ -f /root/w/src8/config.json ]; then
  PYTHONPATH=$P/gguf-py $PY $P/convert_hf_to_gguf.py /root/w/src8 --outtype bf16 --outfile $B8 > $O/convert8.log 2>&1; log "convert: exit $?"
  (cd $REPO && $PY idx8_gguf.py --stages export compress pack --src $B8 --work $W/i8work --out $I8 --df11pack $DF > $O/idx8_gguf8.log 2>&1)
  log "idx8_gguf.py: exit $?, $(stat -c %s $B8 2>/dev/null) -> $(stat -c %s $I8 2>/dev/null) bytes"; rm -rf $W/i8work
  if [ -f $I8 ]; then
    step check8 LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $I8 -f $TXT -np 8 -n 1 -ngl 99
    log "Qwen3-8B LLAMA_IDX8_CHECK fused: $(checks check8)"
    step kld8_base $BP/llama-perplexity -m $B8 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu8.kld
    step kld8_fused LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $BP/llama-perplexity -m $I8 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu8.kld --kl-divergence
    log "Qwen3-8B idx8 fused against BF16: $(kld kld8_fused)"
    for r in 1 2 3; do
      bench q8b_bf16_stock_r$r $BS $B8 X=0 --
      bench q8b_bf16_patched_r$r $BP $B8 X=0 --
      bench q8b_idx8_live1_r$r $BP $I8 LLAMA_GQZ_LIVE=2 --
      bench q8b_idx8_fused_r$r $BP $I8 LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 --
    done
  fi
else log "no /root/w/src8: AM6 skipped"; fi
finish
