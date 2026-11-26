#!/bin/bash
# AM8 (PREDICTIONS.md): the patch's HIP default of one tile per block (LLAMA_IDX8_BLOCKS 0), rebuilt and measured on the
# MI300X against the old default (1216 = 4 per CU) set by hand. Run after mixed-precision-quantization's session QA on
# the session-4 droplet, with the
# new patch at /root/g/am8/gqz_stream_v1.patch and section 99's files in /root/g/w. Ends with AM8_DONE.
set -uo pipefail
G=/root/g; O=$G/out_am8; mkdir -p $O; LOG=$O/am8.log; W=$G/w; IN=$G/in
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
log "start; patch sha256 $(sha256sum $G/am8/gqz_stream_v1.patch | cut -c1-16)"
P=$W/v1-am8; rm -rf $P; mkdir -p $P; tar -xzf $IN/llama-v1.0.0.tar.gz -C $P
(cd $P && patch -p1 --no-backup-if-mismatch < $G/am8/gqz_stream_v1.patch > $O/patch_apply.log 2>&1) || { log "FATAL: patch"; exit 1; }
t0=$(date +%s)
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S $P -B $P/build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx942 -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF > $O/cmake.log 2>&1 && cmake --build $P/build-hip --target llama-bench llama-gqz-prof -j20 > $O/build.log 2>&1; rc=$?
log "build: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
BP=$P/build-hip/bin; I8=$W/qwen3-8b-idx8.gguf; B8=$W/qwen3-8b-bf16.gguf
tg() { local name=$1; shift
  env "$@" LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $BP/llama-bench -m $I8 -r 3 -o jsonl -p 0 -n 128 -fa 1 -ngl 99 > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  log "$name: exit $rc, tg $(grep -o '"avg_ts": [0-9.]*' $O/b_$name.jsonl | cut -d' ' -f2 | paste -sd' ')"; }
for r in 1 2; do
  $BP/llama-bench -m $B8 -r 3 -o jsonl -p 0 -n 128 -fa 1 -ngl 99 > $O/b_bf16_r$r.jsonl 2> $O/b_bf16_r$r.err; rc=$?
  log "bf16_r$r: exit $rc, tg $(grep -o '"avg_ts": [0-9.]*' $O/b_bf16_r$r.jsonl | cut -d' ' -f2)"
  tg newdefault_r$r X=0; tg B1216_r$r LLAMA_IDX8_BLOCKS=1216; tg B0_r$r LLAMA_IDX8_BLOCKS=0
done
LLAMA_IDX8_SHAPE=1 LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $BP/llama-bench -m $I8 -r 1 -p 0 -n 4 -fa 1 -ngl 99 > /dev/null 2> $O/shape.err
log "shape lines $(grep -c IDX8_SHAPE $O/shape.err), with grid != tiles: $(grep IDX8_SHAPE $O/shape.err | awk '{for (i = 1; i < NF; i++) {if ($i == "tiles") t = $(i + 1); if ($i == "grid") g = $(i + 1)} if (t != g) n++} END {print n + 0}')"
for m in "0.6b $IN/model-idx8.gguf" "8b $I8"; do set -- $m
  LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $2 -f $IN/C1p.txt -np 8 -n 1 -ngl 99 > $O/check_$1.out 2> $O/check_$1.err
  log "check new default ($1): $(grep -E '(IDX8|X3_DECODE|X3_COLS)_CHECK ' $O/check_$1.err | awk -F' wrong' '{n=split($1,a," "); w+=a[n]; c++} END {print c+0 " checks, " w+0 " wrong"}')"
done
log "AM8_DONE"
