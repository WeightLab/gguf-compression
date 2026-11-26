#!/bin/bash
# PREDICTIONS AM7 (2026-11-26): why coded fused generation is 2.14x BF16 on the MI300X (section 98), and the launch switches
# the patch already reads, never tried on AMD: LLAMA_IDX8_T (threads per block), LLAMA_IDX8_BLOCKS (blocks per launch;
# default 4 per CU, set on NVIDIA), LLAMA_IDX8_X3_ROWS=2 (x3 one-row-per-32-lanes kernel at one column). Qwen3-8B BF16 and
# its idx8 file; rocprofv3 kernel trace of one generation run for BF16 and for coded fused. Exactness of the best setting
# on Qwen3-0.6B and Qwen3-8B (LLAMA_IDX8_CHECK). Run in tmux after the setup of run_s4.sh (builds in $G/w, venv
# /root/x/venv; /root/w/src8 from idx8-kernels' pod/run_mi300x3.sh). Ends with AM7_DONE.
set -uo pipefail
G=/root/g; O=$G/out_am7; mkdir -p $O; LOG=$O/am7.log; W=$G/w; IN=$G/in; PY=/root/x/venv/bin/python
P=$W/v1-gqz; BP=$P/build-hip/bin; BS=$W/v1-stock/build-hip/bin
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
B8=$W/qwen3-8b-bf16.gguf; I8=$W/qwen3-8b-idx8.gguf
[ -f $B8 ] || { PYTHONPATH=$P/gguf-py $PY $P/convert_hf_to_gguf.py /root/w/src8 --outtype bf16 --outfile $B8 > $O/convert8.log 2>&1; log "convert: exit $?"; }
[ -f $I8 ] || { (cd $G/repo && PYTHONPATH=$P/gguf-py $PY idx8_gguf.py --stages export compress pack --src $B8 --work $W/i8work \
    --out $I8 --df11pack $G/repo/bin/df11pack > $O/idx8_gguf8.log 2>&1); log "idx8_gguf.py: exit $?"; rm -rf $W/i8work; }
log "files: $(sha256sum $B8 | cut -c1-16) $(stat -c %s $B8), $(sha256sum $I8 | cut -c1-16) $(stat -c %s $I8)"
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c 2>&1 | grep -E "GFX_ACTIVITY|SOCKET_POWER|GFX_0:|^ +CLK:" | head -4; sleep 2; done) > $O/gpu_monitor.txt 2>&1 &
MON=$!
tg() { local name=$1 bin=$2 m=$3; shift 3; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $bin/llama-bench -m $m -r 3 -o jsonl -p 0 -n 128 -fa 1 -ngl 99 "$@" > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  log "$name: exit $rc, tg $(grep -o '"avg_ts": [0-9.]*' $O/b_$name.jsonl | cut -d' ' -f2 | paste -sd' ')"; }
LIVE=(LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1)
for r in 1 2; do
  tg bf16_r$r $BP $B8 X=0 --
  tg fused_default_r$r $BP $I8 "${LIVE[@]}" --
  for t in 64 128 512; do tg fused_T${t}_r$r $BP $I8 "${LIVE[@]}" LLAMA_IDX8_T=$t --; done
  for b in 0 304 608 2432 4864; do tg fused_B${b}_r$r $BP $I8 "${LIVE[@]}" LLAMA_IDX8_BLOCKS=$b --; done
  tg fused_rows2_r$r $BP $I8 "${LIVE[@]}" LLAMA_IDX8_X3_ROWS=2 --
  tg fused_shape_r$r $BP $I8 "${LIVE[@]}" LLAMA_IDX8_SHAPE=1 --
done
grep -h "IDX8_SHAPE" $O/b_fused_shape_r1.err | sort | uniq -c | head -8 >> $LOG
# Where the time goes: kernel trace of one generation run (no prompt), BF16 and coded fused
for x in "bf16 $B8 X=0" "fused $I8 LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; do
  set -- $x; tag=$1 m=$2; shift 2
  env "$@" rocprofv3 --kernel-trace --stats --output-format csv -d $O/trace_$tag -o trace -- \
      $BP/llama-bench -m $m -r 1 -p 0 -n 64 -fa 1 -ngl 99 > $O/trace_$tag.out 2>&1; log "trace $tag: exit $?"
  f=$(find $O/trace_$tag -name "*kernel_stats.csv" | head -1)
  [ -n "$f" ] && $PY - "$f" <<'PY' | tee -a $LOG
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(r["TotalDurationNs"]) for r in rows)
print("kernel time total %.1f ms in %d kernels" % (tot / 1e6, len(rows)))
for r in sorted(rows, key=lambda r: -float(r["TotalDurationNs"]))[:6]:
    print("  %5.1f%%  %8.2f ms  %6s calls  %s" % (100 * float(r["TotalDurationNs"]) / tot, float(r["TotalDurationNs"]) / 1e6, r["Calls"], r["Name"][:90]))
PY
done
# The best setting by median generation rate, checked for exactness on Qwen3-0.6B
BEST=$($PY - $O <<'PY'
import glob, json, os, re, statistics as st, sys
d = sys.argv[1]; res = {}
for f in glob.glob(d + "/b_fused_*_r*.jsonl"):
    k = re.sub(r"_r\d+\.jsonl$", "", os.path.basename(f))[2:]
    for l in open(f):
        try: res.setdefault(k, []).append(json.loads(l)["avg_ts"])
        except Exception: pass
res = {k: st.median(v) for k, v in res.items() if v and k != "fused_shape"}
best = max(res, key=res.get)
env = {"fused_default": "", "fused_rows2": "LLAMA_IDX8_X3_ROWS=2"}.get(best)
if env is None:
    m = re.match(r"fused_([TB])(\d+)", best); env = ("LLAMA_IDX8_T=" if m.group(1) == "T" else "LLAMA_IDX8_BLOCKS=") + m.group(2)
print(best, env)
PY
)
log "BEST: $BEST"
set -- $BEST; envb=${2:-}
env LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $envb $BP/llama-gqz-prof -m $IN/model-idx8.gguf -f $IN/C1p.txt -np 8 -n 1 -ngl 99 \
    > $O/check_best.out 2> $O/check_best.err
log "check with $envb (Qwen3-0.6B): $(grep -E '(IDX8|X3_DECODE|X3_COLS)_CHECK ' $O/check_best.err | awk -F' wrong' '{n=split($1,a," "); w+=a[n]; c++} END {print c+0 " checks, " w+0 " wrong"}')"
env LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $envb $BP/llama-gqz-prof -m $I8 -f $IN/C1p.txt -np 8 -n 1 -ngl 99 \
    > $O/check_best8.out 2> $O/check_best8.err
log "check with $envb (Qwen3-8B): $(grep -E '(IDX8|X3_DECODE|X3_COLS)_CHECK ' $O/check_best8.err | awk -F' wrong' '{n=split($1,a," "); w+=a[n]; c++} END {print c+0 " checks, " w+0 " wrong"}')"
kill $MON 2>/dev/null; log "AM7_DONE"
