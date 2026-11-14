#!/bin/bash
# PREDICTIONS FV and NZ. With the NX build (the reference since section 95): (FV) autotune --kv-only --kv-depth 4096
# on the MoE and on the QD eqtime file, which now ends with the llama-server check of the placement and flash attention
# off against on; (NZ) the desktop's two speed levels: llama-bench -p 0 -n 64 -fa 1 -r 3 on both split files with
# llama.cpp's defaults, --cpu-strict 1 and --prio 2, one process per setting and round, R rounds alternated.
#   env B=<build bin dir> AT=<autotune.py> TXT=<C1p.txt> MOE=<file> NGL_MOE=8 DENSE=<file> NGL_DENSE=18 EQ=<eqtime file>
#       O=<out dir> COMMIT=<repo commit> [R=6] bash run_fv.sh
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-server|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
B=${B:?}; AT=${AT:?}; TXT=${TXT:?}; MOE=${MOE:?}; NGL_MOE=${NGL_MOE:?}; DENSE=${DENSE:?}; NGL_DENSE=${NGL_DENSE:?}
EQ=${EQ:?}; O=${O:?}; COMMIT=${COMMIT:?}; R=${R:-6}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O; export COMMIT
bench() { local name=$1 m=$2; shift 2
  $B/llama-bench -m $m -r 3 -o jsonl "$@" > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -o '"samples_ts": \[[0-9., ]*\]' $O/b_$name.jsonl)"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; libggml-cuda $(sha256sum $B/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); host $(nproc) CPUs"
echo "Windows power plan: $(powercfg.exe /getactivescheme 2>&1 | tr -d '\r')"
for m in $MOE $DENSE $EQ $TXT; do echo "$(sha256sum $m | cut -c1-16) $(basename $m)"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,pstate --format=csv -l 5 > $O/clock.csv 2>&1 & CLK=$!
echo "== NZ $(date -u +%T)"
for r in $(seq 1 $R); do
  for x in moe:$MOE:$NGL_MOE dense:$DENSE:$NGL_DENSE; do IFS=: read tag m ngl <<< "$x"
    bench ${tag}_default_r$r $m -ngl $ngl -p 0 -n 64 -fa 1
    bench ${tag}_strict_r$r $m -ngl $ngl -p 0 -n 64 -fa 1 --cpu-strict 1
    bench ${tag}_prio2_r$r $m -ngl $ngl -p 0 -n 64 -fa 1 --prio 2
  done
done
for x in moe:$MOE eqtime:$EQ; do IFS=: read tag m <<< "$x"
  echo "== FV autotune $tag $(date -u +%T)"; t0=$(date +%s)
  python3 $AT --bin $B --model $m --text $TXT --out $O/at_$tag --kv-only --kv-depth 4096 > $O/at_$tag.stdout 2> $O/at_$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc, $(( $(date +%s) - t0 )) s"
  grep -E "^- (placement|server check)|^Suggested|^Flash attention on kept|^Generation at depth|^\| (tg|pp) at depth" $O/at_$tag/report.md | cut -c1-400
  sed -n '/^## Alerts/,$p' $O/at_$tag/report.md
done
kill $CLK; echo FV_DONE
} 2>&1 | tee -a $O/run_fv.log
