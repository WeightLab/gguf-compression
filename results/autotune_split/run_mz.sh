#!/bin/bash
# PREDICTIONS MZ (section 90). autotune (repo state of section 89) on two Q4_K_M files that do not fit the 4 GB GPU, so
# split between GPU and CPU: a MoE (DeepSeek-Coder-V2-Lite-Instruct, 16B, 2.4B active) and a dense model
# (Qwen2.5-Coder-14B-Instruct). KV step at depth 4096 (instead of 8192, for time). Then a reference autotune does not
# try: the MoE with every layer on the GPU and the experts of the first N layers on the CPU (llama-bench -ncmoe N),
# against autotune's chosen placement, processes alternated.
#   env B=<build dir> AT=<autotune.py> TXT=<C1p.txt> MOE=<file> DENSE=<file> O=<out dir> COMMIT=<repo commit> bash run_mz.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|mmvq_shapes|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
B=${B:?}; AT=${AT:?}; TXT=${TXT:?}; MOE=${MOE:?}; DENSE=${DENSE:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O; export COMMIT
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader); host $(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GiB"
for m in $MOE $DENSE; do echo "$(sha256sum $m | cut -c1-16) $(basename $m) $(stat -c %s $m) bytes"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -l 5 > $O/clock.csv 2>&1 & CLK=$!
for x in moe:$MOE dense:$DENSE; do IFS=: read tag m <<< "$x"; echo "== autotune $tag $(date -u +%T)"
  t0=$(date +%s); python3 $AT --bin $B/bin --model $m --text $TXT --out $O/at_$tag --kv-depth 4096 > $O/at_$tag.stdout 2> $O/at_$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc, $(( $(date +%s) - t0 )) s"; grep -E "^- (fits|placement)" $O/at_$tag/report.md | cut -c1-600
  grep -E "\((tg|pp|tg_deep)\):" $O/at_$tag/report.md | cut -c1-300; sed -n '/^| test/,/^$/p' $O/at_$tag/report.md
  grep -E "^Suggested|slower at depth|^No KV" $O/at_$tag/report.md; sed -n '/^## Alerts/,$p' $O/at_$tag/report.md; rm -f $O/at_$tag/*.kld
done
NGL=$(sed -n 's/.*llama.cpp arguments -ngl \([0-9]*\).*/\1/p' $O/at_moe/best_plain.env); ENVS=$(grep -v '^#' $O/at_moe/best_plain.env | tr '\n' ' ')
echo "== MoE reference: autotune's -ngl $NGL ($ENVS) against -ngl 99 -ncmoe N $(date -u +%T)"
for r in 1 2; do for c in at 27 25 23 21 19; do
  if [ $c = at ]; then a=(-ngl $NGL); else a=(-ngl 99 -ncmoe $c); fi
  env $ENVS $B/bin/llama-bench -m $MOE "${a[@]}" -fa 1 -p 0 -n 64 -r 3 -o jsonl > $O/ref_${c}_r$r.jsonl 2> $O/ref_${c}_r$r.err; rc=$?
  echo "ref ${a[*]} r$r: exit $rc, $(grep -o '"samples_ts": \[[0-9., ]*\]' $O/ref_${c}_r$r.jsonl)"
done; done
kill $CLK
echo MZ_DONE
} 2>&1 | tee -a $O/run_mz.log
