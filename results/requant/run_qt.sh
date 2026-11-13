#!/bin/bash
# PREDICTIONS QT. Re-quantized Qwen2.5-Coder-14B-Instruct files (mixed-precision-quantization sessions QC and QD)
# through autotune (as MZ, section 90: KV step at depth 4096) and then the code tests of CE (section 91,
# results/code_eval/run_ce.sh) with autotune's settings, the Flask KLD taken against bartowski's file's logits.
#   env B=<build dir> AT=<autotune.py> TXT=<C1p.txt> RUN_CE=<run_ce.sh> CE=<code_eval.py> W=<CE inputs dir>
#       BASE_KLD=<bartowski's Flask logits> O=<out dir> COMMIT=<repo commit> bash run_qt.sh TAG=FILE [TAG=FILE ...]
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-server|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
B=${B:?}; AT=${AT:?}; TXT=${TXT:?}; RUN_CE=${RUN_CE:?}; CE=${CE:?}; W=${W:?}; BASE_KLD=${BASE_KLD:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O; export COMMIT
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); host $(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GiB"
for x in "$@"; do tag=${x%%=*}; m=${x#*=}; echo "== $tag $(basename $m) $(stat -c %s $m) bytes, sha256 $(sha256sum $m | cut -c1-16), $(date -u +%T)"
  t0=$(date +%s); python3 $AT --bin $B/bin --model $m --text $TXT --out $O/at_$tag --kv-depth 4096 > $O/at_$tag.stdout 2> $O/at_$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc, $(( $(date +%s) - t0 )) s"; grep -E "^- (fits|placement)" $O/at_$tag/report.md | cut -c1-600
  grep -E "\((tg|pp|tg_deep)\):" $O/at_$tag/report.md | cut -c1-300; grep -E "^Suggested|slower at depth|^No KV" $O/at_$tag/report.md
  rm -f $O/at_$tag/*.kld
  [ $rc = 0 ] || continue
  B=$B M=$m AT_DIR=$O/at_$tag CE=$CE W=$W O=$O/ce_$tag TAG=$tag COMMIT=$COMMIT BASE_KLD=$BASE_KLD KLD=1 bash $RUN_CE > /dev/null 2>&1; rc=$?
  echo "code tests $tag: exit $rc"; grep -E "perplexity|humaneval|prompts|settings" $O/ce_$tag/run_ce.log | cut -c1-300
done
echo QT_DONE
} 2>&1 | tee -a $O/run_qt.log
