#!/bin/bash
# PREDICTIONS RU (section 87). autotune (best of three processes) on the files of RT, with the build of RT.
#   env B=<build dir> AT=<autotune.py> TXT=<C1p.txt> MODELS="<f1> <f2> <f3>" O=<out dir> COMMIT=<repo commit> bash run_ru.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|mmvq_shapes|autotune" > /dev/null && { echo "another run is active"; exit 1; }
B=${B:?}; AT=${AT:?}; TXT=${TXT:?}; MODELS=${MODELS:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O; export COMMIT
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -lms 2000 > $O/clock.csv 2>&1 & CLK=$!
for m in $MODELS; do tag=$(basename $m .gguf); echo "== autotune $tag $(date -u +%T)"
  python3 $AT --bin $B/bin --model $m --text $TXT --out $O/at_$tag --no-kld --no-kv > $O/at_$tag.stdout 2> $O/at_$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc"; grep -E "LLAMA_MMVQ_(PLAIN|FUSED) \(" $O/at_$tag/report.md; sed -n '/^| test/,/^$/p' $O/at_$tag/report.md
  sed -n '/^## Alerts/,$p' $O/at_$tag/report.md; grep -v '^#' $O/at_$tag/best_plain.env
done
kill $CLK
echo RU_DONE
} 2>&1 | tee -a $O/run_ru.log
