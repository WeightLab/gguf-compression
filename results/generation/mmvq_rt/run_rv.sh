#!/bin/bash
# PREDICTIONS RV (section 89). autotune with the tie rule and the second look, twice on each of two files, runs
# alternated (file 1, file 2, file 1, file 2), with the build of section 87.
#   env B=<build dir> AT=<autotune.py> TXT=<C1p.txt> MODELS="<f1> <f2>" O=<out dir> COMMIT=<repo commit> bash run_rv.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|mmvq_shapes|autotune" > /dev/null && { echo "another run is active"; exit 1; }
B=${B:?}; AT=${AT:?}; TXT=${TXT:?}; MODELS=${MODELS:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O; export COMMIT
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -lms 2000 > $O/clock.csv 2>&1 & CLK=$!
for run in 1 2; do for m in $MODELS; do tag=$(basename $m .gguf)_run$run; echo "== autotune $tag $(date -u +%T)"
  python3 $AT --bin $B/bin --model $m --text $TXT --out $O/at_$tag --no-kld --no-kv > $O/at_$tag.stdout 2> $O/at_$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc"; grep -E "LLAMA_MMVQ_(PLAIN|FUSED) \(" $O/at_$tag/report.md; sed -n '/^| test/,/^$/p' $O/at_$tag/report.md
  grep -v '^#' $O/at_$tag/best_plain.env
done; done
kill $CLK
echo RV_DONE
} 2>&1 | tee -a $O/run_rv.log
