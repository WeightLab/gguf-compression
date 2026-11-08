#!/bin/bash
# PREDICTIONS BK1-BK3. autotune v2 (copied next to this script) with the new defaults: OLMoE, granite, Qwen3-1.7B.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-j]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen64; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
export COMMIT
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; echo "build exit $?"
  for job in "granite granite-bf16.gguf granite-idx8.gguf" "q3_17 q3_17-bf16.gguf q3_17-idx8.gguf" "olmoe olmoe-bf16.gguf olmoe-idx8.gguf"; do
    set -- $job; t0=$(date +%s)
    python3 autotune.py --bin $LC --model $2 --coded $3 --text C1p.txt --out $O/$1 > $O/$1.stdout 2>&1; rc=$?
    echo "$1: exit $rc, $(( $(date +%s) - t0 )) s"
  done
  for d in granite q3_17 olmoe; do echo "== $d"; grep -E '^- (placement|LLAMA|GQZ|GGML)|^\||GPU check|^Generated|defaults were kept' $O/$d/report.md | cut -c1-230; sed -n '/^## Alerts/,$p' $O/$d/report.md | tail -n +3; done
  echo BK_DONE
} 2>&1 | tee -a $O/run_bk.log
