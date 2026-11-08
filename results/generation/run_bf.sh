#!/bin/bash
# PREDICTIONS BF1-BF4. First runs of autotune/autotune.py on three models (copied next to this script as autotune.py).
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-e]2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen60; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
export COMMIT
REF=$HOME/compression/mixed-precision-quantization/work/llama.cpp/build-cuda/bin; GM=$W/../gguf-models/models
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench -j4 > $O/build.log 2>&1; echo "build exit $?"
  t0=$(date +%s); python3 autotune.py --bin $LC --model q15-bf16.gguf --coded q15-idx8.gguf --text C1p.txt --out $O/q15_bf16 > $O/q15_bf16.stdout 2>&1; rc=$?
  echo "q15_bf16: exit $rc, $(( $(date +%s) - t0 )) s"
  t0=$(date +%s); python3 autotune.py --bin $LC --model q3_17-bf16.gguf --coded q3_17-idx8.gguf --text C1p.txt --out $O/q3_17_bf16 > $O/q3_17_bf16.stdout 2>&1; rc=$?
  echo "q3_17_bf16: exit $rc, $(( $(date +%s) - t0 )) s"
  t0=$(date +%s); python3 autotune.py --bin $LC --model $GM/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --ref-bin $REF --text C1p.txt --out $O/q15_q4km > $O/q15_q4km.stdout 2>&1; rc=$?
  echo "q15_q4km: exit $rc, $(( $(date +%s) - t0 )) s"
  for d in q15_bf16 q3_17_bf16 q15_q4km; do echo "== $d alerts"; sed -n '/^## Alerts/,$p' $O/$d/report.md 2>/dev/null | tail -n +3; done
  echo BF_DONE
} 2>&1 | tee -a $O/run_bf.log
