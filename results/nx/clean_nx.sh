#!/bin/bash
# PREDICTIONS NXS4. The current tree (its source as it stands, with the 2026-11-12 patch state) built again from scratch
# in a new build dir with the NX build's CMake options, then llama-bench on the MoE against the current build and the NX
# build: -ngl 8 -p 0 -n 64 -fa 1 -r 3, one process per build and round, R rounds alternated.
#   env TREE=<current tree> OLD=<current build bin dir> NEW=<NX build bin dir> MOE=<file> O=<out dir> COMMIT=<repo commit>
#       [R=4] bash clean_nx.sh
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-server|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
TREE=${TREE:?}; OLD=${OLD:?}; NEW=${NEW:?}; MOE=${MOE:?}; O=${O:?}; COMMIT=${COMMIT:?}; R=${R:-4}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
B=$TREE/build-clean; mkdir -p $O
bench() { local name=$1 bin=$2
  $bin/llama-bench -m $MOE -ngl 8 -p 0 -n 64 -fa 1 -r 3 -o jsonl > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -o '"samples_ts": \[[0-9., ]*\]' $O/b_$name.jsonl)"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; tree $(git -C $TREE rev-parse --short HEAD), $(git -C $TREE status --short | wc -l) changed files; $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
if [ ! -x $B/bin/llama-bench ]; then
  t0=$(date +%s)
  cmake -S $TREE -B $B -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16" > $O/cmake.log 2>&1 &&
    cmake --build $B --target llama-bench -j4 > $O/build.log 2>&1; rc=$?
  echo "build: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
fi
for d in $OLD $B/bin $NEW; do echo "$d: $(cd $d && sha256sum *.so.0.*[0-9] | cut -c1-16 | paste -sd' ')"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu --format=csv -l 5 > $O/clock.csv 2>&1 & CLK=$!
for r in $(seq 1 $R); do bench old_r$r $OLD; bench clean_r$r $B/bin; bench new_r$r $NEW; done
kill $CLK; echo NXS4_DONE
} 2>&1 | tee -a $O/run_clean.log
