#!/bin/bash
# PREDICTIONS NXS. Which library carries the MoE's generation difference between the current build and the NX build
# (section 94: every NX-build process 1.05-1.17x faster)? The libraries swapped through LD_LIBRARY_PATH (it takes
# precedence over the binaries' RUNPATH): old and new as built, new with the old libggml-cuda, old with the new one.
# llama-bench -ngl 8 -p 0 -n 64 -fa 1 -r 3, one process per setting and round, R rounds alternated.
#   env OLD=<current build bin dir> NEW=<NX build bin dir> MOE=<file> O=<out dir> COMMIT=<repo commit> [R=4] bash swap_nx.sh
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-server|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
OLD=${OLD:?}; NEW=${NEW:?}; MOE=${MOE:?}; O=${O:?}; COMMIT=${COMMIT:?}; R=${R:-4}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O/mixA $O/mixB
# mixA: the old build's libraries with the new libggml-cuda; mixB: the new build's with the old libggml-cuda
for f in $OLD/*.so*; do cp -P $f $O/mixA/; done; for f in $NEW/*.so*; do cp -P $f $O/mixB/; done
cp $NEW/libggml-cuda.so.0.27.0 $O/mixA/; cp $OLD/libggml-cuda.so.0.27.0 $O/mixB/
bench() { local name=$1 bin=$2 lib=$3
  LD_LIBRARY_PATH=$lib:${LD_LIBRARY_PATH:-} $bin/llama-bench -m $MOE -ngl 8 -p 0 -n 64 -fa 1 -r 3 -o jsonl > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -o '"samples_ts": \[[0-9., ]*\]' $O/b_$name.jsonl)"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader); $(sha256sum $MOE | cut -c1-16) $(basename $MOE)"
for d in $OLD $NEW $O/mixA $O/mixB; do echo "$d: $(cd $d && sha256sum *.so.0.*[0-9] | cut -c1-16 | paste -sd' ')"; done
for c in old:$OLD:$OLD new:$NEW:$NEW oldbin_newcuda:$OLD:$O/mixA newbin_oldcuda:$NEW:$O/mixB; do IFS=: read n b l <<< "$c"
  echo "$n loads: $(LD_LIBRARY_PATH=$l:${LD_LIBRARY_PATH:-} ldd $b/llama-bench | grep -E 'libggml|libllama' | awk '{print $3}' | xargs -n1 sha256sum | cut -c1-16 | paste -sd' ')"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu --format=csv -l 5 > $O/clock.csv 2>&1 & CLK=$!
for r in $(seq 1 $R); do
  bench old_r$r $OLD $OLD; bench new_r$r $NEW $NEW
  bench oldbin_newcuda_r$r $OLD $O/mixA; bench newbin_oldcuda_r$r $NEW $O/mixB
done
kill $CLK; echo NXS_DONE
} 2>&1 | tee -a $O/run_swap.log
