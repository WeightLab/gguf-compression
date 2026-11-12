#!/bin/bash
# PREDICTIONS RT (section 87). LLAMA_MMVQ_PLAIN / LLAMA_MMVQ_FUSED (apply_mmvq_rt.py) in our patched tree's build-cuda:
# a mutant build checked first (rt_check.py must fail), then the real one (must pass), against the old library
# (build-kdold of section 86, same source before this change); then autotune with the two new switches on three files.
#   env G=<patched llama.cpp tree> OLD=<build dir of the old library> SH=<mmvq_shapes binary> WC=<its weight cache>
#       BIN=<dir with apply_mmvq_rt.py, rt_check.py> AT=<autotune.py> TXT=<C1p.txt> MODELS="<f1> <f2> <f3>"
#       O=<out dir> COMMIT=<repo commit> bash run_rt.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|autotune" > /dev/null && { echo "another run is active"; exit 1; }
G=${G:?}; OLD=${OLD:?}; SH=${SH:?}; WC=${WC:?}; BIN=${BIN:?}; AT=${AT:?}; TXT=${TXT:?}; MODELS=${MODELS:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
B=$G/build-cuda; K=$G/ggml/src/ggml-cuda/mmvq.cu; mkdir -p $O; export COMMIT
TYPES="q4_K q5_K q6_K q8_0 iq4_xs"; SHAPES="plain:2048:1024 plain:8960:1536 glu:1536:8960"
build() { cp $O/mmvq.cu.before $K && python3 $BIN/apply_mmvq_rt.py $K "$@" || return 1
  local t0=$(date +%s); cmake --build $B --target ggml-cuda llama-bench llama-perplexity llama-gqz-prof -j4 > $O/build_$1.log 2>&1; local rc=$?
  echo "build ${1:-real}: exit $rc, $(( $(date +%s) - t0 )) s, libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16)"; return $rc; }
one() { local lib=$1 dir=$2 t=$3 mode=$4 k=$5 n=$6 set=$7; shift 7
  env "$@" LD_LIBRARY_PATH=$lib:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $SH $t $k $n $WC 5 $mode > $dir/${t}_${mode}_${k}_${n}_$set.json 2> $dir/${t}_${mode}_${k}_${n}_$set.err; }
cases() { local lib=$1 dir=$2 all=$3; mkdir -p $dir
  for t in $TYPES; do for s in $SHAPES; do IFS=: read mode k n <<< "$s"
    var=LLAMA_MMVQ_PLAIN; other=LLAMA_MMVQ_FUSED; [ $mode = glu ] && { var=LLAMA_MMVQ_FUSED; other=LLAMA_MMVQ_PLAIN; }
    one $lib $dir $t $mode $k $n table
    [ $all = 1 ] || continue
    one $lib $dir $t $mode $k $n cross $other=1x4
    one $lib $dir $t $mode $k $n bad $var=3x1
    for w in 1 2 4; do for r in 1 2 4; do one $lib $dir $t $mode $k $n w${w}r${r} $var=${w}x${r}; done; done
  done; done; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $G rev-parse --short HEAD) + gqz_stream.patch; $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*')"
cp $K $O/mmvq.cu.before; echo "mmvq.cu before $(sha256sum $K | cut -c1-16); old library $(sha256sum $OLD/bin/libggml-cuda.so | cut -c1-16); current $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16)"
for m in $MODELS $TXT; do echo "$(sha256sum $m | cut -c1-16) $(basename $m)"; done
echo "== old library, table only $(date -u +%T)"; cases $OLD/bin $O/old 0
echo "== mutant $(date -u +%T)"; build mutant --mutant || { cp $O/mmvq.cu.before $K; exit 1; }
cases $B/bin $O/mutant 1; python3 $BIN/rt_check.py $O/mutant $O/old > $O/check_mutant.txt; rc=$?
echo "check mutant: exit $rc (must be 1), $(head -1 $O/check_mutant.txt), $(grep -c FAIL $O/check_mutant.txt) FAIL lines"
echo "== real $(date -u +%T)"; build real || { cp $O/mmvq.cu.before $K; exit 1; }
cp $K $O/mmvq.cu.after
cases $B/bin $O/real 1; python3 $BIN/rt_check.py $O/real $O/old > $O/check_real.txt; rc=$?
echo "check real: exit $rc (must be 0), $(head -1 $O/check_real.txt)"; grep FAIL $O/check_real.txt | head -5
[ $rc = 0 ] || exit 1
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -lms 2000 > $O/clock.csv 2>&1 & CLK=$!
for m in $MODELS; do tag=$(basename $m .gguf); echo "== autotune $tag $(date -u +%T)"
  python3 $AT --bin $B/bin --model $m --text $TXT --out $O/at_$tag --no-kld --no-kv > $O/at_$tag.stdout 2> $O/at_$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc"; grep -E "LLAMA_MMVQ_(PLAIN|FUSED) \(" $O/at_$tag/report.md; sed -n '/^| test/,/^$/p' $O/at_$tag/report.md; grep -v '^#' $O/at_$tag/best_plain.env
done
kill $CLK
echo RT_DONE
} 2>&1 | tee -a $O/run_rt.log
