#!/bin/bash
# PREDICTIONS NX. The 2026-11-14 patch (commit f95e5fdc) built in its own tree, checked for exactness against the
# current library (section 87's mmvq_shapes cases and rt_check.py), then measured on two split models: default launches
# against the old build, LLAMA_CUDA_GRAPHS_PASCAL, -t and --poll, placement at depth 4096 (autotune --place-depth), and
# flash attention off against on at depth 4096 on the MoE. llama-bench -p 0 -n 64 -fa 1 -r 3, processes alternated.
#   env STOCK=<stock llama.cpp at 8f97d82da> PATCH=<gqz_stream.patch> NX=<new tree> OLD=<current build dir>
#       SH=<mmvq_shapes> WC=<its weight cache> RT=<dir with rt_check.py> AT=<autotune.py> TXT=<C1p.txt>
#       DENSE=<file> NGL_DENSE=18 MOE=<file> NGL_MOE=8 O=<out dir> COMMIT=<repo commit> bash run_nx.sh
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-server|mmvq_shapes|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
STOCK=${STOCK:?}; PATCH=${PATCH:?}; NX=${NX:?}; OLD=${OLD:?}; SH=${SH:?}; WC=${WC:?}; RT=${RT:?}; AT=${AT:?}; TXT=${TXT:?}
DENSE=${DENSE:?}; NGL_DENSE=${NGL_DENSE:?}; MOE=${MOE:?}; NGL_MOE=${NGL_MOE:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
B=$NX/build-cuda; mkdir -p $O; export COMMIT
TYPES="q4_K q5_K q6_K q8_0 iq4_xs"; SHAPES="plain:2048:1024 plain:8960:1536 glu:1536:8960"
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
# one llama-bench process: name, bin dir, model, env..., -- args... (-fa given by each call: llama-bench appends a
# repeated option's values, so a default -fa 1 here and -fa 0 in the call would run both)
bench() { local name=$1 bin=$2 m=$3; shift 3; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $bin/llama-bench -m $m -r 3 -o jsonl "$@" > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -o '"n_depth": [0-9]*\|"samples_ts": \[[0-9., ]*\]' $O/b_$name.jsonl | paste -sd' ')"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $STOCK rev-parse --short HEAD) + $(sha256sum $PATCH | cut -c1-16) gqz_stream.patch; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*'); host $(nproc) CPUs"
for m in $DENSE $MOE $TXT; do echo "$(sha256sum $m | cut -c1-16) $(basename $m)"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu --format=csv -l 5 > $O/clock.csv 2>&1 & CLK=$!
echo "== NX1 build $(date -u +%T)"
if [ ! -x $B/bin/llama-bench ]; then
  rm -rf $NX && mkdir -p $NX && git -C $STOCK archive 8f97d82da | tar -x -C $NX && (cd $NX && git apply $PATCH) || { echo "FATAL: patch"; exit 1; }
  t0=$(date +%s)
  cmake -S $NX -B $B -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16" > $O/cmake.log 2>&1 &&
    cmake --build $B --target llama-bench llama-perplexity llama-server -j4 > $O/build.log 2>&1; rc=$?
  echo "build: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
fi
echo "libggml-cuda new $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16), old $(sha256sum $OLD/bin/libggml-cuda.so | cut -c1-16)"
echo "== NX1 exactness $(date -u +%T)"
cases $OLD/bin $O/old 0
cases $B/bin $O/new 1
python3 $RT/rt_check.py $O/new $O/old > $O/check_new.txt; rc=$?
echo "rt_check: exit $rc (0 expected), $(head -1 $O/check_new.txt), $(grep -c FAIL $O/check_new.txt) FAIL lines"
echo "== NX2-NX4, NX6 $(date -u +%T)"
for r in 1 2 3; do
  for x in dense:$DENSE:$NGL_DENSE moe:$MOE:$NGL_MOE; do IFS=: read tag m ngl <<< "$x"
    bench ${tag}_old_r$r $OLD/bin $m X=0 -- -ngl $ngl -p 0 -n 64 -fa 1
    bench ${tag}_new_r$r $B/bin $m X=0 -- -ngl $ngl -p 0 -n 64 -fa 1
    bench ${tag}_graphs_r$r $B/bin $m LLAMA_CUDA_GRAPHS_PASCAL=1 -- -ngl $ngl -p 0 -n 64 -fa 1
    bench ${tag}_t3_r$r $B/bin $m X=0 -- -ngl $ngl -p 0 -n 64 -fa 1 -t 3
    bench ${tag}_poll0_r$r $B/bin $m X=0 -- -ngl $ngl -p 0 -n 64 -fa 1 --poll 0
  done
  bench moe_fa1_d4096_r$r $B/bin $MOE X=0 -- -ngl $NGL_MOE -p 0 -n 64 -fa 1 -d 4096
  bench moe_fa0_d4096_r$r $B/bin $MOE X=0 -- -ngl $NGL_MOE -p 0 -n 64 -d 4096 -fa 0
done
echo "== NX5 placement at depth 4096 $(date -u +%T)"
python3 $AT --bin $B/bin --model $DENSE --text $TXT --out $O/at_depth --kv-only --place-depth 4096 > $O/at_depth.stdout 2> $O/at_depth.stderr
echo "autotune --place-depth 4096: exit $?"; grep -E "^- (fits|placement)" $O/at_depth/report.md | cut -c1-600
N5=$(sed -n 's/.*llama.cpp arguments -ngl \([0-9]*\).*/\1/p' $O/at_depth/best_plain.env)
for r in 1 2 3; do
  bench dense_d4096_ngl${NGL_DENSE}_r$r $B/bin $DENSE X=0 -- -ngl $NGL_DENSE -p 0 -n 64 -fa 1 -d 4096
  bench dense_d4096_ngl${N5}_r$r $B/bin $DENSE X=0 -- -ngl $N5 -p 0 -n 64 -fa 1 -d 4096
done
kill $CLK
echo NX_DONE
} 2>&1 | tee -a $O/run_nx.log
