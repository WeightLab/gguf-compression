#!/bin/bash
# PREDICTIONS LV. Our patch ported to llama.cpp v1.0.0 (llamacpp_gqz/gqz_stream_v1.patch): stock v1.0.0 and patched
# v1.0.0 built for sm_61; mmvq exactness against the NX build (patched 8f97d82da); coded files (autotune with idx8,
# GQZ2 KLD against the plain file); speed of the three builds on three files, llama-bench -p 512 -n 64 -fa 1
# --cpu-strict 1 -r 3, 4 rounds alternated.
#   env TAR=<git archive of v1.0.0, .tar.gz> PATCH=<gqz_stream_v1.patch> W=<work dir for the two trees>
#       NX=<NX build dir> SHSRC=<mmvq_shapes.cpp> SH_OLD=<mmvq_shapes built against 8f97d82da> WC=<its weight cache>
#       RT=<dir with rt_check.py> AT=<autotune.py> TXT=<C1p.txt> BF16=<model-bf16.gguf> IDX8=<its idx8 file>
#       GQZ=<its .gqz> Q15=<Qwen2.5-1.5B Q4_K_M> DENSE=<file> NGL_DENSE=18 MOE=<file> NGL_MOE=8 O=<out dir>
#       COMMIT=<repo commit> bash run_v1.sh
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-server|mmvq_shapes|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
TAR=${TAR:?}; PATCH=${PATCH:?}; W=${W:?}; NX=${NX:?}; SHSRC=${SHSRC:?}; SH_OLD=${SH_OLD:?}; WC=${WC:?}; RT=${RT:?}
AT=${AT:?}; TXT=${TXT:?}; BF16=${BF16:?}; IDX8=${IDX8:?}; GQZ=${GQZ:?}; Q15=${Q15:?}; DENSE=${DENSE:?}
NGL_DENSE=${NGL_DENSE:?}; MOE=${MOE:?}; NGL_MOE=${NGL_MOE:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O $W; export COMMIT
S=$W/v1-stock; P=$W/v1-gqz; BS=$S/build-cuda/bin; BP=$P/build-cuda/bin; BN=$NX/bin
TYPES="q4_K q5_K q6_K q8_0 iq4_xs"; SHAPES="plain:2048:1024 plain:8960:1536 glu:1536:8960"
one() { local sh=$1 lib=$2 dir=$3 t=$4 mode=$5 k=$6 n=$7 set=$8; shift 8
  env "$@" LD_LIBRARY_PATH=$lib:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $sh $t $k $n $WC 5 $mode > $dir/${t}_${mode}_${k}_${n}_$set.json 2> $dir/${t}_${mode}_${k}_${n}_$set.err; }
cases() { local sh=$1 lib=$2 dir=$3 all=$4; mkdir -p $dir
  for t in $TYPES; do for s in $SHAPES; do IFS=: read mode k n <<< "$s"
    var=LLAMA_MMVQ_PLAIN; other=LLAMA_MMVQ_FUSED; [ $mode = glu ] && { var=LLAMA_MMVQ_FUSED; other=LLAMA_MMVQ_PLAIN; }
    one $sh $lib $dir $t $mode $k $n table
    [ $all = 1 ] || continue
    one $sh $lib $dir $t $mode $k $n cross $other=1x4
    one $sh $lib $dir $t $mode $k $n bad $var=3x1
    for w in 1 2 4; do for r in 1 2 4; do one $sh $lib $dir $t $mode $k $n w${w}r${r} $var=${w}x${r}; done; done
  done; done; }
# one llama-bench process: name, bin dir, model, env..., -- args...
bench() { local name=$1 bin=$2 m=$3; shift 3; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $bin/llama-bench -m $m -r 3 -o jsonl "$@" > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -o '"n_prompt": [0-9]*\|"n_gen": [0-9]*\|"samples_ts": \[[0-9., ]*\]' $O/b_$name.jsonl | paste -sd' ')"; }
build() { local tree=$1 targets=$2 t0=$(date +%s) rc
  cmake -S $tree -B $tree/build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16" > $O/cmake_$(basename $tree).log 2>&1 &&
    cmake --build $tree/build-cuda --target $targets -j4 > $O/build_$(basename $tree).log 2>&1; rc=$?
  echo "build $(basename $tree): exit $rc, $(( $(date +%s) - t0 )) s"; return $rc; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp v1.0.0 $(sha256sum $TAR | cut -c1-16) + $(sha256sum $PATCH | cut -c1-16) gqz_stream_v1.patch; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*'); host $(nproc) CPUs"
for m in $BF16 $IDX8 $GQZ $Q15 $DENSE $MOE $TXT; do echo "$(sha256sum $m | cut -c1-16) $(basename $m)"; done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,pstate --format=csv -l 5 > $O/clock.csv 2>&1 & CLK=$!
echo "== LV1 builds $(date -u +%T)"
for tree in $S $P; do
  if [ ! -x $tree/build-cuda/bin/llama-bench ]; then
    rm -rf $tree && mkdir -p $tree && tar -xzf $TAR -C $tree || { echo "FATAL: tar"; exit 1; }
    if [ $tree = $P ]; then (cd $P && patch -p1 --no-backup-if-mismatch < $PATCH > $O/patch_apply.log 2>&1) || { echo "FATAL: patch"; exit 1; }; fi
  fi
done
[ -x $BS/llama-bench ] || build $S "llama-bench llama-perplexity" || exit 1
[ -x $BP/llama-bench ] || build $P "llama-bench llama-perplexity llama-server llama-gqz-prof llama-gqz-unpack llama-idx8-check" || exit 1
echo "libggml-cuda stock $(sha256sum $BS/libggml-cuda.so | cut -c1-16), patched $(sha256sum $BP/libggml-cuda.so | cut -c1-16), NX $(sha256sum $BN/libggml-cuda.so | cut -c1-16)"
echo "== LV2 mmvq exactness $(date -u +%T)"
g++ -O2 -std=c++17 $SHSRC -I$P/ggml/include -L$BP -lggml -lggml-base -lggml-cuda -o $O/mmvq_shapes > $O/build_shapes.log 2>&1; rc=$?
echo "mmvq_shapes build: exit $rc"; [ $rc = 0 ] || exit 1
cases $SH_OLD $BN $O/old 0
cases $O/mmvq_shapes $BP $O/new 1
python3 $RT/rt_check.py $O/new $O/old > $O/check_new.txt; rc=$?
echo "rt_check: exit $rc (0 expected), $(head -1 $O/check_new.txt), $(grep -c FAIL $O/check_new.txt) FAIL lines"
echo "== LV3 autotune on the idx8 file $(date -u +%T)"
python3 $AT --bin $BP --ref-bin $BS --model $BF16 --coded $IDX8 --text $TXT --no-kv --out $O/at_idx8 > $O/at_idx8.stdout 2> $O/at_idx8.stderr
echo "autotune: exit $?"; sed -n '/^## Alerts/,$p' $O/at_idx8/report.md | head -20; grep -i -E "GPU check|tokens|KLD" $O/at_idx8/report.md | head -12 | cut -c1-300
echo "== LV4 GQZ2 $(date -u +%T)"
pp() { local name=$1; shift; env "$@" > $O/p_$name.out 2> $O/p_$name.err; local rc=$?; echo "$name: exit $rc, $(grep -E 'Mean +KLD|Same top' $O/p_$name.out | tr -s ' ' | paste -sd' ')"; }
$BP/llama-gqz-unpack $GQZ $O/unpacked.gguf > $O/unpack.log 2>&1; rc=$?
cmp $O/unpacked.gguf $BF16 > /dev/null; c=$?; echo "llama-gqz-unpack: exit $rc; cmp with $(basename $BF16): $c (0 = same bytes)"; rm -f $O/unpacked.gguf
pp base $BP/llama-perplexity -m $BF16 -f $TXT -c 512 --chunks 8 -ngl 99 -fa 1 --kl-divergence-base $O/gqz_base.kld
pp gqz_load $BP/llama-perplexity -m $GQZ -f $TXT -c 512 --chunks 8 -ngl 99 -fa 1 --kl-divergence-base $O/gqz_base.kld --kl-divergence
pp gqz_live env LLAMA_GQZ_LIVE=1 $BP/llama-perplexity -m $GQZ -f $TXT -c 512 --chunks 8 -ngl 99 -fa 1 --kl-divergence-base $O/gqz_base.kld --kl-divergence
echo "== LV5-LV7 speed $(date -u +%T)"
for r in 1 2 3 4; do
  for x in q15:$Q15:99 dense:$DENSE:$NGL_DENSE moe:$MOE:$NGL_MOE; do IFS=: read tag m ngl <<< "$x"
    for b in nx:$BN v1p:$BP v1s:$BS; do IFS=: read bn bin <<< "$b"
      bench ${tag}_${bn}_r$r $bin $m X=0 -- -ngl $ngl -p 512 -n 64 -fa 1 --cpu-strict 1
    done
  done
done
kill $CLK
echo LV_DONE
} 2>&1 | tee -a $O/run_v1.log
