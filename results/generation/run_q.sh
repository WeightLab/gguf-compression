#!/bin/bash
# PREDICTIONS Q1-Q6. Rewrites GQZ_MMVQ_NWARPS in mmvq.cu, keeps one libggml-cuda per value, then runs each file under each in turn.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen14; mkdir -p $O; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/mmvq.cu; cp $K $O/mmvq.cu.orig; A=$W/mmvq_libs
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
FILES="l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km"
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
build() { local name=$1 n=$2; cp $O/mmvq.cu.orig $K; sed -i "s/^#define GQZ_MMVQ_NWARPS 0$/#define GQZ_MMVQ_NWARPS $n/" $K; [ "$(grep -c "^#define GQZ_MMVQ_NWARPS $n$" $K)" = 1 ] || { echo "build $name: FAIL, macro"; return 1; }
  [ -n "${3:-}" ] && { python3 - "$K" "$3" "$4" <<'PY'
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
  [ $? = 0 ] || { echo "build $name: FAIL, mutant"; return 1; }; }
  local t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_$name.log 2>&1; local rc=$?; echo "build $name: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; }
go() { local l=$1 lib=$2 e=$3 m=$4; env LD_LIBRARY_PATH=$A/$lib:$LD_LIBRARY_PATH LLAMA_MMVQ_LOG=1 $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2 > $O/$l.out 2> $O/$l.err; local rc=$?
  echo "$l: exit $rc, tokens $(tok $O/$l.out), threads $(grep -m1 -oE 'threads [0-9]+' $O/$l.err), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  for f in $FILES; do sha256sum ${F[$f]} | cut -c1-16 | tr '\n' ' '; basename ${F[$f]}; done
  build nw0 0 || exit 1; build nw1 1 || exit 1; build nw2 2 || exit 1; build nw8 8 || exit 1
  build mutant 0 'for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {' 'for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x - 1; kbx += blocks_per_iter) {' || exit 1
  cp $O/mmvq.cu.orig $K
  for f in $FILES; do env LD_LIBRARY_PATH=$A/nw0:$LD_LIBRARY_PATH GGML_CUDA_PROF=1 LLAMA_PROF=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2 > $O/prof_$f.out 2> $O/prof_$f.err; rc=$?; echo "prof_$f: exit $rc"; done
  for r in 1 2 3; do for f in $FILES; do
    go ${f}_nw4_r$r nw0 X=1 ${F[$f]}
    go ${f}_nw1_r$r nw1 X=1 ${F[$f]}
    go ${f}_nw2_r$r nw2 X=1 ${F[$f]}
    go ${f}_nw8_r$r nw8 X=1 ${F[$f]}
    go ${f}_nw4off_r$r nw0 LLAMA_MMVQ_SMALL_K=0 ${F[$f]}
    go ${f}_nw2off_r$r nw2 LLAMA_MMVQ_SMALL_K=0 ${F[$f]}
  done; done
  for f in l1_q8 q15_q4km; do go ${f}_mutant_r1 mutant X=1 ${F[$f]}; done
  a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99 --load-mode none)
  for f in l1_q8 q15_q4km; do
    env LD_LIBRARY_PATH=$A/nw0:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" --kl-divergence-base c_$f.kld > $O/kl_${f}_base.log 2>&1; rc=$?; echo "base $f exit $rc"
    for v in nw1 nw2 nw8; do env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" --kl-divergence-base c_$f.kld --kl-divergence > $O/kl_${f}_$v.log 2>&1; rc=$?; echo "KLD $f $v, exit $rc: $(grep -A1 'KL Divergence' $O/kl_${f}_$v.log | tail -1)"; done
  done
  touch $K; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo Q_DONE
} 2>&1 | tee $O/run_q.log
