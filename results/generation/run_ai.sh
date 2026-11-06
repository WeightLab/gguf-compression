#!/bin/bash
# PREDICTIONS AI1-AI2.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen34; mkdir -p $O/dump; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/mmq-vec-dot.cuh; A=$W/mm_libs; H=$W/gen23; G=$W/../gguf-models/models; cp $K $O/k.orig
declare -A F=([q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
bld() { cmake --build $SRC/build-cuda --target llama-batched-bench llama-gqz-prof -j4 > $O/build_$1.log 2>&1; local rc=$?; echo "build $1: exit $rc"; [ $rc = 0 ] && { mkdir -p $A/$1; cp -a $LC/libggml-cuda.so* $A/$1/; python3 $H/kernel_frames.py $A/$1/libggml-cuda.so.0 $O/frames_$1.tsv > /dev/null; python3 $H/kernel_resources.py $A/$1/libggml-cuda.so.0 $O/static_$1.tsv > /dev/null; }; return $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  bld h0 || exit 1
  sed -i 's/^#define GQZ_MMQ_HOIST 0/#define GQZ_MMQ_HOIST 1/' $K; bld h1; rc=$?; cp $O/k.orig $K; touch $K; [ $rc = 0 ] || exit 1
  cmake --build $SRC/build-cuda --target llama-batched-bench llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo "== static (type regs bytes), by J"; for v in h0 h1; do awk -F'\t' -v v=$v '$1=="mul_mat_q" && ($2==12||$2==14) && $3 ~ /^Li(8|16|32|48|64)ELb0/ {print v, $2, $3, $4, $5}' $O/static_$v.tsv | cut -c1-60; done
  echo "== AI1"
  for f in q15_q6 q15_q4km; do for c in "h0a h0 X=1" "h0b h0 X=1" "h1 h1 X=1" "pert h0 LLAMA_GQZ_PERTURB=1e-7"; do set -- $c; rm -f $O/dump/$1; env LLAMA_GQZ_LAYERS=$O/dump/$1 LD_LIBRARY_PATH=$A/$2:$LD_LIBRARY_PATH "$3" $P -m ${F[$f]} --no-mmap -f C1p.txt -np 512 -n 2 -c 1024 -r 1 > $O/d_$f_$1.out 2> $O/d_$f_$1.err; rc=$?; echo "$f $1: exit $rc"; done
    cmp $O/dump/h0a $O/dump/h0b > /dev/null; rc=$?; echo "$f base vs base: cmp exit $rc"; cmp $O/dump/h0a $O/dump/h1 > /dev/null; rc=$?; echo "$f base vs hoisted: cmp exit $rc"; cmp $O/dump/h0a $O/dump/pert > /dev/null; rc=$?; echo "$f base vs perturbed: cmp exit $rc"; rm -f $O/dump/*; done
  echo "== AI2"
  C="-c 6400 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 16,32,48,64"
  for r in 1 2 3 4 5 6; do for f in q15_q6 q15_q4km; do for v in h0 h1; do l=gq_${f}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $BB -m ${F[$f]} $C > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc"; l=pr_${f}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m ${F[$f]} --no-mmap -f C1p.txt -np 512 -n 1 -c 1024 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, $(grep -E 'round 2 prompt|round 2' $O/$l.out | head -1 | cut -c1-90)"; done; done; done
  echo AI_DONE
} 2>&1 | tee -a $O/run_ai.log
