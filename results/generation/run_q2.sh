#!/bin/bash
# PREDICTIONS Q7-Q11. Libraries by warps as run_q.sh, with the log once per shape and LLAMA_MMVQ_DUMP.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen15; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/mmvq.cu; cp $K $O/mmvq.cu.orig; A=$W/mmvq_libs2
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
FILES="l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km"; TEST="l1_q8 q15_q6 q15_q4km"
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
build() { local name=$1 n=$2; cp $O/mmvq.cu.orig $K; sed -i "s/^#define GQZ_MMVQ_NWARPS 0$/#define GQZ_MMVQ_NWARPS $n/" $K; [ "$(grep -c "^#define GQZ_MMVQ_NWARPS $n$" $K)" = 1 ] || { echo "build $name: FAIL, macro"; return 1; }
  [ -n "${3:-}" ] && { python3 - "$K" "$3" "$4" <<'PY'
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
  [ $? = 0 ] || { echo "build $name: FAIL, mutant"; return 1; }; }
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_$name.log 2>&1; local rc=$?; echo "build $name: exit $rc"; [ $rc = 0 ] || return 1
  mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  build nw4 0 || exit 1; build nw1 1 || exit 1; build nw2 2 || exit 1
  build nw4rev 0 'tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];' 'tmp[j][i] += tmp_shared[nwarps-2-l][j][i][threadIdx.x];' || exit 1
  cp $O/mmvq.cu.orig $K
  for f in $TEST; do for v in nw4 nw1 nw2 nw4rev; do env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH LLAMA_MMVQ_DUMP=$O/dump/${f}_$v.bin $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1 > $O/dump_${f}_$v.out 2> $O/dump_${f}_$v.err; rc=$?; echo "dump $f $v: exit $rc, $(stat -c %s $O/dump/${f}_$v.bin) bytes"; done
    ${PY:-python3} mmvq_exact.py $O/dump/${f}_nw4.bin $O/dump/${f}_nw1.bin $O/dump/${f}_nw2.bin $O/dump/${f}_nw4rev.bin; rc=$?; echo "compare $f: exit $rc"; done
  rm -f $O/dump/*.bin
  a=(-f C1p.txt -c 512 -b 1 -t 4 --chunks 2 -lv 4 --load-mode none)
  for f in $TEST; do
    env LD_LIBRARY_PATH=$A/nw4:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 99 --kl-divergence-base g_$f.kld > $O/kl_${f}_gpubase.log 2>&1; rc=$?; echo "GPU base $f exit $rc"
    env LD_LIBRARY_PATH=$A/nw4:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 0 --kl-divergence-base c_$f.kld > $O/kl_${f}_cpubase.log 2>&1; rc=$?; echo "CPU base $f exit $rc"
    for v in nw4 nw4rev nw1 nw2; do for b in g c; do env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 99 --kl-divergence-base ${b}_$f.kld --kl-divergence > $O/kl_${f}_${v}_$b.log 2>&1; rc=$?; echo "KLD $f $v against $b, exit $rc: $(grep -A99 'KL Divergence' $O/kl_${f}_${v}_$b.log | grep -E '^ +[0-9]+ ' | tail -1)"; done; done
  done
  for r in 1 2 3; do for f in $FILES; do for v in nw4 nw1 nw2; do l=${f}_${v}_r$r; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2 > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; done; done; done
  touch $K; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo Q2_DONE
} 2>&1 | tee $O/run_q2.log
