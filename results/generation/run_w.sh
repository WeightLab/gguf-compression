#!/bin/bash
# PREDICTIONS R21-R23. The quantized sum at J 8 only (lib q8), with libraries tbl, def, qs kept in mm_libs; the CPU base with the GPU hidden.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PY=${PY:?}; LC=$SRC/build-cuda/bin; O=$W/gen22; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; A=$W/mm_libs; E=$W/gen20/mm_exact.py
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
Q4="l1_q4km q15_q4km g2_q4km"
COLS="-c 3000 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 4,5,6,7,8,16,32"
run() { local l=$1 v=$2; shift 2; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc"; }
kline() { grep -A99 'KL Divergence' $1 | grep -E '^ +[0-9]+ ' | tail -1 | cut -c1-110; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-batched-bench llama-perplexity llama-gqz-prof -j4 > $O/build_q8.log 2>&1; rc=$?; echo "build q8: exit $rc, $(( $(date +%s)-t0 )) s"; [ $rc = 0 ] || exit 1
  mkdir -p $A/q8; cp -a $LC/libggml-cuda.so* $A/q8/
  echo "== first product (R22)"
  for f in q15_q4km l1_q4km l1_q8; do for n in 4 8 16; do rm -f $O/dump/${f}_${n}_*
    for v in tbl q8; do run d_${f}_${n}_$v $v LLAMA_MMQ_DUMP=$O/dump/${f}_${n}_$v.q LLAMA_MMQ_DUMP_NCOLS=$n LLAMA_MMVQ_DUMPC=$O/dump/${f}_${n}_$v.v LLAMA_MMVQ_DUMP_NCOLS=$n $BB -m ${F[$f]} -c 1200 -b 2048 -ub 512 -npp $n -ntg 1 -npl 1; done
    if [ $n = 16 ]; then a0=$O/dump/${f}_${n}_tbl.q; else a0=$O/dump/${f}_${n}_tbl.v; fi; if [ -f $O/dump/${f}_${n}_q8.q ]; then a1=$O/dump/${f}_${n}_q8.q; else a1=$O/dump/${f}_${n}_q8.v; fi
    $PY $E $a0 $a1; rc=$?; echo "compare $f $n columns: exit $rc"; rm -f $O/dump/${f}_${n}_*; done; done
  echo "== KLD against the CPU, GPU hidden for the base (R22, R23)"
  for f in q15_q4km l1_q4km l1_q8 q15_q6; do for b in 512 8; do a=(-f C1p.txt -c 512 -b $b -t 4 --chunks 2 -lv 4 --load-mode none)
    t0=$(date +%s); env CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=$A/tbl:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 0 --kl-divergence-base $O/c.kld > $O/kl_${f}_b${b}_cpubase.log 2>&1; rc=$?; echo "CPU base $f -b $b: exit $rc, $(( $(date +%s)-t0 )) s; $(grep -cE 'using device CUDA|CUDA0' $O/kl_${f}_b${b}_cpubase.log) lines naming the GPU"
    for v in tbl q8 qs; do env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 99 --kl-divergence-base $O/c.kld --kl-divergence > $O/kl_${f}_b${b}_$v.log 2>&1; rc=$?; echo "KLD $f -b $b $v against CPU, exit $rc: $(kline $O/kl_${f}_b${b}_$v.log)"; done
    rm -f $O/c.kld; done; done
  echo "== speed (R21)"
  for r in 1 2 3; do for f in $Q4; do for v in tbl def q8; do run gq_${f}_${v}_r$r $v $BB -m ${F[$f]} $COLS; done; done; done
  echo W_DONE
} 2>&1 | tee -a $O/run_w.log
