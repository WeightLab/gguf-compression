#!/bin/bash
# PREDICTIONS S10-S13. Libraries of run_x.sh and earlier kept in mm_libs.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PY=${PY:?}; LC=$SRC/build-cuda/bin; O=$W/gen24; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export PATH=$HOME/cuda-12.6/bin:$PATH LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; P=$LC/llama-gqz-prof; KQ=$SRC/ggml/src/ggml-cuda/mmq.cuh; A=$W/mm_libs; H=$W/gen23; cp $KQ $O/mmq.cuh.orig
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
run() { local l=$1 v=$2; shift 2; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  sed -i 's/^#define GQZ_MMQ_T 0/#define GQZ_MMQ_T 128/; s/^#define GQZ_MMQ_OCC 0/#define GQZ_MMQ_OCC 4/' $KQ; t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-batched-bench -j4 > $O/build_t128occ4.log 2>&1; rc=$?; echo "build t128occ4: exit $rc, $(( $(date +%s)-t0 )) s"; [ $rc = 0 ] || exit 1
  mkdir -p $A/t128occ4; cp -a $LC/libggml-cuda.so* $A/t128occ4/; cp $O/mmq.cuh.orig $KQ; touch $KQ; cmake --build $SRC/build-cuda --target llama-batched-bench llama-perplexity llama-gqz-prof -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"; [ $rc = 0 ] || exit 1
  echo "== static (S10, S11)"
  python3 $H/kernel_frames.py $A/t128occ4/libggml-cuda.so.0 $O/frames_t128occ4.tsv; python3 $H/kernel_resources.py $A/t128occ4/libggml-cuda.so.0 $O/static_t128occ4.tsv
  python3 $H/kernel_resources.py $A/x/libggml-cuda.so.0 $O/static_probe.tsv gqz_mmv_probe; grep -h gqz_mmv_probe $O/static_probe.tsv | cut -c1-110
  awk -F'\t' '$1=="mul_mat_q" && $2==8 && $3 ~ /^Li(16|32|48|64)ELb0/' $O/static_t128occ4.tsv | cut -c1-70; awk -F'\t' '$1=="mul_mat_q" && $2==8 && $3 ~ /^Li(16|32|48|64)ELb0/ {print $3, "stack", $5+$6, "instr", $4}' $O/frames_t128occ4.tsv | cut -c1-70
  echo "== S12 layers against the CPU"
  for f in q15_q6 q15_q4km q15_q8 l1_q4km l1_q8; do rm -f $O/dump/l_*
    run lay_${f}_gpu x LLAMA_GQZ_LAYERS=$O/dump/l_gpu $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1
    run lay_${f}_gpu2 x LLAMA_GQZ_LAYERS=$O/dump/l_gpu2 $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1
    run lay_${f}_cpu x CUDA_VISIBLE_DEVICES= LLAMA_GQZ_LAYERS=$O/dump/l_cpu $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1
    $PY $H/layers_compare.py $O/dump/l_gpu $O/dump/l_gpu2 $O/dump/l_cpu > $O/layers_$f.txt; rc=$?; echo "layers $f: exit $rc"; rm -f $O/dump/l_*; done
  echo "== S13 scheduling"
  for f in q15_q4km q15_q6 l1_q8; do env GGML_SCHED_DEBUG=2 LD_LIBRARY_PATH=$A/x:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} -f C1p.txt -c 64 -b 8 -t 4 --chunks 1 -lv 4 -ngl 0 --load-mode none > $O/sched_$f.log 2>&1; rc=$?; echo "sched $f: exit $rc, $(wc -l < $O/sched_$f.log) lines; CUDA0 lines: $(grep -c 'CUDA0' $O/sched_$f.log)"; done
  echo "== S10 speed"
  C="-c 6400 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 16,32,48,64"
  for r in 1 2 3; do for f in l1_q8 q15_q8 q15_q6 q15_q4km; do for v in tbl t128 t128occ4 q8; do run gq_${f}_${v}_r$r $v $BB -m ${F[$f]} $C; done; done; done
  echo Y_DONE
} 2>&1 | tee -a $O/run_y.log
