#!/bin/bash
# PREDICTIONS S1-S9. Keeps the source as uploaded for the final build; variants by macro.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PY=${PY:?}; LC=$SRC/build-cuda/bin; O=$W/gen23; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export PATH=$HOME/cuda-12.6/bin:$PATH LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; KQ=$D/mmq.cuh; KZ=$D/quantize.cu; A=$W/mm_libs; cp $KQ $O/mmq.cuh.orig; cp $KZ $O/quantize.cu.orig
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [bf16]=$W/model-bf16.gguf)
TGT="llama-batched-bench llama-perplexity llama-gqz-prof"
build() { local name=$1 t0=$(date +%s); shift; cp $O/mmq.cuh.orig $KQ; cp $O/quantize.cu.orig $KZ
  for mv in "$@"; do local m=${mv%%=*} v=${mv##*=} k=$KQ; [[ $m == GQZ_Q8_1* ]] && k=$KZ; grep -q "^#define $m 0" $k || { echo "build $name: FAIL, macro $m"; exit 1; }; sed -i "s/^#define $m 0/#define $m $v/" $k; done
  touch $KQ $KZ; cmake --build $SRC/build-cuda --target $TGT -j4 > $O/build_$name.log 2>&1; local rc=$?; echo "build $name ($*): exit $rc, $(( $(date +%s)-t0 )) s"; [ $rc = 0 ] || exit 1; mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; }
run() { local l=$1 v=$2; shift 2; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  build x; build t64 GQZ_MMQ_T=64; build t512i128occ1 GQZ_MMQ_T=512 GQZ_MMQ_I=128 GQZ_MMQ_OCC=1; build g256 GQZ_Q8_1_SCALE_256=1
  cp $O/mmq.cuh.orig $KQ; cp $O/quantize.cu.orig $KZ; touch $KQ $KZ; cmake --build $SRC/build-cuda --target $TGT -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"; [ $rc = 0 ] || exit 1
  echo "== static"
  for v in t64 t512i128occ1 i128occ1; do python3 $O/kernel_frames.py $A/$v/libggml-cuda.so.0 $O/frames_$v.tsv; python3 $O/kernel_resources.py $A/$v/libggml-cuda.so.0 $O/static_$v.tsv; done
  python3 $O/kernel_resources.py $A/x/libggml-cuda.so.0 $O/static_reg.tsv gqz_reg_probe; python3 $O/kernel_resources.py $A/x/libggml-cuda.so.0 $O/static_icache.tsv gqz_icache_probe
  python3 $O/model_s4.py $O | tee $O/model_s4.txt
  for v in nw1 nw2 nw4 nw8; do if [ -f $W/mmvq_libs2/$v/libggml-cuda.so.0 ]; then python3 $O/kernel_frames.py $W/mmvq_libs2/$v/libggml-cuda.so.0 $O/frames_mmvq_$v.tsv; else echo "SKIP $v: library not kept"; fi; done
  echo "== S1, S2 probes"
  for b in 6 7; do for r in 1 2; do run bench${b}_r$r x GQZ_BENCH=$b $BB -m ${F[l1_q8]} -c 200 -b 64 -ub 64 -npp 8 -ntg 1 -npl 1; grep -h "BENCH$b " $O/bench${b}_r$r.err; done; done
  echo "== S5 scales"
  for fn in l1_q8:8 q15_q8:8 q15_q8:5 q15_q6:8 q15_iq4:8; do f=${fn%%:*}; n=${fn##*:}; rm -f $O/dump/s_*
    run s_${f}_${n}_v tbl LLAMA_MMVQ_DUMPC=$O/dump/s_v.bin LLAMA_MMVQ_DUMP_NCOLS=$n $BB -m ${F[$f]} -c 1200 -b 2048 -ub 512 -npp $n -ntg 1 -npl 1
    run s_${f}_${n}_q x LLAMA_MMQ_DUMP=$O/dump/s_q.bin LLAMA_MMQ_DUMP_NCOLS=$n $BB -m ${F[$f]} -c 1200 -b 2048 -ub 512 -npp $n -ntg 1 -npl 1
    echo "-- $f $n columns"; $PY $O/mm_scales.py $O/dump/s_v.bin $O/dump/s_q.bin; rc=$?; echo "scales $f $n: exit $rc"; rm -f $O/dump/s_*; done
  echo "== S6 layers"
  for f in l1_q8 q15_q6 q15_q4km bf16; do rm -f $O/dump/lay_*
    for e in ref ctl 1e-7 1e-5 1e-3; do pe=(); [ $e = ref ] || [ $e = ctl ] || pe=(LLAMA_GQZ_PERTURB=$e)
      run lay_${f}_$e x LLAMA_GQZ_LAYERS=$O/dump/lay_$e "${pe[@]}" $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1; done
    echo "-- $f"; $PY $O/layers_compare.py $O/dump/lay_ref $O/dump/lay_ctl $O/dump/lay_1e-7 $O/dump/lay_1e-5 $O/dump/lay_1e-3 | tee $O/layers_$f.txt | awk '$1==1' ; rm -f $O/dump/lay_*; done
  echo "== S7, KLD at -b 1 against the CPU with the GPU hidden"
  kline() { grep -A99 'KL Divergence' $1 | grep -E '^ +[0-9]+ ' | tail -1 | cut -c1-110; }
  for f in q15_q6 q15_q4km l1_q8; do a=(-f C1p.txt -c 512 -b 1 -t 4 --chunks 2 -lv 4 --load-mode none)
    t0=$(date +%s); env CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=$A/x:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 0 --kl-divergence-base $O/c.kld > $O/kl_${f}_cpu.log 2>&1; rc=$?; echo "CPU base $f: exit $rc, $(( $(date +%s)-t0 )) s"
    for v in x g256; do env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" -ngl 99 --kl-divergence-base $O/c.kld --kl-divergence > $O/kl_${f}_$v.log 2>&1; rc=$?; echo "KLD $f $v, exit $rc: $(kline $O/kl_${f}_$v.log)"; done; rm -f $O/c.kld; done
  echo "== S8 scheduling at -b 8, -ngl 0"
  for f in q15_q4km q15_q6 l1_q8; do env GGML_SCHED_DEBUG=2 LD_LIBRARY_PATH=$A/x:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} -f C1p.txt -c 64 -b 8 -t 4 --chunks 1 -ngl 0 --load-mode none > $O/sched_$f.log 2>&1; rc=$?; echo "sched $f: exit $rc; lines with MUL_MAT and CUDA0: $(grep 'MUL_MAT' $O/sched_$f.log | grep -c 'CUDA0'), with CPU: $(grep 'MUL_MAT' $O/sched_$f.log | grep -c '\[ *CPU')"; grep -E '\[ *CUDA0' $O/sched_$f.log | sed -E 's/^.*\( *([A-Z_]+)\).*/\1/' | sort | uniq -c | sort -rn | head -6 | tr '\n' ';'; echo; done
  echo "== S3, S4 speed"
  PP="-c 1200 -b 2048 -ub 512 -npp 128,512 -ntg 1 -npl 1"; C4="-c 3000 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 8,16,32"
  for r in 1 2 3; do for f in l1_q8 q15_q6 q15_q4km; do
    for v in tbl t512i128occ1; do run pp_${f}_${v}_r$r $v $BB -m ${F[$f]} $PP; done
    for v in tbl t64; do run gq_${f}_${v}_r$r $v LLAMA_MMVQ_MAX=1 $BB -m ${F[$f]} $C4; done; done; done
  echo "== S9 elapsed"
  for f in bf16 l1_q8; do for r in $(seq 1 20); do nvidia-smi --query-gpu=clocks.gr,utilization.gpu,pstate --format=csv,noheader,nounits -lms 200 > $O/clk_${f}_$r.txt & sp=$!
    t0=$(date +%s.%N); env LD_LIBRARY_PATH=$A/x:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} -f C1p.txt -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99 > $O/el_${f}_$r.log 2>&1; rc=$?; t1=$(date +%s.%N); kill $sp; wait $sp 2>/dev/null
    echo "elapsed $f $r: exit $rc, $(python3 -c "print(round($t1-$t0,3))") s; $(grep -m1 -E 'load time' $O/el_${f}_$r.log | cut -c1-70); mean clock $(awk -F, '$2+0>10{s+=$1;n++}END{print (n?s/n:0)" MHz over "n" busy samples"}' $O/clk_${f}_$r.txt)"; done; done
  echo X_DONE
} 2>&1 | tee -a $O/run_x.log
