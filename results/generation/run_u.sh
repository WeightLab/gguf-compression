#!/bin/bash
# PREDICTIONS R9, R13-R17. The picked default for Pascal against the table's values, at the same source; the source as uploaded holds the default.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PY=${PY:?}; LC=$SRC/build-cuda/bin; O=$W/gen20; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
BB=$LC/llama-batched-bench; D=$SRC/ggml/src/ggml-cuda; KC=$D/mmq-config-pascal-dp4a.cuh; KQ=$D/mmq.cuh; KV=$D/mmvq.cu; A=$W/mm_libs
cp $KC $O/cfg.def; cp $KQ $O/mmq.cuh.def; cp $KV $O/mmvq.cu.def; [ -f $O/mmq-config.tbl ] || { echo "FAIL: $O/mmq-config.tbl missing"; exit 1; }
G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
ALL="l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km"
PP="-c 1200 -b 2048 -ub 512 -npp 128,512 -ntg 1 -npl 1"
WIDE="-c 6400 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 16,24,32,40,48,64"
COLS="-c 1000 -b 2048 -ub 512 -npp 32 -ntg 64 -npl 1,2,3,4,5,6,7,8"
edit() { python3 - "$1" "$2" "$3" <<'PY'
import sys
p, o, n = sys.argv[1:]
s = open(p).read(); assert s.count(o) == 1, o
open(p, "w").write(s.replace(o, n))
PY
[ $? = 0 ] || { echo "FAIL: edit of $1"; exit 1; }; }
to_table() { cp $O/mmq-config.tbl $KC; cp $O/mmvq.cu.def $KV
  edit $KV "if (ncols_dst <= MMVQ_MAX_BATCH_SIZE && (type == GGML_TYPE_Q8_0" "if (ncols_dst == 1 && (type == GGML_TYPE_Q8_0"
  edit $KV "ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A) {
        switch (type) {
            case GGML_TYPE_Q8_0:
                return ne11 <= 4;" "ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A) {
        switch (type) {
            case GGML_TYPE_Q8_0:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;"
  edit $KV "            case GGML_TYPE_IQ4_XS:
                return ne11 <= 3;" "            case GGML_TYPE_IQ4_XS:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;"; }
build() { local name=$1 t0=$(date +%s); cmake --build $SRC/build-cuda --target llama-batched-bench llama-perplexity -j4 > $O/build_$name.log 2>&1; local rc=$?
  echo "build $name: exit $rc, $(( $(date +%s)-t0 )) s"; [ $rc = 0 ] || exit 1; mkdir -p $A/$name; cp -a $LC/libggml-cuda.so* $A/$name/; }
run() { local l=$1 v=$2; shift 2; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  to_table; build tbl
  edit $KV "for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {" "for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x - 1; kbx += blocks_per_iter) {"
  edit $KQ "for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {" "for (int kb0 = kb0_start; kb0 < kb0_stop - blocks_per_iter; kb0 += blocks_per_iter) {"; build mutt
  cp $O/cfg.def $KC; cp $O/mmq.cuh.def $KQ; cp $O/mmvq.cu.def $KV; touch $KC $KQ $KV; build def
  echo "== what each kernel uses under the default"
  for f in $ALL; do run log_$f def LLAMA_MMQ_LOG=1 LLAMA_MMVQ_LOG=1 $BB -m ${F[$f]} -c 2400 -b 2048 -ub 512 -npp 8 -ntg 2 -npl 1,2,3,4,5,8,16,32,40,64
    grep -h 'MMQ ' $O/log_$f.err | sed -E 's/MMQ ([a-zA-Z0-9_]+) .*ncols_dst ([0-9]+): threads ([0-9]+), occupancy ([0-9]+), I ([0-9]+), J ([0-9]+).*/\1 cols \2 T\3 occ\4 I\5 J\6/' | sort -u | sort -t' ' -k1,1 -k3,3n | sed "s/^/$f /"
    grep -h 'MMVQ ' $O/log_$f.err | sed -E 's/MMVQ ([a-zA-Z0-9_]+) .*threads ([0-9]+), rows per block ([0-9]+).*/\1 mmvq T\2 rpb\3/' | sort -u | sed "s/^/$f /"; done
  grep -q 'log_g2_q4km: exit 0' $O/run_u.log || { echo "FAIL: the default does not run, see $O"; exit 1; }
  echo "== exact sum (R17)"
  dump() { local f=$1 n=$2 v=$3 lib=$4; shift 4; run d_${f}_${n}_$v $lib LLAMA_MMQ_DUMP=$O/dump/${f}_${n}_$v.q LLAMA_MMQ_DUMP_NCOLS=$n LLAMA_MMVQ_DUMPC=$O/dump/${f}_${n}_$v.v LLAMA_MMVQ_DUMP_NCOLS=$n "$@" $BB -m ${F[$f]} -c 1200 -b 2048 -ub 512 -npp $n -ntg 1 -npl 1; }
  for f in l1_q8 q15_q8; do for n in 2 3 5 8 16 32 64; do rm -f $O/dump/${f}_${n}_*
    dump $f $n tbl tbl; dump $f $n def def; if [ $n -ge 5 ] && [ $n -le 8 ]; then dump $f $n mut mutt LLAMA_MMVQ_MAX=1; else dump $f $n mut mutt; fi
    $PY $O/mm_exact.py --need-exact $(ls $O/dump/${f}_${n}_tbl.*) $(ls $O/dump/${f}_${n}_def.*) $(ls $O/dump/${f}_${n}_mut.*); rc=$?; echo "compare $f $n columns: exit $rc"; rm -f $O/dump/${f}_${n}_*; done; done
  for f in q15_q6 q15_q4km q15_iq4; do for n in 4 8 16 64; do rm -f $O/dump/${f}_${n}_*
    dump $f $n tbl tbl; dump $f $n def def
    $PY $O/mm_exact.py $(ls $O/dump/${f}_${n}_tbl.*) $(ls $O/dump/${f}_${n}_def.*); rc=$?; echo "compare $f $n columns: exit $rc"; rm -f $O/dump/${f}_${n}_*; done; done
  echo "== KLD against the table (R9)"
  for f in l1_q8 q15_q6 q15_q4km; do for b in 512 8; do a=(-f C1p.txt -c 512 -b $b -t 4 --chunks 2 -lv 4 --load-mode none -ngl 99)
    env LD_LIBRARY_PATH=$A/tbl:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" --kl-divergence-base $O/k_$f.kld > $O/kl_${f}_b${b}_base.log 2>&1; rc=$?; echo "KLD base $f -b $b: exit $rc"
    env LD_LIBRARY_PATH=$A/def:$LD_LIBRARY_PATH $LC/llama-perplexity -m ${F[$f]} "${a[@]}" --kl-divergence-base $O/k_$f.kld --kl-divergence > $O/kl_${f}_b${b}_def.log 2>&1; rc=$?; echo "KLD default against table $f -b $b, exit $rc: $(grep -A99 'KL Divergence' $O/kl_${f}_b${b}_def.log | grep -E '^ +[0-9]+ ' | tail -1 | cut -c1-110)"
    rm -f $O/k_$f.kld; done; done
  echo "== speed"
  for r in 1 2 3; do for f in $ALL; do for v in tbl def; do
    run pp_${f}_${v}_r$r $v $BB -m ${F[$f]} $PP; run gq_${f}_${v}_r$r $v $BB -m ${F[$f]} $WIDE; run gv_${f}_${v}_r$r $v $BB -m ${F[$f]} $COLS; done; done; done
  echo U_DONE
} 2>&1 | tee -a $O/run_u.log
