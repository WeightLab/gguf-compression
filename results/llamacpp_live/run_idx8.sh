#!/bin/bash
# PREDICTIONS N1-N7: the idx8 kernels inside llama.cpp. As run_live2.sh; W holds model-idx8.gguf too.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/results3; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; L=$SRC/ggml/src/ggml-cuda/idx8-live.cu; cp $K k.orig; cp $L l.orig
g=model-bf16.gguf; i=model-idx8.gguf
a512=(-f C1p.txt -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99); a1=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99); a1l=(-f C1p.txt -c 512 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
ev() { local a b; a=$(grep -m1 'calculating perplexity' "$1" | cut -d' ' -f1); b=$(grep -m1 'seconds per pass' "$1" | cut -d' ' -f1); awk -v A="$a" -v B="$b" 'function s(x,p){split(x,p,".");return p[1]*60+p[2]+p[3]/1000} BEGIN{printf "%.3f", s(B)-s(A)}'; }
run() { local label=$1 live=$2 m=$3; shift 3; local log=$O/$label.log mon=$O/$label.gpu.csv
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,pstate --format=csv,noheader,nounits -lms 100 > $mon 2>&1 & local M=$!
  sleep 0.5
  env $live /usr/bin/time -v $LC/llama-perplexity -m "$m" "$@" > $log 2>&1; local rc=$?
  kill $M; wait $M 2>/dev/null
  echo "$label: exit $rc, eval $(ev $log) s, peak memory.used $(awk -F, '{if($5+0>m)m=$5+0}END{print m}' $mon) MiB, while busy $(awk -F, '$4+0>=50{print $5+0}' $mon | sort -n | awk '{v[NR]=$1}END{print v[int((NR+1)/2)]}') MiB, max sm $(awk -F, '{if($2+0>m)m=$2+0}END{print m}' $mon), elapsed $(grep 'Elapsed (wall' $log | awk '{print $NF}'), peak RSS $(grep 'Maximum resident' $log | awk '{print $NF}') kB, $(grep -o 'idx8 live: [0-9]* tensors kept.*' $log), $(grep -o 'GQZ2 live: [0-9]* layer decodes.*' $log | head -1), $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $log)"
}
build() { cmake --build $SRC/build-cuda --target llama-perplexity -j4 > b.log 2>&1; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); idx8 file sha256 $(sha256sum $i | cut -c1-16)"
  build; rc=$?; echo "build exit $rc"
  # logits
  run ref512 "X=1" $g "${a512[@]}" --load-mode none --kl-divergence-base b512.kld
  run ref1 "X=1" $g "${a1[@]}" --load-mode none --kl-divergence-base b1.kld
  run slot512_check "LLAMA_GQZ_LIVE=1 LLAMA_GQZ_GPU_CHECK=1" $i "${a512[@]}" --kl-divergence-base c.kld; echo "idx8 slot b512 check: logits $(cmp -s b512.kld c.kld && echo identical || echo DIFFERENT)"
  run slot1 "LLAMA_GQZ_LIVE=1" $i "${a1[@]}" --kl-divergence-base c.kld; echo "idx8 slot b1: logits $(cmp -s b1.kld c.kld && echo identical || echo DIFFERENT)"
  run fused512 "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" $i "${a512[@]}" --kl-divergence-base c.kld; echo "idx8 fused b512: logits $(cmp -s b512.kld c.kld && echo identical || echo DIFFERENT)"
  run fused1 "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" $i "${a1[@]}" --kl-divergence-base c.kld; echo "idx8 fused b1: logits $(cmp -s b1.kld c.kld && echo identical || echo DIFFERENT)"
  run fused1_kld "X=1" $g "${a1[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence; echo "fused b1 KLD against BF16: $(grep -iE 'kl.?div|KLD|same top' $O/fused1_kld.log | tail -4 | cut -c1-140 | tr '\n' ' ')"
  # times, in turn
  for r in 1 2 3 4 5; do
    run b512_gguf_r$r "X=1" $g "${a512[@]}" --load-mode none
    run b512_slot_r$r "LLAMA_GQZ_LIVE=1" $i "${a512[@]}"
    run b512_fused_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" $i "${a512[@]}"
  done
  for r in 1 2 3; do
    run b1_gguf_r$r "X=1" $g "${a1[@]}" --load-mode none
    run b1_slot_r$r "LLAMA_GQZ_LIVE=1" $i "${a1[@]}"
    run b1_fused_r$r "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" $i "${a1[@]}"
  done
  run b1_slot_timed "LLAMA_GQZ_LIVE=1 LLAMA_GQZ_LIVE_TIME=1" $i "${a1[@]}"
  run c512b1_gguf "X=1" $g "${a1l[@]}" --load-mode none
  run c512b1_slot "LLAMA_GQZ_LIVE=1" $i "${a1l[@]}"
  run c512b1_fused "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1" $i "${a1l[@]}"
  # mutants: batch 1, fused or with the check
  while IFS='@' read -r name file old new envs; do
    cp k.orig $K; cp l.orig $L
    F=$K; [ "$file" = l ] && F=$L
    OLD="$old" NEW="$new" python3 - "$F" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
assert s.count(o) == 1, o
open(sys.argv[1], "w").write(s.replace(o, n))
PY
    prc=$?; if [ $prc != 0 ]; then echo "mutant $name: FAIL, not applied"; continue; fi
    touch $L; build; rc=$?; if [ $rc != 0 ]; then echo "mutant $name: FAIL, build exit $rc"; continue; fi
    lab=mut_$(echo "$name" | tr -c 'a-zA-Z0-9\n' _)
    rm -f c.kld; env LLAMA_GQZ_LIVE=1 $envs timeout 300 $LC/llama-perplexity -m $i "${a1[@]}" --kl-divergence-base c.kld > $O/$lab.log 2>&1; rc=$?
    echo "mutant $name: exit $rc, $(grep -o 'Final estimate: PPL = [0-9.]*' $O/$lab.log), logits vs BF16 $([ -f c.kld ] && (cmp -s b1.kld c.kld && echo identical || echo DIFFERENT) || echo none), vs fused $([ -f c.kld ] && [ -f fused1.kld ] && (cmp -s fused1.kld c.kld && echo same || echo different)), $(grep -o 'live GPU decode differs[^"]*' $O/$lab.log | head -1)"
    [ "$name" = "no mutant" ] && cp c.kld fused1.kld
  done <<'M'
no mutant@k@// Generated by gen_idx8_cuda_kernels.py from idx8-kernels/cuda/kernels.py; do not edit.@// Generated by gen_idx8_cuda_kernels.py from idx8-kernels/cuda/kernels.py; do not edit. @LLAMA_IDX8_FUSED=1
sign of a weight flipped@k@                acc  = fmaf(__uint_as_float(w01 << 16), xs.x, acc);@                acc  = fmaf(-__uint_as_float(w01 << 16), xs.x, acc);@LLAMA_IDX8_FUSED=1
x read at a wrong offset@k@                const float4 xs = h ? x1 : x0;@                const float4 xs = h ? x0 : x1;@LLAMA_IDX8_FUSED=1
output rows off by one@k@    const i64 rr = (i64)blockIdx.x * rows + tid;@    const i64 rr = (i64)blockIdx.x * rows + tid + 1;@LLAMA_IDX8_FUSED=1
multi_lut count off, slot with the check@l@            count++;@            count += (k == 2 ? 0 : 1);@LLAMA_GQZ_GPU_CHECK=1
fast_lut length off, slot with the check@l@        one[x] = (ok && length <= FAST_BITS) ? (length << 8) | s : 0;@        one[x] = (ok && length <= FAST_BITS) ? ((length + 1) << 8) | s : 0;@LLAMA_GQZ_GPU_CHECK=1
M
  cp k.orig $K; cp l.orig $L; touch $L; build; rc=$?; echo "restored build exit $rc"
  rm -f c.kld fused1.kld b1.kld b512.kld
  echo IDX8DONE
} 2>&1 | tee $O/run_idx8.log
