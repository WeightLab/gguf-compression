#!/bin/bash
# PREDICTIONS M4, M8, M9: second design, the fixed LLAMA_GQZ_LIVE=2 and the mutants of the live path. As run_live.sh; SRC = the llama.cpp tree (build-cuda), with its bin directory as LC.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/results2; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
A=$SRC/ggml/src/ggml-cuda/gqz-decode.cu; G=$SRC/ggml/src/ggml-cuda/ggml-cuda.cu; cp $A a.orig; cp $G g.orig
args512=(-f C1p.txt -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99); args1=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
ev() { local a b; a=$(grep -m1 'calculating perplexity' "$1" | cut -d' ' -f1); b=$(grep -m1 'seconds per pass' "$1" | cut -d' ' -f1); awk -v A="$a" -v B="$b" 'function s(x,p){split(x,p,".");return p[1]*60+p[2]+p[3]/1000} BEGIN{printf "%.3f", s(B)-s(A)}'; }
run() { local label=$1 live=$2 m=$3; shift 3; local log=$O/$label.log mon=$O/$label.gpu.csv
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu,pstate --format=csv,noheader,nounits -lms 100 > $mon 2>&1 & local M=$!
  sleep 0.5
  env $live /usr/bin/time -v $LC/llama-perplexity -m "$m" "$@" > $log 2>&1; local rc=$?
  kill $M; wait $M 2>/dev/null
  echo "$label: exit $rc, eval $(ev $log) s, peak memory.used $(awk -F, '{if($5+0>m)m=$5+0}END{print m}' $mon) MiB, while busy $(awk -F, '$4+0>=50{print $5+0}' $mon | sort -n | awk '{v[NR]=$1}END{print v[int((NR+1)/2)]}') MiB, elapsed $(grep 'Elapsed (wall' $log | awk '{print $NF}'), peak RSS $(grep 'Maximum resident' $log | awk '{print $NF}') kB, $(grep -o 'GQZ2 live: [0-9]* tensors kept.*' $log), $(grep -o 'GQZ2 live: [0-9]* layer decodes.*' $log), $(grep -o 'share a slot of [0-9.]* MiB' $log), $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $log)"
}
build() { cmake --build $SRC/build-cuda --target llama-perplexity -j4 > b.log 2>&1; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  build; rc=$?; echo "build exit $rc"
  for f in bf16 f16; do g=model-$f.gguf; z=$f.gqz
    for r in 1 2 3; do
      run ${f}_b1_gguf_r$r "X=1" $g "${args1[@]}" --load-mode none
      run ${f}_b1_live1_r$r "LLAMA_GQZ_LIVE=1" $z "${args1[@]}"
      run ${f}_b512_gguf_r$r "X=1" $g "${args512[@]}" --load-mode none
      run ${f}_b512_live1_r$r "LLAMA_GQZ_LIVE=1" $z "${args512[@]}"
    done
    run ${f}_b512_ref "X=1" $g "${args512[@]}" --load-mode none --kl-divergence-base base_$f.kld
    run ${f}_b512_live1_logits "LLAMA_GQZ_LIVE=1" $z "${args512[@]}" --kl-divergence-base c.kld; echo "$f live 1: logits $(cmp -s base_$f.kld c.kld && echo identical || echo DIFFERENT)"
    run ${f}_b512_live2_check "LLAMA_GQZ_LIVE=2 LLAMA_GQZ_GPU_CHECK=1" $z "${args512[@]}" --kl-divergence-base c.kld; echo "$f live 2: logits $(cmp -s base_$f.kld c.kld && echo identical || echo DIFFERENT), $(grep -c differs $O/${f}_b512_live2_check.log) differing"
    for r in 1 2 3; do run ${f}_b512_live2_r$r "LLAMA_GQZ_LIVE=2" $z "${args512[@]}"; done
    run ${f}_b1_live2_r1 "LLAMA_GQZ_LIVE=2" $z "${args1[@]}"
  done
  rm -f c.kld base_f16.kld
  # mutants, BF16, batch 512
  while IFS='@' read -r name file old new envs; do
    cp a.orig $A; cp g.orig $G
    F=$A; [ "$file" = g ] && F=$G
    OLD="$old" NEW="$new" python3 - "$F" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
assert s.count(o) == 1, o
open(sys.argv[1], "w").write(s.replace(o, n))
PY
    prc=$?; if [ $prc != 0 ]; then echo "mutant $name: FAIL, not applied"; continue; fi
    build; rc=$?; if [ $rc != 0 ]; then echo "mutant $name: FAIL, build exit $rc"; continue; fi
    lab=mut_$(echo "$name" | tr -c 'a-zA-Z0-9\n' _)
    rm -f c.kld; env LLAMA_GQZ_LIVE=1 $envs timeout 300 $LC/llama-perplexity -m bf16.gqz "${args512[@]}" --kl-divergence-base c.kld > $O/$lab.log 2>&1; rc=$?
    echo "mutant $name: exit $rc, logits $([ -f c.kld ] && (cmp -s base_bf16.kld c.kld && echo identical || echo DIFFERENT) || echo none), $(grep -o 'live GPU decode differs[^"]*' $O/$lab.log | head -1), $(grep -o 'GQZ2 live: node [^ ]* reads' $O/$lab.log | head -1)"
  done <<'M'
residency marked without decoding@a@    for (const auto & step : L.groups[g]) step(stream, L.scratch);@    (void) stream;@
layer number off by one@a@    for (const auto & step : L.groups[g]) step(stream, L.scratch);@    for (const auto & step : L.groups[(g + 1) % L.groups.size()]) step(stream, L.scratch);@
stale slot, check in place@a@    if (group != g_live.resident) live_launch(group, stream);@    if (g_live.resident < 0) live_launch(group, stream);@
decoded on the default stream@a@    if (group != g_live.resident) live_launch(group, stream);@    if (group != g_live.resident) live_launch(group, nullptr);@
F16 repack for BF16@a@            launch_repack(type, nblk, P, digits, (gqz_uchar *) dst, stream);@            launch_repack(type ^ 1, nblk, P, digits, (gqz_uchar *) dst, stream);@
no look-ahead@g@j < i + 8 && live_group < 0@j < i + 1 && live_group < 0@
read outside the graph not decoded, with the check@a@    if (g < 0 || g == g_live.resident) return;@    return;@LLAMA_GQZ_GPU_CHECK=1
M
  cp a.orig $A; cp g.orig $G; build; rc=$?; echo "restored build exit $rc"
  rm -f c.kld base_bf16.kld
  echo LIVE2DONE
} 2>&1 | tee $O/run_live2.log
