#!/bin/bash
# PREDICTIONS AV1-AV4. Sweep of the FP32 tile configuration for 32 columns, head 128.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen48; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=$W/../gguf-models/models; A=$W/mm_libs; K=$SRC/ggml/src/ggml-cuda/fattn-tile.cuh
declare -A F=([bf16]=model-bf16.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
declare -A V=([av0]="256, 2,  64,  64" [av1]="256, 2, 128,  64" [av2]="256, 2,  32, 128" [av3]="256, 2,  64, 128" [av4]="128, 4,  64,  64" [av5]="256, 3,  64,  32" [av6]="512, 1,  64,  64" [av7]="128, 3,  64, 128")
cp $K $O/k.orig
variant() { local v=$1; cp $O/k.orig $K
  sed -i "/get_config_nvidia_fp32/,/^}/ s/GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64)/GGML_CUDA_FATTN_TILE_CONFIG_CASE(128, 128, 32, ${V[$v]})/" $K
  echo "$v: $(grep -c "CONFIG_CASE(128, 128, 32, ${V[$v]})" $K) line(s) with (${V[$v]})"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_$v.log 2>&1; local rc=$?; echo "build $v: exit $rc"; grep -m3 -E 'error' $O/build_$v.log | cut -c1-170
  if [ $rc = 0 ]; then mkdir -p $A/$v; cp -a $LC/libggml-cuda.so* $A/$v/; fi; return $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  ok=(); for v in av0 av1 av2 av3 av4 av5 av6 av7; do variant $v && ok+=($v); done
  cp $O/k.orig $K; touch $K; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; echo "restored build exit $?"
  echo "built: ${ok[*]}"
  nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  for r in 1 2; do for f in q15_q6 q15_q4km bf16; do for v in "${ok[@]}"; do for c in C C0; do l=${f}_${c}_${v}_r$r
    [ $c = C ] && a="-depth 4096 -np 512 -n 1 -c 4608" || a="-np 512 -n 1 -c 4608"
    env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m ${F[$f]} --no-mmap -f C1p.txt -ub 512 -r 3 $a > $O/$l.out 2> $O/$l.err; rc=$?
    echo "$l: exit $rc, $(grep -E 'round [0-9]+ prompt' $O/$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done; done; done
  kill $M; echo AV_DONE
} 2>&1 | tee -a $O/run_av.log
