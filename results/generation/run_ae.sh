#!/bin/bash
# PREDICTIONS Y5. The final default below Volta, b12 from run_aa.sh as the old one.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen30; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; K=$D/idx8-kernels.inc; A=$W/mm_libs; CL=$W/clean; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
sumcheck() { local l=$1 lib=$2 m=$3 bin=${4:-$P}; env $L LLAMA_IDX8_SHAPE=1 LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$lib:$LD_LIBRARY_PATH $bin -m $m -f C1p.txt -np 8 -n 1 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(grep -c IDX8_CHECK $O/$l.err) tensors, $(grep IDX8_CHECK $O/$l.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}'); $(grep IDX8_SHAPE $O/$l.err | awk '{c[$9]++} END {for (n in c) printf "%s blocks: %d tensors; ", n, c[n]}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_def.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1; mkdir -p $A/fin; cp -a $LC/libggml-cuda.so* $A/fin/
  python3 $W/gen29/fused_static.py $A/fin/libggml-cuda.so.0
  for m in model-idx8.gguf model-f16-idx8.gguf model-f16n-idx8.gguf; do sumcheck check_fin_$m $A/fin $m; done
  sed -i 's/(u32)(buf >> (64 - GQZ_FUSED_TABLE_BITS))/(u32)(buf >> (65 - GQZ_FUSED_TABLE_BITS))/' $K; cmp -s $K $O/k.orig && { echo "mutant not applied"; exit 1; }
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; rc=$?; echo "build mutant exit $rc"; mkdir -p $A/finmut; cp -a $LC/libggml-cuda.so* $A/finmut/; cp $O/k.orig $K; touch $K
  sumcheck check_mut_bf16 $A/finmut model-idx8.gguf
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  cp $D/idx8-kernels.inc $D/idx8-live.cu $CL/ggml/src/ggml-cuda/; cmake --build $CL/build-cuda --target llama-gqz-prof -j4 > $O/clean_build.log 2>&1; rc=$?; echo "clean build exit $rc"; CB=$CL/build-cuda/bin
  for m in model-idx8.gguf model-f16-idx8.gguf model-f16n-idx8.gguf; do sumcheck check_multi_$m $CB $m $CB/llama-gqz-prof; done
  echo "== KLD"; a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
  for f in bf16:model-bf16.gguf:model-idx8.gguf f16:model-f16.gguf:model-f16-idx8.gguf; do IFS=: read n pl co <<< "$f"
    LLAMA_BF16_MMV=0 $LC/llama-perplexity -m $pl "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base_$n.log 2>&1; rc=$?; echo "$n base exit $rc"
    env $L $LC/llama-perplexity -m $co "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_all_$n.log 2>&1; rc=$?; echo "$n KLD all coded against llama.cpp, exit $rc: $(grep -A1 'KL Divergence' $O/kl_all_$n.log | tail -1 | cut -c1-110)"; rm -f c.kld; done
  echo "== speed"
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local l=$1 v=$2 m=$3; shift 3; env "$@" LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6 7 8; do for x in bf16:model-idx8.gguf:model-bf16.gguf f16:model-f16-idx8.gguf:model-f16.gguf f16n:model-f16n-idx8.gguf:model-f16n.gguf; do IFS=: read n co pl <<< "$x"
    run ${n}_old_r$r b12 $co $L LLAMA_IDX8_BLOCKS=24; run ${n}_fin_r$r fin $co $L; run ${n}_gguf_r$r fin $pl X=1; done; done
  echo AE_DONE
} 2>&1 | tee -a $O/run_ae.log
