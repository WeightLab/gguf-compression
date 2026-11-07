#!/bin/bash
# PREDICTIONS AN1-AN2. am0 from run_am.sh is the build before.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen40; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}'); $(grep IDX8_SHAPE $1 | awk '{c[$9]++} END {for (n in c) printf "%s blocks: %d tensors; ", n, c[n]}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1; mkdir -p $A/an; cp -a $LC/libggml-cuda.so* $A/an/; python3 $W/gen29/fused_static.py $A/an/libggml-cuda.so.0
  sed -i 's/for (int o = sh_bpr >> 1; o > 0; o >>= 1)/for (int o = sh_bpr >> 1; o > 1; o >>= 1)/' $K; cmp -s $K $O/k.orig && { echo "mutant not applied"; exit 1; }; cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; rc=$?; echo "mutant build exit $rc"; mkdir -p $A/anmut; cp -a $LC/libggml-cuda.so* $A/anmut/; cp $O/k.orig $K; touch $K; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  env $L LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/anmut:$LD_LIBRARY_PATH $P -m model-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/mut.out 2> $O/mut.err; rc=$?; echo "mutant: exit $rc, $(cnt $O/mut.err)"
  for m in model-idx8.gguf model-f16-idx8.gguf model-f16n-idx8.gguf; do env $L LLAMA_IDX8_SHAPE=1 LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/an:$LD_LIBRARY_PATH $P -m $m -f C1p.txt -np 8 -n 1 > $O/chk_$m.out 2> $O/chk_$m.err; rc=$?; echo "check $m: exit $rc, $(cnt $O/chk_$m.err)"; done
  echo "== KLD"; a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99); for f in bf16:model-bf16.gguf:model-idx8.gguf f16:model-f16.gguf:model-f16-idx8.gguf; do IFS=: read n pl co <<< "$f"; LLAMA_BF16_MMV=0 $LC/llama-perplexity -m $pl "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base_$n.log 2>&1; rc=$?; echo "$n base exit $rc"; env $L $LC/llama-perplexity -m $co "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_all_$n.log 2>&1; rc=$?; echo "$n KLD exit $rc: $(grep -A1 'KL Divergence' $O/kl_all_$n.log | tail -1 | cut -c1-110)"; rm -f c.kld; done
  echo "== speed"; gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local l=$1 v=$2 m=$3 e=$4; env $e LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6 7 8; do for x in bf16:model-idx8.gguf:model-bf16.gguf f16:model-f16-idx8.gguf:model-f16.gguf f16n:model-f16n-idx8.gguf:model-f16n.gguf; do IFS=: read n co pl <<< "$x"; run ${n}_old_r$r am0 $co "$L"; run ${n}_an_r$r an $co "$L"; run ${n}_gguf_r$r an $pl X=1; done; done
  echo AN_DONE
} 2>&1 | tee -a $O/run_an.log
